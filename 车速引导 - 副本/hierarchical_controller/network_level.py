from __future__ import annotations

"""L2 (Network level): perception -> prediction -> decision.

This layer enforces the *global uniqueness* constraint for the intersection signal action:
  - One planning step must output exactly one action + one delta_t (seconds).

The solver is intentionally explainable:
  - Enumerate actions.
  - Enumerate per-vehicle L1 candidates (Top-M).
  - Sample a few points inside each feasible time window.
  - Choose the best combination under a soft-constraint objective.
"""

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np

from .link_level import ACTIONS
from .models import (
    ControllerConfig,
    L1Candidate,
    Plan,
    SignalAction,
    SignalActionType,
    Snapshot,
    SpeedRange,
    TimeWindow,
    VehicleCandidates,
    VehiclePlan,
    VehicleState,
)

_EPS = 1e-6


@dataclass(frozen=True)
class L2Context:
    t_now: float
    intersection_id: str
    config: ControllerConfig
    prev_plan: Optional[Plan]


def l2_perceive(snapshot: Snapshot, prev_plan: Optional[Plan]) -> L2Context:
    return L2Context(
        t_now=float(snapshot.t_now),
        intersection_id=str(snapshot.intersection_id),
        config=snapshot.config,
        prev_plan=prev_plan,
    )


def _sample_times(start: float, end: float, n: int) -> List[float]:
    if n <= 1:
        return [float((start + end) / 2.0)]
    if end <= start:
        return [float(start)]
    xs = np.linspace(float(start), float(end), int(n))
    return [float(x) for x in xs]


def _compute_min_dwell(vehicle: VehicleState, target_toa: float, cfg: ControllerConfig, t_now: float) -> float:
    """Choose the minimum extra dwell to avoid v_ref dropping below v_min (only when at_stop).

    If not at_stop, returns 0.
    """
    if not bool(vehicle.at_stop):
        return 0.0
    slack = max(0.0, float(cfg.max_extra_dwell) - float(vehicle.dwell_elapsed))
    # If arriving too late with dwell=0 would imply v < v_min, hold at stop to keep v_ref=v_min.
    base_t = float(t_now) + float(getattr(vehicle, "pending_stop_duration", 0.0))
    dwell_need = max(
        0.0,
        float(target_toa) - float(base_t) - float(vehicle.dist_to_stopline) / max(float(cfg.v_min), _EPS),
    )
    return float(min(dwell_need, slack))


def _switch_distance(prev_plan: Plan, action: SignalActionType, delta_t: float, toas: List[float], cfg: ControllerConfig) -> float:
    """A simple, dimensionless distance between two plans."""
    prev_action = str(prev_plan.signal_action.action)
    action_change = 0.0 if prev_action == str(action) else 1.0
    dt_change = abs(float(prev_plan.signal_action.delta_t) - float(delta_t)) / max(float(cfg.delta_t_max), 1.0)

    prev_toas = [vp.target_toa for vp in prev_plan.per_vehicle]
    if len(prev_toas) != len(toas):
        toa_change = 1.0
    else:
        toa_change = float(np.mean([abs(float(a) - float(b)) for a, b in zip(prev_toas, toas)])) / max(float(cfg.H_target), 1.0)

    return float(action_change + dt_change + toa_change)


def l2_decide(snapshot: Snapshot, candidates: List[VehicleCandidates], ctx: L2Context, spacetime_gaps: Optional[List[float]] = None) -> Plan:
    """Return a Plan with target_toa + extra_dwell decided; execution fields are placeholders."""
    cfg = ctx.config
    t_now = float(ctx.t_now)

    vehicles_sorted: List[VehicleState] = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    n = len(vehicles_sorted)

    # Map candidate containers by order_index (tail->head == 0..n-1)
    cand_by_idx = {int(vc.order_index): vc for vc in candidates}

    # Objective weights (string stability and headway balance)
    w_align = 1.5
    w_balance = 2.0
    w_signal = 0.2
    w_dwell = 0.02
    w_switch = max(0.5, float(cfg.switch_penalty))
    # Execution consistency penalties (reduce accel/jerk clamp)
    w_exec = 0.4
    w_jerk = 0.1
    # For单车场景: 减弱执行一致性惩罚，给速度目标更多自由度
    if n == 1:
        w_exec *= 0.2
        w_jerk *= 0.2
    hard_penalty = 80.0  # soft-constraint penalty weight

    best: Optional[Tuple[float, Plan]] = None
    best_notes: List[str] = []

    # Diagnostics: count search complexity for this tick (helps判断“是否有解/是否频繁降级”).
    diag_actions_considered = 0
    diag_cand_combos_total = 0
    diag_cand_combos_dt_feasible = 0
    diag_toa_samples_total = 0

    for action in ACTIONS:
        per_vehicle_cands: List[List[L1Candidate]] = []
        for idx in range(n):
            vc = cand_by_idx.get(idx)
            c_list = vc.by_action.get(action, []) if vc else []
            if not c_list:
                per_vehicle_cands = []
                break
            per_vehicle_cands.append(c_list)

        if not per_vehicle_cands:
            continue
        diag_actions_considered += 1

        for cand_combo in product(*per_vehicle_cands):
            diag_cand_combos_total += 1

            # Choose a *single* delta_t for the whole intersection, consistent with run_algorithm_test.py semantics.
            if action == "KEEP":
                delta_t = 0.0
            elif action == "GREEN_EXTEND":
                # Extension is monotonic: choose the smallest delta_t that satisfies all vehicles (max of minima).
                delta_t = max(float(c.delta_t) for c in cand_combo)
            elif action == "GREEN_CALLBACK":
                # Callback shifts the green window earlier (non-monotonic). Each candidate defines a feasible
                # delta_t interval [delta_t, delta_t_hi]. We need an intersection across vehicles.
                dt_lo = max(float(c.delta_t) for c in cand_combo)
                dt_hi = min(float(c.delta_t_hi) for c in cand_combo)
                if dt_lo > dt_hi + 1e-9:
                    continue
                delta_t = float(dt_lo)  # minimal shift to satisfy all
            else:
                delta_t = 0.0

            if delta_t > float(cfg.delta_t_max) + 1e-9 or delta_t < -1e-9:
                continue
            diag_cand_combos_dt_feasible += 1

            # Recompute feasible ToA windows under the chosen global delta_t.
            effective_windows: List[TimeWindow] = []
            ok_windows = True
            for idx, c in enumerate(cand_combo):
                vc = cand_by_idx.get(idx)
                if vc is None:
                    ok_windows = False
                    break
                reach_w = TimeWindow(start=float(vc.reachable_min_abs), end=float(vc.reachable_max_abs))

                # Apply action to the candidate's base green window, then intersect with reachability.
                base_w = c.base_window
                if action == "KEEP":
                    adj = base_w
                elif action == "GREEN_EXTEND":
                    adj = TimeWindow(start=float(base_w.start), end=float(base_w.end) + float(delta_t))
                elif action == "GREEN_CALLBACK":
                    adj = TimeWindow(start=float(base_w.start) - float(delta_t), end=float(base_w.end) - float(delta_t))
                else:
                    adj = base_w

                w_start = max(float(adj.start), float(reach_w.start))
                w_end = min(float(adj.end), float(reach_w.end))
                if w_end + 1e-9 < w_start:
                    ok_windows = False
                    break
                effective_windows.append(TimeWindow(start=float(w_start), end=float(w_end)))

            if not ok_windows:
                continue

            time_samples = [
                _sample_times(w.start, w.end, int(cfg.sample_per_window))
                for w in effective_windows
            ]
            try:
                sizes = [len(x) for x in time_samples]
                total = 1
                for s in sizes:
                    total *= max(1, int(s))
                diag_toa_samples_total += int(total)
            except Exception:
                pass
            for T_combo in product(*time_samples):
                Ts = [float(t) for t in T_combo]  # tail->head

                # Order constraint for positive headways: head arrives first, tail arrives last.
                # With indices tail->head (0..n-1): enforce T[i] >= T[i+1].
                order_violation = 0.0
                for i in range(n - 1):
                    order_violation += max(0.0, float(Ts[i + 1]) - float(Ts[i]))

                # Headways calculation
                headways_safety: List[float] = []
                headways_control: List[float] = []
                
                # Pre-calculate delays for relative correction
                v_ref_h = max(1.0, float(cfg.v_max))
                nominals = [
                    t_now
                    + float(getattr(v, "pending_stop_duration", 0.0))
                    + float(v.dist_to_stopline) / v_ref_h
                    for v in vehicles_sorted
                ]
                delays = [float(Ts[i]) - float(nominals[i]) for i in range(n)]

                # 1. Internal gaps
                for i in range(n - 1):
                    # Safety: purely local ToA difference
                    h_safety = max(0.0, float(Ts[i]) - float(Ts[i + 1]))
                    headways_safety.append(h_safety)

                    # Control: use global spacetime gap if available
                    rear_v = vehicles_sorted[i]
                    h_base = None
                    if snapshot.global_spacetime_gaps:
                        h_base = snapshot.global_spacetime_gaps.get(str(rear_v.veh_id))
                    if h_base is None and spacetime_gaps and len(spacetime_gaps) >= n - 1:
                        h_base = float(spacetime_gaps[i])
                    
                    if h_base is not None:
                        # Corrected: Relative delay (rear delay - front delay)
                        # Modified per user request: K * (delay_rear/(nom_rear+0.1) - delay_front/(nom_front+0.1))
                        # Current best guess for K: 150 (roughly average travel time)
                        # We will adjust K manually for testing.
                        
                        nominal_front = max(0.1, float(Ts[i+1]) - float(delays[i+1]) - float(t_now))
                        nominal_rear = max(0.1, float(Ts[i]) - float(delays[i]) - float(t_now))
                        
                        k_coef = 200
                        
                        ratio_rear = float(delays[i]) / (nominal_rear + 0.1)
                        ratio_front = float(delays[i+1]) / (nominal_front + 0.1)
                        
                        # Linear difference logic: K * (ratio_rear - ratio_front)
                        adjustment = max(-50.0, min(50.0, k_coef * (ratio_rear - ratio_front)))
                        
                        headways_control.append(max(0.0, float(h_base) + adjustment))
                    else:
                        # Fallback for control: use local safety gap
                        headways_control.append(h_safety)

                # 2. Boundary gap
                head_v = vehicles_sorted[-1]
                head_id = str(head_v.veh_id)
                h_external_base = None
                if snapshot.global_spacetime_gaps and head_id in snapshot.global_spacetime_gaps:
                    h_external_base = float(snapshot.global_spacetime_gaps[head_id])
                elif spacetime_gaps and len(spacetime_gaps) == n:
                    h_external_base = float(spacetime_gaps[-1])
                
                if h_external_base is not None:
                    headways_control.append(max(0.0, h_external_base + float(delays[-1])))
                
                headway_violation = sum(max(0.0, float(cfg.h_min) - h) for h in headways_safety)
                ring_headway_violation = 0.0
                if len(headways_control) == n and n >= 2:
                    h_ring = float(headways_control[-1])
                    ring_headway_violation = max(0.0, float(cfg.h_min) - h_ring)
                align = 0.0
                for h in headways_control:
                    align += (h - float(cfg.H_target)) ** 2
                
                # Balance: penalize difference between adjacent headways
                balance = 0.0
                if len(headways_control) > 1:
                     avg = sum(headways_control) / len(headways_control)
                     balance = sum((h - avg) ** 2 for h in headways_control)
                     # Or adjacent: sum((headways[i] - headways[i+1])**2)


                dwell_list = [
                    _compute_min_dwell(vehicles_sorted[i], Ts[i], cfg, t_now) for i in range(n)
                ]
                dwell_sum = float(sum(dwell_list))

                # Execution consistency penalty: discourage ToA that requires too much accel/jerk.
                exec_penalty = 0.0
                accel_violation_sum = 0.0
                jerk_violation_sum = 0.0
                for i, v in enumerate(vehicles_sorted):
                    base_t = (
                        float(t_now)
                        + float(getattr(v, "pending_stop_duration", 0.0))
                        + float(dwell_list[i])
                    )
                    travel = float(Ts[i]) - float(base_t)
                    if travel <= _EPS:
                        accel_violation_sum += 1.0
                        continue
                    dist = max(0.0, float(v.dist_to_stopline))
                    v_ref_raw = dist / travel if dist > 0 else 0.0
                    v_ref = max(float(cfg.v_min), min(float(cfg.v_max), float(v_ref_raw)))
                    v0 = max(0.0, float(v.speed))
                    dt = max(float(cfg.time_step), _EPS)
                    a_req = (v_ref - v0) / dt
                    if a_req > float(cfg.a_max):
                        accel_violation_sum += (a_req - float(cfg.a_max)) ** 2
                    elif a_req < float(cfg.a_min):
                        accel_violation_sum += (float(cfg.a_min) - a_req) ** 2
                    if v.accel is not None and float(cfg.jerk_max) > 0:
                        jerk_req = (float(a_req) - float(v.accel)) / dt
                        jerk_violation = max(0.0, abs(float(jerk_req)) - float(cfg.jerk_max))
                        jerk_violation_sum += float(jerk_violation) ** 2
                exec_penalty = w_exec * float(accel_violation_sum) + w_jerk * float(jerk_violation_sum)

                signal_cost = abs(float(delta_t))

                switch_cost = 0.0
                if ctx.prev_plan is not None:
                    switch_cost = w_switch * _switch_distance(
                        ctx.prev_plan,
                        action=action,
                        delta_t=delta_t,
                        toas=Ts,
                        cfg=cfg,
                    )

                penalty = hard_penalty * (order_violation + headway_violation + ring_headway_violation)

                # Single-vehicle speed guidance: 引导接近 15km/h，而不是机械维持当前速度
                speed_guidance_cost = 0.0
                w_speed_guidance = 0.0
                if n == 1:
                    w_speed_guidance = 5.0
                    target_v = 15.0 / 3.6
                    v = vehicles_sorted[0]
                    base_t = float(t_now) + float(getattr(v, "pending_stop_duration", 0.0)) + float(dwell_list[0])
                    travel_time = float(Ts[0]) - float(base_t)
                    if travel_time > 1.0:
                        dist = max(0.0, float(v.dist_to_stopline))
                        v_implied = dist / travel_time
                        speed_guidance_cost = (v_implied - target_v) ** 2

                J = (
                    w_align * float(align)
                    + w_balance * float(balance)
                    + w_signal * float(signal_cost)
                    + w_dwell * float(dwell_sum)
                    + float(switch_cost)
                    + float(exec_penalty)
                    + float(penalty)
                    + w_speed_guidance * float(speed_guidance_cost)
                )

                infeasible = bool(order_violation > 1e-9 or headway_violation > 1e-9)

                plan = Plan(
                    t_now=t_now,
                    intersection_id=str(ctx.intersection_id),
                    signal_action=SignalAction(action=action, delta_t=float(delta_t), cost=float(signal_cost)),
                    per_vehicle=[
                        VehiclePlan(
                            veh_id=str(vehicles_sorted[i].veh_id),
                            target_toa=float(Ts[i]),
                            target_speed=0.0,
                            target_accel=0.0,
                            extra_dwell_cmd=float(dwell_list[i]),
                            exec_speed_cmd=0.0,
                            exec_mode="PENDING",
                        )
                        for i in range(n)
                    ],
                    predicted_headways=headways_control,
                    objective_breakdown={
                        "J_total": float(J),
                        "align": float(align),
                        "balance": float(balance),
                        "signal_cost": float(signal_cost),
                        "dwell_sum": float(dwell_sum),
                        "exec_penalty": float(exec_penalty),
                        "exec_accel_violation": float(accel_violation_sum),
                        "exec_jerk_violation": float(jerk_violation_sum),
                        "switch_cost": float(switch_cost),
                        "order_violation": float(order_violation),
                        "headway_violation": float(headway_violation),
                        "ring_headway_violation": float(ring_headway_violation),
                        "penalty": float(penalty),
                        "speed_guidance_cost": float(speed_guidance_cost),
                    },
                    infeasible_flag=bool(infeasible),
                    notes=[],
                )

                if best is None or float(J) < float(best[0]):
                    best = (float(J), plan)
                    best_notes = []

    if best is None:
        # Global fallback: no action produced any candidates for at least one vehicle.
        notes = [
            "L2 fallback: no feasible candidate under any action; using KEEP with kinematic ETA order.",
            "Headway is computed as positive using T[i]-T[i+1] where vehicles are indexed tail->head.",
        ]
        # naive kinematic ETA based on current speed, clamped to [v_min,v_max]
        def eta(v: VehicleState) -> float:
            v_ref = max(float(cfg.v_min), min(float(cfg.v_max), max(float(v.speed), 0.1)))
            return t_now + float(v.dist_to_stopline) / v_ref

        Ts = [eta(v) for v in vehicles_sorted]
        # enforce ordering: T[i] >= T[i+1]
        # enforce ordering: T[i] >= T[i+1]
        for i in range(n - 2, -1, -1):
            Ts[i] = max(float(Ts[i]), float(Ts[i + 1]))
            
        if snapshot.global_spacetime_gaps or (spacetime_gaps and len(spacetime_gaps) >= n - 1):
            v_ref_h = max(1.0, float(cfg.v_max))
            # Pre-calculate delays for relative correction in fallback
            nominals = [
                t_now
                + float(getattr(v, "pending_stop_duration", 0.0))
                + float(v.dist_to_stopline) / v_ref_h
                for v in vehicles_sorted
            ]
            delays = [float(Ts[i]) - float(nominals[i]) for i in range(n)]

            headways_safety = []
            headways_control = []
            for i in range(n - 1):
                # Safety: local Ts diff
                h_safety = max(0.0, float(Ts[i]) - float(Ts[i + 1]))
                headways_safety.append(h_safety)
                
                rear_v = vehicles_sorted[i]
                h_base = None
                if snapshot.global_spacetime_gaps:
                    h_base = snapshot.global_spacetime_gaps.get(str(rear_v.veh_id))
                if h_base is None and spacetime_gaps and len(spacetime_gaps) >= n - 1:
                    h_base = float(spacetime_gaps[i])
                
                if h_base is not None:
                     # Control: global + relative delay
                    headways_control.append(max(0.0, float(h_base) + float(delays[i]) - float(delays[i+1])))
                else:
                    headways_control.append(h_safety)

            # Boundary gap fallback
            h_base = None
            if snapshot.global_spacetime_gaps and str(vehicles_sorted[n - 1].veh_id) in snapshot.global_spacetime_gaps:
                h_base = float(snapshot.global_spacetime_gaps[str(vehicles_sorted[n - 1].veh_id)])
            elif spacetime_gaps and len(spacetime_gaps) == n:
                h_base = float(spacetime_gaps[n - 1])
            
            if h_base is not None:
                headways_control.append(max(0.0, h_base + float(delays[-1])))
            
            # For Plan output, we use the control headways as they represent the "global" state
            headways = headways_control
        else:
            headways = [float(Ts[i] - Ts[i + 1]) for i in range(n - 1)]

        return Plan(
            t_now=t_now,
            intersection_id=str(ctx.intersection_id),
            signal_action=SignalAction(action="KEEP", delta_t=0.0, cost=0.0),
            per_vehicle=[
                VehiclePlan(
                    veh_id=str(vehicles_sorted[i].veh_id),
                    target_toa=float(Ts[i]),
                    target_speed=0.0,
                    target_accel=0.0,
                    extra_dwell_cmd=0.0,
                    exec_speed_cmd=0.0,
                    exec_mode="INFEASIBLE_FALLBACK",
                )
                for i in range(n)
            ],
            predicted_headways=headways,
            objective_breakdown={
                "J_total": float("inf"),
                "fallback": 1.0,
                "l2_actions_considered": float(diag_actions_considered),
                "l2_cand_combos_total": float(diag_cand_combos_total),
                "l2_cand_combos_dt_feasible": float(diag_cand_combos_dt_feasible),
                "l2_toa_samples_total": float(diag_toa_samples_total),
            },
            infeasible_flag=True,
            notes=notes,
        )

    plan = best[1]
    # Finalize diagnostics counters for the selected plan.
    plan.objective_breakdown = dict(plan.objective_breakdown)
    plan.objective_breakdown.update(
        {
            "l2_actions_considered": float(diag_actions_considered),
            "l2_cand_combos_total": float(diag_cand_combos_total),
            "l2_cand_combos_dt_feasible": float(diag_cand_combos_dt_feasible),
            "l2_toa_samples_total": float(diag_toa_samples_total),
        }
    )
    plan.notes.extend(["车辆列表定义为尾->首，为保证 headway 为正，本实现使用约束：T[i] >= T[i+1]。"])
    plan.notes.extend(best_notes)
    return plan


def plan_network(snapshot: Snapshot, candidates: List[VehicleCandidates], prev_plan: Optional[Plan], spacetime_gaps: Optional[List[float]] = None) -> Plan:
    """Public entry: run L2 given L1 candidates and optional previous plan."""
    # Data Governance Check
    if snapshot.signal.confidence < 0.5:
        # degraded mode: return KEEP + Cruising
        notes = ["Confidence low (<0.5); Degraded to simple cruising."]
        return Plan(
            t_now=snapshot.t_now,
            intersection_id=str(snapshot.intersection_id),
            signal_action=SignalAction(action="KEEP", delta_t=0.0, cost=0.0),
            per_vehicle=[
                VehiclePlan(
                    veh_id=str(v.veh_id),
                    target_toa=snapshot.t_now + float(v.dist_to_stopline) / max(1.0, float(snapshot.config.v_max)), # simple heuristic
                    target_speed=float(snapshot.config.v_max),
                    target_accel=0.0,
                    extra_dwell_cmd=0.0,
                    exec_speed_cmd=float(snapshot.config.v_max), # let L0 clamp
                    exec_mode="DEGRADED",
                )
                for v in snapshot.vehicles
            ],
            predicted_headways=[],
            objective_breakdown={"degraded": 1.0},
            infeasible_flag=False,
            notes=notes,
        )

    ctx = l2_perceive(snapshot, prev_plan)
    return l2_decide(snapshot, candidates, ctx, spacetime_gaps=spacetime_gaps)


def _fallback_candidate_for_vehicle(
    vehicle: VehicleState,
    vc: Optional[VehicleCandidates],
    cfg: ControllerConfig,
    t_now: float,
) -> L1Candidate:
    reach_start = float(getattr(vc, "reachable_min_abs", t_now))
    reach_end = float(getattr(vc, "reachable_max_abs", t_now))
    reach_w = TimeWindow(start=reach_start, end=max(reach_start + 1e-3, reach_end))
    dist = max(0.0, float(vehicle.dist_to_stopline))
    denom_fast = max(reach_w.start - t_now, _EPS)
    denom_slow = max(reach_w.end - t_now, _EPS)
    v_high = dist / denom_fast if dist > 0 else float(cfg.v_min)
    v_low = dist / denom_slow if dist > 0 else float(cfg.v_min)
    v_low = max(float(cfg.v_min), min(float(cfg.v_max), float(v_low)))
    v_high = max(float(cfg.v_min), min(float(cfg.v_max), float(v_high)))
    if v_low > v_high:
        v_low = v_high
    return L1Candidate(
        action="KEEP",
        delta_t=0.0,
        delta_t_hi=0.0,
        cost=0.0,
        base_window=reach_w,
        window=reach_w,
        speed_range=SpeedRange(v_low=float(v_low), v_high=float(v_high)),
        tag="fallback",
    )


def l2_decide_global(
    snapshot: Snapshot,
    candidates: List[VehicleCandidates],
    ctx: L2Context,
    spacetime_gaps: Optional[List[float]] = None,
) -> Plan:
    """Global L2: allow per-vehicle signal actions (no single-action coupling)."""
    cfg = ctx.config
    t_now = float(ctx.t_now)
    vehicles_sorted: List[VehicleState] = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    n = len(vehicles_sorted)

    cand_by_idx = {int(vc.order_index): vc for vc in candidates}

    # Objective weights aligned with l2_decide
    w_align = 0.8
    w_balance = 1.2
    w_signal = 0.2
    w_dwell = 0.02
    w_exec = 0.4
    w_jerk = 0.1
    hard_penalty = 200.0

    per_vehicle_cands: List[List[L1Candidate]] = []
    for idx in range(n):
        v = vehicles_sorted[idx]
        vc = cand_by_idx.get(idx)
        all_cands: List[L1Candidate] = []
        if vc:
            for action in ACTIONS:
                all_cands.extend(vc.by_action.get(action, []))
        if not all_cands:
            all_cands = [_fallback_candidate_for_vehicle(v, vc, cfg, t_now)]
        # Rank candidates globally (low cost, wide window, close to ideal)
        ideal_toa = t_now + float(v.dist_to_stopline) / max(float(v.speed), float(cfg.v_min), 0.1)
        all_cands.sort(
            key=lambda c: (
                float(c.cost),
                -float(c.window.width),
                abs(float(c.window.mid) - float(ideal_toa)),
            )
        )
        per_vehicle_cands.append(all_cands[: int(cfg.top_m)])

    best: Optional[Tuple[float, Plan, Tuple[L1Candidate, ...]]] = None

    for cand_combo in product(*per_vehicle_cands):
        # Build effective windows per vehicle
        effective_windows: List[TimeWindow] = []
        ok_windows = True
        for idx, c in enumerate(cand_combo):
            vc = cand_by_idx.get(idx)
            reach_w = TimeWindow(
                start=float(getattr(vc, "reachable_min_abs", c.window.start)),
                end=float(getattr(vc, "reachable_max_abs", c.window.end)),
            )
            w_start = max(float(c.window.start), float(reach_w.start))
            w_end = min(float(c.window.end), float(reach_w.end))
            if w_end + 1e-9 < w_start:
                ok_windows = False
                break
            effective_windows.append(TimeWindow(start=float(w_start), end=float(w_end)))
        if not ok_windows:
            continue

        time_samples = [
            _sample_times(w.start, w.end, int(cfg.sample_per_window))
            for w in effective_windows
        ]
        for T_combo in product(*time_samples):
            Ts = [float(t) for t in T_combo]

            order_violation = 0.0
            for i in range(n - 1):
                order_violation += max(0.0, float(Ts[i + 1]) - float(Ts[i]))

            headways_safety: List[float] = []
            headways_control: List[float] = []

            v_ref_h = max(1.0, float(cfg.v_max))
            nominals = [
                t_now
                + float(getattr(v, "pending_stop_duration", 0.0))
                + float(v.dist_to_stopline) / v_ref_h
                for v in vehicles_sorted
            ]
            delays = [float(Ts[i]) - float(nominals[i]) for i in range(n)]

            for i in range(n - 1):
                h_safety = max(0.0, float(Ts[i]) - float(Ts[i + 1]))
                headways_safety.append(h_safety)

                rear_v = vehicles_sorted[i]
                h_base = None
                if snapshot.global_spacetime_gaps:
                    h_base = snapshot.global_spacetime_gaps.get(str(rear_v.veh_id))
                if h_base is None and spacetime_gaps and len(spacetime_gaps) >= n - 1:
                    h_base = float(spacetime_gaps[i])
                if h_base is not None:
                    headways_control.append(max(0.0, float(h_base) + float(delays[i]) - float(delays[i + 1])))
                else:
                    headways_control.append(h_safety)

            head_v = vehicles_sorted[-1]
            head_id = str(head_v.veh_id)
            h_external_base = None
            if snapshot.global_spacetime_gaps and head_id in snapshot.global_spacetime_gaps:
                h_external_base = float(snapshot.global_spacetime_gaps[head_id])
            elif spacetime_gaps and len(spacetime_gaps) == n:
                h_external_base = float(spacetime_gaps[-1])
            if h_external_base is not None:
                headways_control.append(max(0.0, h_external_base + float(delays[-1])))

            headway_violation = sum(max(0.0, float(cfg.h_min) - h) for h in headways_safety)

            align = 0.0
            for h in headways_control:
                align += (h - float(cfg.H_target)) ** 2

            balance = 0.0
            if len(headways_control) > 1:
                avg = sum(headways_control) / len(headways_control)
                balance = sum((h - avg) ** 2 for h in headways_control)

            dwell_list = [
                _compute_min_dwell(vehicles_sorted[i], Ts[i], cfg, t_now) for i in range(n)
            ]
            dwell_sum = float(sum(dwell_list))

            # Execution consistency penalty (same as l2_decide)
            accel_violation_sum = 0.0
            jerk_violation_sum = 0.0
            for i, v in enumerate(vehicles_sorted):
                base_t = (
                    float(t_now)
                    + float(getattr(v, "pending_stop_duration", 0.0))
                    + float(dwell_list[i])
                )
                travel = float(Ts[i]) - float(base_t)
                if travel <= _EPS:
                    accel_violation_sum += 1.0
                    continue
                dist = max(0.0, float(v.dist_to_stopline))
                v_ref_raw = dist / travel if dist > 0 else 0.0
                v_ref = max(float(cfg.v_min), min(float(cfg.v_max), float(v_ref_raw)))
                v0 = max(0.0, float(v.speed))
                dt = max(float(cfg.time_step), _EPS)
                a_req = (v_ref - v0) / dt
                if a_req > float(cfg.a_max):
                    accel_violation_sum += (a_req - float(cfg.a_max)) ** 2
                elif a_req < float(cfg.a_min):
                    accel_violation_sum += (float(cfg.a_min) - a_req) ** 2
                if v.accel is not None and float(cfg.jerk_max) > 0:
                    jerk_req = (float(a_req) - float(v.accel)) / dt
                    jerk_violation = max(0.0, abs(float(jerk_req)) - float(cfg.jerk_max))
                    jerk_violation_sum += float(jerk_violation) ** 2

            exec_penalty = w_exec * float(accel_violation_sum) + w_jerk * float(jerk_violation_sum)
            signal_cost = sum(abs(float(c.delta_t)) for c in cand_combo)

            penalty = hard_penalty * (order_violation + headway_violation)
            J = (
                w_align * float(align)
                + w_balance * float(balance)
                + w_signal * float(signal_cost)
                + w_dwell * float(dwell_sum)
                + float(exec_penalty)
                + float(penalty)
            )

            plan = Plan(
                t_now=t_now,
                intersection_id=str(ctx.intersection_id),
                signal_action=SignalAction(action="KEEP", delta_t=0.0, cost=0.0),
                per_vehicle=[
                    VehiclePlan(
                        veh_id=str(vehicles_sorted[i].veh_id),
                        target_toa=float(Ts[i]),
                        target_speed=0.0,
                        target_accel=0.0,
                        extra_dwell_cmd=float(dwell_list[i]),
                        exec_speed_cmd=0.0,
                        exec_mode="PENDING",
                    )
                    for i in range(n)
                ],
                predicted_headways=headways_control,
                objective_breakdown={
                    "J_total": float(J),
                    "align": float(align),
                    "balance": float(balance),
                    "signal_cost": float(signal_cost),
                    "dwell_sum": float(dwell_sum),
                    "exec_penalty": float(exec_penalty),
                    "exec_accel_violation": float(accel_violation_sum),
                    "exec_jerk_violation": float(jerk_violation_sum),
                    "order_violation": float(order_violation),
                    "headway_violation": float(headway_violation),
                    "penalty": float(penalty),
                },
                infeasible_flag=bool(order_violation > 1e-9 or headway_violation > 1e-9),
                notes=["Global L2: per-vehicle signal actions (no single-action coupling)."],
            )

            if best is None or float(J) < float(best[0]):
                best = (float(J), plan, cand_combo)

    if best is None:
        # Fallback: kinematic ETA
        def eta(v: VehicleState) -> float:
            v_ref = max(float(cfg.v_min), min(float(cfg.v_max), max(float(v.speed), 0.1)))
            return t_now + float(v.dist_to_stopline) / v_ref

        Ts = [eta(v) for v in vehicles_sorted]
        for i in range(n - 2, -1, -1):
            Ts[i] = max(float(Ts[i]), float(Ts[i + 1]))

        return Plan(
            t_now=t_now,
            intersection_id=str(ctx.intersection_id),
            signal_action=SignalAction(action="KEEP", delta_t=0.0, cost=0.0),
            per_vehicle=[
                VehiclePlan(
                    veh_id=str(vehicles_sorted[i].veh_id),
                    target_toa=float(Ts[i]),
                    target_speed=0.0,
                    target_accel=0.0,
                    extra_dwell_cmd=0.0,
                    exec_speed_cmd=0.0,
                    exec_mode="INFEASIBLE_FALLBACK",
                )
                for i in range(n)
            ],
            predicted_headways=[float(Ts[i] - Ts[i + 1]) for i in range(n - 1)],
            objective_breakdown={"fallback": 1.0},
            infeasible_flag=True,
            notes=["Global L2 fallback: no feasible candidates."],
        )

    plan = best[1]
    cand_combo = best[2]
    per_vehicle_signal = {}
    for idx, c in enumerate(cand_combo):
        per_vehicle_signal[str(vehicles_sorted[idx].veh_id)] = {
            "action": str(c.action),
            "delta_t": float(c.delta_t),
            "delta_t_hi": float(c.delta_t_hi),
            "tag": str(c.tag),
        }
    plan.debug = plan.debug or {}
    plan.debug["per_vehicle_signal"] = per_vehicle_signal
    return plan


def plan_network_global(
    snapshot: Snapshot,
    candidates: List[VehicleCandidates],
    prev_plan: Optional[Plan],
    spacetime_gaps: Optional[List[float]] = None,
) -> Plan:
    """Global L2 entry: per-vehicle signal actions + global headway objective."""
    ctx = l2_perceive(snapshot, prev_plan)
    return l2_decide_global(snapshot, candidates, ctx, spacetime_gaps=spacetime_gaps)
