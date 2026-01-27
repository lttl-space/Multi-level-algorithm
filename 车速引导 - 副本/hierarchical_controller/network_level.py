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

from .link_level import ACTIONS, reachable_time_bounds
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

                # 1) Internal gaps (rear i -> front i+1).
                for i in range(n - 1):
                    # Safety: purely local ToA difference at the stopline.
                    h_safety = max(0.0, float(Ts[i]) - float(Ts[i + 1]))
                    headways_safety.append(h_safety)

                    # Control: propagate global spacetime headway by relative delay.
                    rear_v = vehicles_sorted[i]
                    h_base = None
                    if snapshot.global_spacetime_gaps:
                        h_base = snapshot.global_spacetime_gaps.get(str(rear_v.veh_id))
                    if h_base is None and spacetime_gaps and len(spacetime_gaps) >= n - 1:
                        try:
                            h_base = float(spacetime_gaps[i])
                        except Exception:
                            h_base = None

                    if h_base is not None:
                        h_pred = float(h_base) + float(delays[i]) - float(delays[i + 1])
                        headways_control.append(max(0.0, float(h_pred)))
                    else:
                        # Fallback: use local stopline headway.
                        headways_control.append(h_safety)

                # 2) Boundary gap for the head vehicle (may be outside this TLS group).
                # This is crucial for single-vehicle ticks: without it, the objective becomes flat and
                # the solver may output effectively random speed commands.
                head_id = str(vehicles_sorted[-1].veh_id)
                h_external_base = None
                if snapshot.global_spacetime_gaps:
                    h_external_base = snapshot.global_spacetime_gaps.get(head_id)
                if h_external_base is None and spacetime_gaps and len(spacetime_gaps) == n:
                    try:
                        h_external_base = float(spacetime_gaps[-1])
                    except Exception:
                        h_external_base = None
                if h_external_base is None and n == 1:
                    # If headway is not observable yet, prefer "no delay" to avoid destabilizing noise.
                    h_external_base = float(cfg.H_target)
                if h_external_base is not None:
                    # Assume the (unknown) front-vehicle delay is ~0 for this local decision.
                    headways_control.append(max(0.0, float(h_external_base) + float(delays[-1])))
                
                headway_violation = sum(max(0.0, float(cfg.h_min) - h) for h in headways_safety)
                ring_headway_violation = 0.0
                # if len(headways_control) == n and n >= 2:
                #     h_ring = float(headways_control[-1])
                #     ring_headway_violation = max(0.0, float(cfg.h_min) - h_ring)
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
                        # print(f"[DEBUG_SPEED] Guidance: action={action}, dt={delta_t:.2f}, T={float(Ts[0]):.2f}, "
                              # f"travel={travel_time:.2f}, dist={dist:.2f}, v_implied={v_implied:.2f} m/s, cost={speed_guidance_cost:.4f}")

                J = (
                    w_align * float(align)
                    + w_balance * float(balance)
                    + w_signal * float(signal_cost)
                    + w_dwell * float(dwell_sum)
                    # + float(switch_cost)  <-- DISABLED per user request
                    # + float(exec_penalty) <-- DISABLED per user request
                    + float(penalty)
                    # + w_speed_guidance * float(speed_guidance_cost) <-- DISABLED per user request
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
                    
                # [DEBUG_L2_DECISION]
                # Log a few interesting candidates (e.g. valid ones) to help explainability
                # if n == 3 and vehicles_sorted[0].veh_id == "bus_3": (sample filter)
                # [DEBUG_L2_DECISION]
                # Log a few interesting candidates (e.g. valid ones) to help explainability
                # if n == 3 and vehicles_sorted[0].veh_id == "bus_3": (sample filter)
                if False: # simplify: log everything for small scenarios
                     v = vehicles_sorted[0]
                     t_travel = float(Ts[0]) - float(t_now) - float(dwell_list[0])
                     speed_implied = float(v.dist_to_stopline) / t_travel if t_travel > 0.1 else 0.0
                     # Detailed log for diagnosis
                     print(f"[L2_SCAN] Action={action} dt={delta_t:.1f} v_implied={speed_implied:.1f} m/s "
                           f"Headways={headways_control} J={J:.2f} (Align={align:.2f} Bal={balance:.2f} Pen={penalty:.2f}) "
                           f"H_base={[snapshot.global_spacetime_gaps.get(str(x.veh_id), -1) for x in vehicles_sorted]}")

    if best is None:
        # Global fallback: no action produced any candidates for at least one vehicle.
        notes = [
            "L2 fallback: no feasible candidate under any action; using KEEP with kinematic ETA order.",
            "Headway is computed as positive using T[i]-T[i+1] where vehicles are indexed tail->head.",
        ]
        if n == 1:
             # print(f"[DEBUG_SPEED] FALLBACK TRIGGERED for single bus {vehicles_sorted[0].veh_id}")
             pass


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
                    headways_control.append(max(0.0, float(h_base) + float(delays[i]) - float(delays[i + 1])))
                else:
                    headways_control.append(h_safety)

            # Boundary gap fallback (head vehicle -> next front vehicle, may be outside this TLS group).
            head_id = str(vehicles_sorted[-1].veh_id)
            h_base = None
            if snapshot.global_spacetime_gaps:
                h_base = snapshot.global_spacetime_gaps.get(head_id)
            if h_base is None and spacetime_gaps and len(spacetime_gaps) == n:
                try:
                    h_base = float(spacetime_gaps[-1])
                except Exception:
                    h_base = None
            if h_base is not None:
                headways_control.append(max(0.0, float(h_base) + float(delays[-1])))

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
    
    # if n == 1:
    #      v_plan = plan.per_vehicle[0]
    #      # rough check of implicit speed in plan
    #      v_state = vehicles_sorted[0]
    #      dist = float(v_state.dist_to_stopline)
    #      travel = float(v_plan.target_toa) - t_now - float(v_plan.extra_dwell_cmd)
    #      spd = dist/travel if travel > 0.1 else 0.0
    #      print(f"[DEBUG_SPEED] L2 Decision: cost={best[0]:.4f}, target_toa={v_plan.target_toa:.2f}, "
    #            f"dwell={v_plan.extra_dwell_cmd:.2f}, implied_v={spd:.2f} m/s")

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

            # Boundary gap (DISABLED)
            # head_v = vehicles_sorted[-1]
            # head_id = str(head_v.veh_id)
            # h_external_base = None
            # if snapshot.global_spacetime_gaps and head_id in snapshot.global_spacetime_gaps:
            #     h_external_base = float(snapshot.global_spacetime_gaps[head_id])
            # elif spacetime_gaps and len(spacetime_gaps) == n:
            #     h_external_base = float(spacetime_gaps[-1])
            # if h_external_base is not None:
            #     headways_control.append(max(0.0, h_external_base + float(delays[-1])))
            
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


def plan_fleet_global(snapshot: Snapshot, prev_plan: Optional[Plan] = None) -> Plan:
    """Fleet-level headway controller (adjacent-only).

    This is a global, bidirectional speed-guidance policy that operates on the full fleet
    ordered tail->head along the loop. It intentionally does NOT attempt traffic-light micro
    adjustment (signal_action is always KEEP) and it does not depend on L1 candidates.

    Important:
      - This controller ONLY considers adjacent headways (i -> i+1). It does NOT include the
        head->tail ring closure gap, by user request.

    Control variable:
      - per-vehicle desired speed (bounded by [v_min, v_max])
      - optional extra dwell when the vehicle is currently at a stop

    Headway model (projection, ring-consistent):
      - Distance gaps are computed from global_distance and route_length.
      - A nominal speed v_nom is derived from (route_length, H_target, n) and clamped to [v_min, v_max].
      - Projected headway h_i = gap_i / v_nom (seconds).
      - One-step prediction: h'_i = h_i + (v_front - v_rear) * dt / v_nom.
    """
    cfg = snapshot.config
    t_now = float(snapshot.t_now)
    dt = max(float(cfg.time_step), _EPS)

    vehicles: List[VehicleState] = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    n = len(vehicles)
    if n <= 0:
        raise ValueError("snapshot.vehicles must be non-empty")

    # Nominal speed for headway projection (clamped).
    loop_len = max(1.0, float(getattr(cfg, "route_length", 0.0) or 0.0))
    v_nom_raw = loop_len / max(float(n) * float(cfg.H_target), _EPS)
    v_nom = float(max(float(cfg.v_min), min(float(cfg.v_max), float(v_nom_raw))))
    v_nom = max(v_nom, 1.0)  # avoid numerical issues in very small loops

    # Current projected headways between adjacent buses (length n-1).
    # Note: intentionally do NOT include the ring-closure gap (head->tail). This matches
    # the "adjacent-only" headway equalization requirement.
    dists = [float(getattr(v, "global_distance", 0.0)) for v in vehicles]
    gaps_m: List[float] = []
    for i in range(max(0, n - 1)):
        # Always take modulo to keep gaps consistent even when odometers differ by > 1 loop.
        gap = (float(dists[i + 1]) - float(dists[i])) % float(loop_len)
        gaps_m.append(float(gap))

    headways_geom = [float(g) / float(v_nom) for g in gaps_m]

    # Prefer true spacetime headways (seconds) if provided.
    # Convention: snapshot.global_spacetime_gaps maps {rear_bus_id: headway_to_front_in_seconds}.
    headways_meas: List[float] = []
    headways_src: List[str] = []
    for i in range(len(headways_geom)):
        rear_id = str(vehicles[i].veh_id)
        h_val: Optional[float] = None
        if snapshot.global_spacetime_gaps:
            try:
                raw = snapshot.global_spacetime_gaps.get(rear_id)
                if raw is not None and float(raw) >= 0.0:
                    h_val = float(raw)
            except Exception:
                h_val = None

        if h_val is None:
            headways_meas.append(float(headways_geom[i]))
            headways_src.append("geom")
        else:
            headways_meas.append(float(h_val))
            headways_src.append("meas")

    # Speed preference: current speed (clipped to controller bounds).
    v_pref: List[float] = []
    for v in vehicles:
        v0 = max(0.0, float(v.speed))
        v_pref.append(float(max(float(cfg.v_min), min(float(cfg.v_max), float(v0)))))

    v_avg = sum(v_pref) / max(1, len(v_pref))
    v_cruise_raw = float(getattr(cfg, "v_cruise", 15.0 / 3.6))
    v_cruise = float(max(float(cfg.v_min), min(float(cfg.v_max), float(v_cruise_raw))))
    v_range = max(0.1, float(cfg.v_max) - float(cfg.v_min))
    # Gains convert headway error (s) into a speed correction (m/s).
    # Heuristic: prioritize catching up to the front (k_front) slightly more than waiting for the rear (k_rear),
    # otherwise the middle vehicle can get "stuck" at v_min when both adjacent headways are too large.
    k_gain = 0.8 * v_range / max(float(cfg.H_target), 1.0)
    k_front = float(k_gain)
    k_rear = float(0.6 * k_gain)

    def _is_green_char(ch: str) -> bool:
        return str(ch) in ("g", "G")

    def _green_speed_intervals(
        *,
        t_now: float,
        dist_m: float,
        green_segments_abs: List[Tuple[float, float]],
        v0: float,
        v_min: float,
        v_max: float,
        a_min: float,
        a_max: float,
        guard_end_s: float,
    ) -> List[Tuple[float, float, float, float]]:
        """Return feasible speed intervals [v_low,v_high] to arrive within some green segment."""
        if dist_m <= 1e-3 or v_max <= v_min + 1e-9:
            return []

        # Reachability bounds (relative travel times) under accel limits.
        try:
            t_min_rel, t_max_rel = reachable_time_bounds(
                dist=float(dist_m),
                v0=float(v0),
                v_min=float(v_min),
                v_max=float(v_max),
                a_min=float(a_min),
                a_max=float(a_max),
            )
        except Exception:
            t_min_rel, t_max_rel = 0.0, float("inf")
        t_min_abs = float(t_now) + float(max(0.0, float(t_min_rel)))
        t_max_abs = float(t_now) + float(max(float(t_min_rel), float(t_max_rel)))

        out: List[Tuple[float, float, float, float]] = []
        for a_raw, b_raw in green_segments_abs:
            a = float(a_raw)
            b = float(b_raw) - float(guard_end_s)
            if b <= t_now + 1e-6:
                continue

            # Feasible arrival time intersection:
            # - within green window [a, b]
            # - within reachability window [t_min_abs, t_max_abs]
            win_start = max(float(a), float(t_min_abs))
            win_end = min(float(b), float(t_max_abs))
            if win_end <= win_start + 1e-6:
                continue

            tau_min = float(win_start) - float(t_now)
            tau_max = float(win_end) - float(t_now)
            v_low = float(dist_m) / max(float(tau_max), _EPS)
            v_high = float(dist_m) / max(float(tau_min), _EPS)
            lo = max(float(v_min), float(v_low))
            hi = min(float(v_max), float(v_high))
            if lo <= hi + 1e-9:
                out.append((float(lo), float(hi), float(win_start), float(win_end)))
        return out

    def _merge_speed_ranges(ranges: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if not ranges:
            return []
        ranges_sorted = sorted([(float(a), float(b)) for a, b in ranges], key=lambda x: float(x[0]))
        merged: List[Tuple[float, float]] = []
        for lo, hi in ranges_sorted:
            lo = float(lo)
            hi = float(hi)
            if hi < lo:
                lo, hi = hi, lo
            if not merged:
                merged.append((float(lo), float(hi)))
                continue
            a, b = merged[-1]
            if float(lo) <= float(b) + 1e-9:
                merged[-1] = (float(a), float(max(float(b), float(hi))))
            else:
                merged.append((float(lo), float(hi)))
        return merged

    def _intersect_speed_sets(
        a: List[Tuple[float, float]], b: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        if not a or not b:
            return []
        a = _merge_speed_ranges(a)
        b = _merge_speed_ranges(b)
        out: List[Tuple[float, float]] = []
        i = 0
        j = 0
        while i < len(a) and j < len(b):
            lo = max(float(a[i][0]), float(b[j][0]))
            hi = min(float(a[i][1]), float(b[j][1]))
            if float(lo) <= float(hi) + 1e-9:
                out.append((float(lo), float(hi)))
            if float(a[i][1]) < float(b[j][1]) - 1e-9:
                i += 1
            else:
                j += 1
        return out

    def _project_speed(
        v: float, intervals: List[Tuple[float, float]], *, no_increase: bool
    ) -> Optional[float]:
        if not intervals:
            return None
        v = float(v)
        best_v = None
        best_cost = 1e18
        for lo, hi in _merge_speed_ranges(intervals):
            cand = float(max(float(lo), min(float(hi), float(v))))
            if no_increase and float(cand) > float(v) + 1e-9:
                cand = float(min(float(hi), float(v)))
                if float(cand) < float(lo) - 1e-9:
                    continue
            cost = abs(float(cand) - float(v))
            if float(cost) < float(best_cost):
                best_cost = float(cost)
                best_v = float(cand)
        return float(best_v) if best_v is not None else None

    # Headway errors (seconds) between adjacent buses.
    errors = [float(h) - float(cfg.H_target) for h in headways_meas]

    # Fleet-global enhancements:
    # - "MPC-lite" ordering: plan from head -> tail so rear buses can reference the planned front speed.
    # - Feedforward/damping: use front_rel_speed (if available) to react early to leader decel/accel.
    # - Green-window constraints: adjust speed to avoid arriving during red (eco-driving) when possible.
    early_threshold_s = -2.0  # do not "help" clearly early vehicles
    leader_range_m = 100.0  # treat immediate leader within this distance as a virtual leader
    leader_speed_buffer = 0.5  # m/s buffer above leader speed for dynamic impedance
    guard_end_s = 0.5  # seconds margin to avoid arriving at phase boundary
    guard_req_s = 1.0  # seconds margin for EXTEND/CALLBACK request
    k_d = float(0.35)  # feedforward gain on front_rel_speed (dimensionless)
    err_deadband_s = 0.0  # lyf 逻辑：不使用误差死区
    k_i = 1.0  # lyf 逻辑：积分项
    k_d2 = 0.15  # lyf 逻辑：leader-of-leader 前馈
    emergency_accel_thresh = -3.5  # m/s^2，紧急制动判定阈值

    prev_by_id: Dict[str, float] = {}
    prev_accel_by_id: Dict[str, float] = {}
    prev_accum_error_by_id: Dict[str, float] = {}
    prev_debug_accum: Dict[str, float] = {}
    if prev_plan is not None:
        try:
            prev_dbg = dict(getattr(prev_plan, "debug") or {})
            prev_debug_accum = dict(prev_dbg.get("speed_integral_accum_error") or {})
        except Exception:
            prev_debug_accum = {}
        try:
            for vp in prev_plan.per_vehicle:
                veh_id_prev = str(vp.veh_id)
                prev_by_id[veh_id_prev] = float(getattr(vp, "target_speed", 0.0))
                prev_accel_by_id[veh_id_prev] = float(getattr(vp, "target_accel", 0.0))
                accum_val = getattr(vp, "accumulated_error", None)
                if accum_val is None:
                    accum_val = prev_debug_accum.get(veh_id_prev, 0.0)
                prev_accum_error_by_id[veh_id_prev] = float(accum_val or 0.0)
        except Exception:
            prev_by_id = {}
            prev_accel_by_id = {}
            prev_accum_error_by_id = {}

    # lyf 逻辑：事件触发的后向增益放大（紧急制动场景）
    is_emergency_global = False
    for v_check in vehicles:
        if v_check.accel is not None and float(v_check.accel) < float(emergency_accel_thresh):
            is_emergency_global = True
            break
    k_rear_eff_global = float(k_rear) * (2.5 if is_emergency_global else 1.0)

    per_vehicle_signal: Dict[str, object] = {}
    per_vehicle_signal_request: Dict[str, object] = {}

    v_best: List[float] = [float(v_cruise) for _ in range(n)]
    new_accum_error_by_id: Dict[str, float] = {}
    for i in reversed(range(n)):
        veh = vehicles[i]
        veh_id = str(veh.veh_id)
        v_self = max(0.0, float(veh.speed))

        e_front = float(errors[i]) if i < len(errors) else 0.0
        e_rear = float(errors[i - 1]) if i - 1 >= 0 else 0.0
        is_early = bool(i < len(errors) and float(e_front) < float(early_threshold_s))
        balanced = False

        # Reference speed (feedforward): head bus uses v_cruise; others follow planned front bus speed.
        v_anchor = float(v_cruise) if i >= n - 1 else float(v_best[i + 1])
        # When headways are already balanced, release the string-following constraint and restore cruise.
        if balanced:
            v_anchor = float(v_cruise)

        # Dynamic impedance / virtual leader: if a (possibly social) leader is close, cap speed near its speed.
        v_leader: Optional[float] = None
        if veh.front_rel_speed is not None:
            v_leader = max(0.0, float(v_self) + float(veh.front_rel_speed))

        v_cap = float(cfg.v_max)
        if veh.front_gap is not None and v_leader is not None and float(veh.front_gap) <= float(leader_range_m):
            v_cap = min(float(v_cap), max(float(cfg.v_min), float(v_leader) + float(leader_speed_buffer)))
            v_anchor = min(float(v_anchor), float(v_cap))

        ff = float(k_d) * float(veh.front_rel_speed) if veh.front_rel_speed is not None else 0.0
        # lyf 逻辑：leader-of-leader 前馈（2nd order）
        if i + 2 < n:
            veh_l2 = vehicles[i + 2]
            v_l2_val = max(0.0, float(veh_l2.speed))
            dv2 = float(v_l2_val) - float(v_self)
            ff += float(k_d2) * float(dv2)

        # Jerk/accel-aware speed change limit (helps mitigate L2 target_toa vs L0 jerk clamp mismatch).
        a_prev = prev_accel_by_id.get(str(veh_id))
        if a_prev is None:
            a_prev = float(veh.accel) if veh.accel is not None else 0.0
        jerk_window = float(cfg.jerk_max) * dt
        a_lo = max(float(cfg.a_min), float(a_prev) - float(jerk_window))
        a_hi = min(float(cfg.a_max), float(a_prev) + float(jerk_window))
        v_rate_lo = max(0.0, float(v_self) + float(a_lo) * dt)
        v_rate_hi = max(0.0, float(v_self) + float(a_hi) * dt)
        # Default bounds (when jerk-limited bounds don't intersect controller bounds).
        v_min_cmd = float(cfg.v_min)
        v_max_cmd = float(v_cap)
        if float(v_rate_hi) >= float(v_rate_lo) - 1e-9:
            lo = max(float(cfg.v_min), float(v_rate_lo))
            hi = min(float(v_cap), float(v_rate_hi))
            if float(hi) >= float(lo) + 1e-6:
                v_min_cmd = float(lo)
                v_max_cmd = float(hi)

        e_front_eff = 0.0 if abs(float(e_front)) <= float(err_deadband_s) else float(e_front)
        # lyf 逻辑：积分项（带防 windup）
        prev_accum = float(prev_accum_error_by_id.get(str(veh_id), 0.0))
        new_accum = float(prev_accum) + float(e_front_eff) * float(dt)
        accum_limit = 200.0
        new_accum = max(-float(accum_limit), min(float(accum_limit), float(new_accum)))
        new_accum_error_by_id[str(veh_id)] = float(new_accum)
        v_integral = float(k_i) * float(new_accum)

        e_rear_eff = 0.0 if abs(float(e_rear)) <= float(err_deadband_s) else float(e_rear)
        k_rear_eff = float(k_rear_eff_global)
        adaptive_scale = 1.0
        v_des = (
            float(v_anchor)
            + float(k_front) * float(e_front_eff)
            - float(k_rear_eff) * float(e_rear_eff)
            + float(ff)
            + float(v_integral)
        )

        # Light smoothing to reduce jitter (by vehicle id).
        if veh_id in prev_by_id:
            v_des = 0.7 * float(v_des) + 0.3 * float(prev_by_id[veh_id])

        v_des = float(max(float(cfg.v_min), min(float(v_cap), float(v_des))))
        v_des = float(max(float(v_min_cmd), min(float(v_max_cmd), float(v_des))))

        # Green-window constraint (if available). We only use it to *slow down* for red in the "early" case
        # (avoid speeding up to catch green when headway is already too small).
        sig_dbg: Dict[str, object] = {
            "v_anchor": float(v_anchor),
            "v_cap": float(v_cap),
            "ff": float(ff),
            "a_prev": float(a_prev),
            "v_rate_lo": float(v_rate_lo),
            "v_rate_hi": float(v_rate_hi),
            "v_min_cmd": float(v_min_cmd),
            "v_max_cmd": float(v_max_cmd),
            "e_front": float(e_front),
            "e_rear": float(e_rear),
            "e_front_eff": float(e_front_eff),
            "e_rear_eff": float(e_rear_eff),
            "k_front": float(k_front),
            "k_rear": float(k_rear),
            "k_rear_eff": float(k_rear_eff),
            "adaptive_scale": float(adaptive_scale),
            "prev_accum_error": float(prev_accum),
            "accum_error": float(new_accum),
            "v_integral": float(v_integral),
            "k_i": float(k_i),
            "k_d2": float(k_d2),
            "is_emergency_global": bool(is_emergency_global),
            "k_rear_eff_global": float(k_rear_eff_global),
            "err_deadband_s": float(err_deadband_s),
            "balanced": bool(balanced),
        }

        # Prefer multi-intersection lookahead if provided (ordered by distance), otherwise fall back to
        # the single next_tl_* fields.
        upcoming_raw = getattr(veh, "upcoming_tls", None)
        upcoming: List[Dict[str, object]] = []
        if isinstance(upcoming_raw, list):
            for item in upcoming_raw:
                if isinstance(item, dict):
                    upcoming.append(item)

        tl_id: Optional[str] = None
        tl_dist: Optional[float] = None
        segs: List[Tuple[float, float]] = []
        conn_state = ""
        remaining = 0.0
        if upcoming:
            first = upcoming[0]
            try:
                tl_id = str(first.get("tl_id")) if first.get("tl_id") is not None else None
            except Exception:
                tl_id = None
            try:
                tl_dist = float(first.get("tl_dist")) if first.get("tl_dist") is not None else None
            except Exception:
                tl_dist = None
            try:
                conn_state = str(first.get("conn_state") or "")
            except Exception:
                conn_state = ""
            try:
                remaining = float(first.get("remaining") or 0.0)
            except Exception:
                remaining = 0.0
            raw_segs = first.get("green_segments_abs") or []
            if isinstance(raw_segs, list):
                try:
                    segs = [(float(a), float(b)) for a, b in raw_segs]
                except Exception:
                    segs = []
        else:
            tl_id = getattr(veh, "next_tl_id", None)
            tl_dist = getattr(veh, "next_tl_dist", None)
            segs_raw = getattr(veh, "next_tl_green_segments_abs", None) or []
            if segs_raw:
                try:
                    segs = [(float(a), float(b)) for a, b in segs_raw]
                except Exception:
                    segs = []
            conn_state = str(getattr(veh, "next_tl_conn_state", "") or "")
            remaining = float(getattr(veh, "next_tl_remaining", 0.0) or 0.0)

        sig_dbg.update({"tl_id": str(tl_id) if tl_id else None, "tl_dist": float(tl_dist) if tl_dist is not None else None})
        sig_dbg.update({"conn_state": str(conn_state), "remaining_to_switch": float(remaining)})

        if tl_id and tl_dist is not None and segs and not bool(veh.at_stop):
            dist_tls = max(0.0, float(tl_dist))
            v_before = float(v_des)

            intervals_first = _green_speed_intervals(
                t_now=float(t_now),
                dist_m=float(dist_tls),
                green_segments_abs=[(float(a), float(b)) for a, b in segs],
                v0=float(v_self),
                v_min=float(v_min_cmd),
                v_max=float(v_max_cmd),
                a_min=float(cfg.a_min),
                a_max=float(cfg.a_max),
                guard_end_s=float(guard_end_s),
            )
            sig_dbg["green_intervals"] = [(float(lo), float(hi)) for lo, hi, _a, _b in intervals_first][:3]

            used_multi = False
            if len(upcoming) >= 2:
                multi_tls_max = 3
                multi_dbg: List[Dict[str, object]] = []
                cur_set: Optional[List[Tuple[float, float]]] = None
                best_set: Optional[List[Tuple[float, float]]] = None
                best_k = 0

                for j, info in enumerate(upcoming[:multi_tls_max]):
                    try:
                        dist_j = float(info.get("tl_dist")) if info.get("tl_dist") is not None else None
                    except Exception:
                        dist_j = None

                    raw_segs_j = info.get("green_segments_abs") or []
                    segs_j: List[Tuple[float, float]] = []
                    if isinstance(raw_segs_j, list):
                        try:
                            segs_j = [(float(a), float(b)) for a, b in raw_segs_j]
                        except Exception:
                            segs_j = []

                    if dist_j is None or not segs_j or float(dist_j) <= 1e-3:
                        break

                    intervals_j = _green_speed_intervals(
                        t_now=float(t_now),
                        dist_m=float(dist_j),
                        green_segments_abs=[(float(a), float(b)) for a, b in segs_j],
                        v0=float(v_self),
                        v_min=float(v_min_cmd),
                        v_max=float(v_max_cmd),
                        a_min=float(cfg.a_min),
                        a_max=float(cfg.a_max),
                        guard_end_s=float(guard_end_s),
                    )
                    ranges_j = [(float(lo), float(hi)) for lo, hi, _a, _b in intervals_j]

                    try:
                        tl_id_j = str(info.get("tl_id")) if info.get("tl_id") is not None else None
                    except Exception:
                        tl_id_j = None
                    multi_dbg.append(
                        {
                            "tl_id": str(tl_id_j) if tl_id_j else None,
                            "tl_dist": float(dist_j),
                            "ranges": [(float(lo), float(hi)) for lo, hi in ranges_j][:3],
                        }
                    )

                    if not ranges_j:
                        break
                    cur_set = ranges_j if cur_set is None else _intersect_speed_sets(cur_set, ranges_j)
                    if cur_set:
                        best_set = list(cur_set)
                        best_k = int(j + 1)
                    else:
                        break

                if best_set is not None and int(best_k) >= 2:
                    v_proj = _project_speed(float(v_before), best_set, no_increase=bool(is_early))
                    if v_proj is not None:
                        v_des = float(v_proj)
                        used_multi = True
                        sig_dbg["green_multi"] = {
                            "k": int(best_k),
                            "intervals": [(float(lo), float(hi)) for lo, hi in best_set][:3],
                            "v_before": float(v_before),
                            "v_after": float(v_des),
                            "per_tls": list(multi_dbg),
                        }

            if not used_multi:
                chosen = None
                best_cost = 1e18
                for lo, hi, a, b in intervals_first:
                    v_cand = float(max(float(lo), min(float(hi), float(v_before))))
                    if is_early and float(v_cand) > float(v_before) + 1e-9:
                        continue
                    cost = abs(float(v_cand) - float(v_before))
                    if cost < best_cost:
                        best_cost = float(cost)
                        chosen = (float(lo), float(hi), float(a), float(b), float(v_cand))

                if chosen is not None:
                    lo, hi, a, b, v_cand = chosen
                    v_des = float(v_cand)
                    sig_dbg.update(
                        {
                            "green_choice": {
                                "v_low": float(lo),
                                "v_high": float(hi),
                                "seg_start": float(a),
                                "seg_end": float(b),
                            },
                            "v_before": float(v_before),
                            "v_after": float(v_des),
                        }
                    )

            arrive_in_green = False
            for lo, hi, a, b in intervals_first:
                if float(lo) - 1e-9 <= float(v_des) <= float(hi) + 1e-9:
                    arrive_in_green = True
                    if "green_choice" not in sig_dbg:
                        sig_dbg["green_choice"] = {
                            "v_low": float(lo),
                            "v_high": float(hi),
                            "seg_start": float(a),
                            "seg_end": float(b),
                        }
                        sig_dbg["v_before"] = float(v_before)
                        sig_dbg["v_after"] = float(v_des)
                    break
            sig_dbg["arrive_in_green"] = bool(arrive_in_green)

            if not arrive_in_green:
                if not _is_green_char(conn_state):
                    next_start = None
                    next_end = None
                    for a, b in segs:
                        if float(a) > float(t_now) + 1e-6:
                            next_start = float(a)
                            next_end = float(b)
                            break
                    if next_start is not None:
                        v_eco = float(dist_tls) / max(float(next_start) - float(t_now), _EPS)
                        if float(v_eco) < float(v_des):
                            v_des = float(max(float(v_min_cmd), min(float(v_des), float(v_eco))))
                        sig_dbg.update(
                            {
                                "eco_speed": float(v_eco),
                                "next_green_start": float(next_start),
                                "next_green_end": float(next_end) if next_end is not None else None,
                            }
                        )

            if (not arrive_in_green) and (not is_early) and float(cfg.delta_t_max) > 1e-6:
                try:
                    t_min_rel, t_max_rel = reachable_time_bounds(
                        dist=float(dist_tls),
                        v0=float(v_self),
                        v_min=float(v_min_cmd),
                        v_max=float(v_max_cmd),
                        a_min=float(cfg.a_min),
                        a_max=float(cfg.a_max),
                    )
                except Exception:
                    t_min_rel, t_max_rel = 0.0, 0.0
                t_min_eta = float(t_now) + float(max(0.0, float(t_min_rel)))
                t_max_eta = float(t_now) + float(max(float(t_min_rel), float(t_max_rel)))
                sig_dbg.update({"t_min_eta": float(t_min_eta), "t_max_eta": float(t_max_eta)})

                req: Optional[Dict[str, object]] = None
                base_priority = float(max(0.0, float(e_front))) ** 2

                if _is_green_char(conn_state):
                    green_end = None
                    for a, b in segs:
                        if float(a) <= float(t_now) + 1e-6 <= float(b) + 1e-6:
                            green_end = float(b)
                            break
                    if green_end is None:
                        green_end = float(t_now) + max(0.0, float(remaining))
                    dt_need = float(t_min_eta) - float(green_end) + float(guard_req_s)
                    if float(dt_need) > 0.1:
                        dt_req = float(min(float(dt_need), float(cfg.delta_t_max)))
                        req = {
                            "tl_id": str(tl_id),
                            "action": "GREEN_EXTEND",
                            "delta_t": float(dt_req),
                            "t_min_eta": float(t_min_eta),
                            "green_end": float(green_end),
                            "reason": "unreachable_without_extend",
                            "priority_score": float(base_priority) / max(float(dt_req), 0.1),
                        }
                else:
                    next_start = None
                    next_end = None
                    for a, b in segs:
                        if float(a) > float(t_now) + 1e-6:
                            next_start = float(a)
                            next_end = float(b)
                            break
                    if next_start is not None and float(t_max_eta) < float(next_start) - 1e-6:
                        dt_need = float(next_start) - float(t_max_eta) + float(guard_req_s)
                        max_cb = max(0.0, float(remaining) - 0.1)
                        dt_req = float(min(float(cfg.delta_t_max), float(max_cb), float(dt_need)))
                        if float(dt_req) > 0.1:
                            req = {
                                "tl_id": str(tl_id),
                                "action": "GREEN_CALLBACK",
                                "delta_t": float(dt_req),
                                "t_max_eta": float(t_max_eta),
                                "next_green_start": float(next_start),
                                "next_green_end": float(next_end) if next_end is not None else None,
                                "reason": "unreachable_without_callback",
                                "priority_score": float(base_priority) / max(float(dt_req), 0.1),
                            }

                if req is not None:
                    per_vehicle_signal_request[str(veh_id)] = dict(req)

        per_vehicle_signal[str(veh_id)] = sig_dbg
        v_best[i] = float(max(float(cfg.v_min), min(float(v_cap), float(v_des))))

    # For reporting/debug, the "current" headways are the measured ones we are controlling against.
    h_best = [float(h) for h in headways_meas]
    avg_h = sum(h_best) / max(1, len(h_best))
    align = sum((float(h) - float(cfg.H_target)) ** 2 for h in h_best)
    balance = sum((float(h) - float(avg_h)) ** 2 for h in h_best)
    J_best = float(3.0 * float(balance) + 1.0 * float(align))

    # Predictive (one-shot) stop dwell suggestion (for real-vehicle deployment):
    # - Trigger BEFORE entering the stop (distance-based), compute a fixed dwell suggestion once,
    #   then keep it unchanged until the stop is passed.
    # - The actual dwell execution should be enforced by the stop/station module; the controller core
    #   only reports the suggestion here (it does not "incrementally hold" per tick anymore).
    #
    # NOTE:
    # - We reuse cfg.max_extra_dwell as the maximum additional holding time (seconds).
    # - Base dwell time should come from input v.pending_stop_duration (planned service time for the upcoming stop).
    TRIGGER_DIST_M = 50.0
    ARRIVAL_DIST_M = 5.0
    k_hold = 0.7
    max_extra_hold_s = max(0.0, float(getattr(cfg, "max_extra_dwell", 0.0) or 0.0))

    prev_stop_state: Dict[str, Dict[str, object]] = {}
    if prev_plan is not None and getattr(prev_plan, "debug", None):
        try:
            prev_dbg = dict(getattr(prev_plan, "debug") or {})
            prev_stop_state = dict((prev_dbg.get("stop_dwell") or {}).get("per_vehicle") or {})
        except Exception:
            prev_stop_state = {}

    stop_state: Dict[str, Dict[str, object]] = {}

    # Execution-layer dwell remains 0 here; real holding should be applied externally by stop controller.
    extra_dwell: List[float] = [0.0 for _ in range(n)]

    for i, v in enumerate(vehicles):
        veh_id = str(v.veh_id)
        dist_m = max(0.0, float(v.dist_to_stopline))
        is_approaching = bool(float(ARRIVAL_DIST_M) < float(dist_m) < float(TRIGGER_DIST_M))
        seen_arrival = bool(dist_m <= float(ARRIVAL_DIST_M) + 1e-6)

        prev = prev_stop_state.get(veh_id) if isinstance(prev_stop_state, dict) else None
        if not isinstance(prev, dict):
            prev = {}

        latched = bool(prev.get("latched", False))
        prev_seen = bool(prev.get("seen_arrival", False))
        seen_arrival = bool(seen_arrival or prev_seen)

        planned_total = float(prev.get("planned_total_dwell_s", 0.0) or 0.0) if latched else 0.0
        planned_extra = float(prev.get("planned_extra_hold_s", 0.0) or 0.0) if latched else 0.0
        base_dwell = float(prev.get("base_dwell_s", 0.0) or 0.0) if latched else 0.0
        trig_time = float(prev.get("trigger_time_abs", 0.0) or 0.0) if latched else 0.0
        trig_dist = float(prev.get("trigger_dist_m", 0.0) or 0.0) if latched else 0.0
        trig_h_rear = float(prev.get("h_rear_s", 0.0) or 0.0) if latched else 0.0
        trig_err = float(prev.get("err_rear_s", 0.0) or 0.0) if latched else 0.0

        # Reset latch after we've "arrived" and then moved away beyond trigger distance (next stop).
        if latched and seen_arrival and float(dist_m) >= float(TRIGGER_DIST_M) + 1e-6:
            latched = False
            planned_total = 0.0
            planned_extra = 0.0
            base_dwell = 0.0
            trig_time = 0.0
            trig_dist = 0.0
            trig_h_rear = 0.0
            trig_err = 0.0
            seen_arrival = False

        # One-shot trigger (distance-based) to compute a fixed dwell suggestion.
        if is_approaching and not latched:
            # Base dwell should be provided by upstream as the planned service time for this upcoming stop.
            base_dwell = max(0.0, float(getattr(v, "pending_stop_duration", 0.0) or 0.0))

            h_rear = None
            if i > 0 and headways_meas:
                try:
                    h_rear = float(headways_meas[i - 1])
                except Exception:
                    h_rear = None

            err = float(h_rear) - float(cfg.H_target) if h_rear is not None else 0.0
            extra = float(k_hold) * float(err) if float(err) > 0.0 else 0.0
            planned_extra = float(max(0.0, min(float(max_extra_hold_s), float(extra))))
            planned_total = float(base_dwell) + float(planned_extra)

            latched = True
            trig_time = float(t_now)
            trig_dist = float(dist_m)
            trig_h_rear = float(h_rear) if h_rear is not None else 0.0
            trig_err = float(err)

        apply_pre_stop_hold = bool(
            latched and not seen_arrival and float(dist_m) < float(TRIGGER_DIST_M) + 1e-6
        )
        extra_dwell[i] = float(planned_extra) if apply_pre_stop_hold else 0.0

        stop_state[veh_id] = {
            "latched": bool(latched),
            "planned_total_dwell_s": float(planned_total) if latched else 0.0,
            "planned_extra_hold_s": float(planned_extra) if latched else 0.0,
            "base_dwell_s": float(base_dwell) if latched else 0.0,
            "trigger_time_abs": float(trig_time) if latched else 0.0,
            "trigger_dist_m": float(trig_dist) if latched else 0.0,
            "h_rear_s": float(trig_h_rear) if latched else 0.0,
            "err_rear_s": float(trig_err) if latched else 0.0,
            "dist_to_stop_m": float(dist_m),
            "is_approaching": bool(is_approaching),
            "seen_arrival": bool(seen_arrival),
            "apply_pre_stop_hold": bool(apply_pre_stop_hold),
            "params": {
                "trigger_dist_m": float(TRIGGER_DIST_M),
                "arrival_dist_m": float(ARRIVAL_DIST_M),
                "k_hold": float(k_hold),
                "max_extra_hold_s": float(max_extra_hold_s),
            },
        }

    # Convert desired speeds to per-vehicle ToA using the provided dist_to_stopline as a control horizon.
    # (The execution layer will further clamp by accel/jerk/safety.)
    per_vehicle: List[VehiclePlan] = []
    for i, v in enumerate(vehicles):
        dist_h = max(1.0, float(v.dist_to_stopline))
        v_des = max(float(cfg.v_min), min(float(cfg.v_max), float(v_best[i])))
        t_travel_des = dist_h / max(float(v_des), _EPS)
        t_travel = float(t_travel_des)
        try:
            t_min_rel, t_max_rel = reachable_time_bounds(
                dist=float(dist_h),
                v0=float(max(0.0, float(v.speed))),
                v_min=float(cfg.v_min),
                v_max=float(cfg.v_max),
                a_min=float(cfg.a_min),
                a_max=float(cfg.a_max),
            )
            if float(t_max_rel) < float(t_min_rel):
                t_min_rel, t_max_rel = float(t_max_rel), float(t_min_rel)
            t_travel = float(min(max(float(t_travel_des), float(t_min_rel)), float(t_max_rel)))
        except Exception:
            t_travel = float(t_travel_des)
        # target_toa is an absolute timestamp (seconds) for reaching the control horizon.
        # It should include:
        #   - pending_stop_duration: remaining planned service time while at_stop (base dwell)
        #   - extra_dwell: additional holding commanded by the controller
        # so that L0 can subtract them to recover pure travel time.
        pending_stop = float(getattr(v, "pending_stop_duration", 0.0) or 0.0)
        target_toa = float(t_now) + float(pending_stop) + float(extra_dwell[i]) + float(t_travel)

        per_vehicle.append(
            VehiclePlan(
                veh_id=str(v.veh_id),
                target_toa=float(target_toa),
                target_speed=float(v_des),
                target_accel=0.0,
                extra_dwell_cmd=float(extra_dwell[i]),
                exec_speed_cmd=0.0,
                exec_mode="PENDING",
                accumulated_error=float(new_accum_error_by_id.get(str(v.veh_id), 0.0)),
            )
        )

    return Plan(
        t_now=float(t_now),
        intersection_id=str(snapshot.intersection_id),
        signal_action=SignalAction(action="KEEP", delta_t=0.0, cost=0.0),
        per_vehicle=per_vehicle,
        predicted_headways=[float(h) for h in h_best],
        objective_breakdown={
            "J_total": float(J_best),
            "align": float(align),
            "balance": float(balance),
            "v_nom": float(v_nom),
            "v_avg": float(v_avg),
            "v_cruise": float(v_cruise),
            "k_front": float(k_front),
            "k_rear": float(k_rear),
            "k_d": float(k_d),
        },
        infeasible_flag=False,
        notes=["Fleet-global controller: adjacent headway balance + target tracking."],
        debug={
            "gaps_m": [float(g) for g in gaps_m],
            "headways_geom": [float(h) for h in headways_geom],
            "headways_meas": [float(h) for h in headways_meas],
            "headways_source": list(headways_src),
            "speeds_des": [float(v) for v in v_best],
            "v_cruise": float(v_cruise),
            "per_vehicle_signal": per_vehicle_signal,
            "per_vehicle_signal_request": per_vehicle_signal_request,
            "speed_integral_accum_error": {str(k): float(v) for k, v in new_accum_error_by_id.items()},
            "speed_control_meta": {
                "is_emergency_global": bool(is_emergency_global),
                "k_rear_eff_global": float(k_rear_eff_global),
                "err_deadband_s": float(err_deadband_s),
                "k_i": float(k_i),
                "k_d2": float(k_d2),
            },
            "stop_dwell": {
                "per_vehicle": stop_state,
            },
        },
    )
