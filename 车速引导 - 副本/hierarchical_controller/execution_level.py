from __future__ import annotations

"""L0 (Execution level): perception -> prediction -> decision.

Transforms target_toa (+ extra_dwell) into executable speed/acceleration commands.

Design goals:
  - Respect v/a/jerk bounds (comfort).
  - Apply following safety clamp when front_gap is too small.
  - Never use "late => always v_max" as a blind rule; always clamp by a/jerk/safety.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .link_level import reachable_time_bounds
from .models import ControllerConfig, Plan, Snapshot, VehiclePlan, VehicleState

_EPS = 1e-6


@dataclass(frozen=True)
class L0Context:
    t_now: float
    dt: float
    cfg: ControllerConfig


def l0_perceive(snapshot: Snapshot) -> L0Context:
    return L0Context(t_now=float(snapshot.t_now), dt=float(snapshot.config.time_step), cfg=snapshot.config)


def _clip(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _predict_reachability(vehicle: VehicleState, cfg: ControllerConfig) -> Tuple[float, float]:
    """Return (t_min_travel, t_max_travel) relative seconds from now (without extra dwell)."""
    return reachable_time_bounds(
        dist=float(vehicle.dist_to_stopline),
        v0=float(vehicle.speed),
        v_min=float(cfg.v_min),
        v_max=float(cfg.v_max),
        a_min=float(cfg.a_min),
        a_max=float(cfg.a_max),
    )


def l0_decide_vehicle(
    vehicle: VehicleState,
    target_toa: float,
    extra_dwell_cmd: float,
    ctx: L0Context,
    prev_accel_cmd: Optional[float],
) -> Tuple[VehiclePlan, float, Dict[str, float]]:
    """Compute executable command for one vehicle.

    Returns:
      - VehiclePlan (updated fields)
      - a_cmd (for controller memory)
      - feedback dict (clamp flags etc.)
    """
    cfg = ctx.cfg
    dt = max(float(ctx.dt), _EPS)
    t_now = float(ctx.t_now)

    allowed_dwell = 0.0
    if bool(vehicle.at_stop):
        allowed_dwell = max(0.0, float(cfg.max_extra_dwell) - float(vehicle.dwell_elapsed))
    dwell = float(extra_dwell_cmd) if bool(vehicle.at_stop) else 0.0
    dwell = _clip(dwell, 0.0, allowed_dwell)
    
    # [FIX] time_to_go must be PURE TRAVEL TIME. 
    # Target_ToA includes pending_stop_duration (base service time), so we must subtract it.
    pending_stop = float(getattr(vehicle, "pending_stop_duration", 0.0))
    time_to_go = float(target_toa) - (t_now + dwell) - pending_stop
    infeasible_time = False
    if time_to_go <= _EPS:
        infeasible_time = True
        time_to_go = _EPS

    dist = max(0.0, float(vehicle.dist_to_stopline))
    v_ref_raw = dist / time_to_go if dist > 0 else 0.0
    v_ref = _clip(v_ref_raw, float(cfg.v_min), float(cfg.v_max))

    # Check basic reachability under accel limits (soft; we don't block, just mark).
    t_min_travel, t_max_travel = _predict_reachability(vehicle, cfg)
    target_travel = float(target_toa) - (t_now + dwell) - float(pending_stop)
    infeasible_kin = bool(target_travel < t_min_travel - 1e-3 or target_travel > t_max_travel + 1e-3)

    # Desired acceleration to approach v_ref in one tick.
    v0 = max(0.0, float(vehicle.speed))
    
    # --- Virtual Leader Smoothing ---
    # To reduce headway oscillations and sharp kinematic clamps, we blend the ToA-based 
    # reference speed with the front vehicle's speed when the gap is moderate.
    front_gap = vehicle.front_gap
    if front_gap is not None and vehicle.front_rel_speed is not None:
        gap = max(0.0, float(front_gap))
        leader_speed = max(0.0, v0 + float(vehicle.front_rel_speed))
        influence_dist = 60.0 # Influence starts at 60m
        if gap < influence_dist:
            alpha = max(0.0, 1.0 - (gap / influence_dist))
            # Blend up to 50% towards leader speed depending on proximity
            v_ref = (1.0 - alpha * 0.5) * v_ref + (alpha * 0.5) * leader_speed
            v_ref = _clip(v_ref, float(cfg.v_min), float(cfg.v_max))

    a_des = (v_ref - v0) / dt
    a_cmd = _clip(a_des, float(cfg.a_min), float(cfg.a_max))
    accel_clamped = bool(abs(a_cmd - a_des) > 1e-9)

    # Jerk limiting: constrain acceleration change.
    a_prev = 0.0
    if prev_accel_cmd is not None:
        a_prev = float(prev_accel_cmd)
    elif vehicle.accel is not None:
        a_prev = float(vehicle.accel)

    jerk_window = float(cfg.jerk_max) * dt
    a_jerk_limited = _clip(a_cmd, a_prev - jerk_window, a_prev + jerk_window)
    jerk_clamped = bool(abs(a_jerk_limited - a_cmd) > 1e-9)
    a_cmd = _clip(a_jerk_limited, float(cfg.a_min), float(cfg.a_max))

    v_cmd = v0 + a_cmd * dt
    v_cmd = _clip(v_cmd, 0.0, float(cfg.v_max))

    exec_mode = "NORMAL"
    if infeasible_time or infeasible_kin:
        exec_mode = "INFEASIBLE_FALLBACK"
    if accel_clamped:
        exec_mode = "ACCEL_CLAMP" if exec_mode == "NORMAL" else exec_mode
    if jerk_clamped:
        exec_mode = "JERK_CLAMP" if exec_mode == "NORMAL" else exec_mode

    # Following safety clamp: if front gap is too small, cap speed conservatively.
    safety_clamped = False
    front_gap = vehicle.front_gap
    if front_gap is not None and float(cfg.safety_gap_min) > _EPS:
        gap = max(0.0, float(front_gap))
        gap_min = float(cfg.safety_gap_min)
        if gap < gap_min:
            # Linear cap by gap ratio.
            v_cap = float(v_cmd) * max(0.0, gap / gap_min)
            # If leader speed is available, do not exceed it in short-gap regime.
            if vehicle.front_rel_speed is not None:
                leader_speed = max(0.0, float(v0) + float(vehicle.front_rel_speed))
                v_cap = min(float(v_cap), float(leader_speed))
            # In critical short-gap region, force additional braking.
            if gap < 0.5 * gap_min:
                v_cap = min(float(v_cap), max(0.0, float(v0) - abs(float(cfg.a_min)) * float(dt)))

            if float(v_cap) < float(v_cmd) - 1e-9:
                safety_clamped = True
                v_cmd = _clip(float(v_cap), 0.0, float(cfg.v_max))
                a_cmd = _clip((float(v_cmd) - float(v0)) / float(dt), float(cfg.a_min), float(cfg.a_max))
                exec_mode = "SAFETY_CLAMP" if exec_mode == "NORMAL" else exec_mode

    plan = VehiclePlan(
        veh_id=str(vehicle.veh_id),
        target_toa=float(target_toa),
        target_speed=float(v_ref),
        target_accel=float(a_cmd),
        extra_dwell_cmd=float(dwell),
        exec_speed_cmd=float(v_cmd),
        exec_mode=str(exec_mode),
    )

    feedback = {
        "accel_clamped": 1.0 if accel_clamped else 0.0,
        "jerk_clamped": 1.0 if jerk_clamped else 0.0,
        "safety_clamped": 1.0 if safety_clamped else 0.0,
        "infeasible_time": 1.0 if infeasible_time else 0.0,
        "infeasible_kin": 1.0 if infeasible_kin else 0.0,
        "speed_error_abs": abs(float(v_cmd) - float(v_ref)),
    }
    return plan, float(a_cmd), feedback


def apply_execution(
    snapshot: Snapshot,
    plan: Plan,
    prev_accel_cmds: Optional[Dict[str, float]] = None,
) -> Tuple[Plan, Dict[str, float]]:
    """Apply L0 to a L2 plan and return an updated Plan + acceleration memory."""
    ctx = l0_perceive(snapshot)
    prev_accel_cmds = dict(prev_accel_cmds or {})

    vehicles_sorted: List[VehicleState] = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    plan_by_id = {vp.veh_id: vp for vp in plan.per_vehicle}

    updated: List[VehiclePlan] = []
    accel_next: Dict[str, float] = dict(prev_accel_cmds)

    # Aggregate feedback
    counts = {
        "accel_clamped": 0.0,
        "jerk_clamped": 0.0,
        "safety_clamped": 0.0,
        "infeasible_time": 0.0,
        "infeasible_kin": 0.0,
        "speed_error_abs_sum": 0.0,
    }

    for v in vehicles_sorted:
        vp = plan_by_id.get(v.veh_id)
        if vp is None:
            # Should not happen; fallback to immediate ETA.
            target_toa = ctx.t_now + float(v.dist_to_stopline) / max(float(ctx.cfg.v_min), 0.1)
            dwell = 0.0
        else:
            target_toa = float(vp.target_toa)
            dwell = float(vp.extra_dwell_cmd)

        updated_vp, a_cmd, fb = l0_decide_vehicle(
            vehicle=v,
            target_toa=target_toa,
            extra_dwell_cmd=dwell,
            ctx=ctx,
            prev_accel_cmd=accel_next.get(v.veh_id),
        )
        updated.append(updated_vp)
        accel_next[str(v.veh_id)] = float(a_cmd)

        counts["accel_clamped"] += fb["accel_clamped"]
        counts["jerk_clamped"] += fb["jerk_clamped"]
        counts["safety_clamped"] += fb["safety_clamped"]
        counts["infeasible_time"] += fb["infeasible_time"]
        counts["infeasible_kin"] += fb["infeasible_kin"]
        counts["speed_error_abs_sum"] += fb["speed_error_abs"]

    n = max(1.0, float(len(updated)))
    plan.objective_breakdown = dict(plan.objective_breakdown)
    plan.objective_breakdown.update(
        {
            "exec_speed_error_mae": counts["speed_error_abs_sum"] / n,
            "exec_safety_clamp_count": counts["safety_clamped"],
            "exec_accel_clamp_count": counts["accel_clamped"],
            "exec_jerk_clamp_count": counts["jerk_clamped"],
            "exec_infeasible_time_count": counts["infeasible_time"],
            "exec_infeasible_kin_count": counts["infeasible_kin"],
        }
    )

    plan.per_vehicle = updated
    return plan, accel_next
