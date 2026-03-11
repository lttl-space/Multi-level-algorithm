from __future__ import annotations

"""L2 (Network level): perception -> prediction -> decision.

The solver is intentionally explainable:
  - Enumerate actions.
  - Enumerate per-vehicle L1 candidates (Top-M).
  - Sample a few points inside each feasible time window.
  - Choose the best combination under a soft-constraint objective.
"""

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .link_level import ACTIONS, reachable_time_bounds, compute_v_ref
from .coordination_layer import adapt_weights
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
NON_CONTROLLABLE_TLS: Set[str] = {"J21"}


def _coerce_headway_value(raw: object) -> Optional[float]:
    try:
        if raw is None:
            return None
        value = float(raw)
    except Exception:
        return None
    if not np.isfinite(value) or value < 0.0:
        return None
    return float(value)


@dataclass(frozen=True)
class L2Context:
    t_now: float
    intersection_id: str
    config: ControllerConfig
    prev_plan: Optional[Plan]


@dataclass(frozen=True)
class _DocTlsOption:
    tl_id: str
    action: SignalActionType
    delta_t: float
    signal_cost: float
    signal_penalty: float
    signal_gain: float
    vehicle_indices: Tuple[int, ...]
    per_vehicle_feasible: Tuple[Tuple[Tuple[L1Candidate, TimeWindow], ...], ...]
    avg_mid_gap: float
    avg_width: float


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


def _collect_pairwise_base_headways(
    vehicles: List[VehicleState],
    global_spacetime_gaps: Optional[Dict[str, float]],
    spacetime_gaps: Optional[List[Optional[float]]],
) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for i in range(max(0, len(vehicles) - 1)):
        rear_v = vehicles[i]
        h_base = None
        if global_spacetime_gaps:
            h_base = _coerce_headway_value(global_spacetime_gaps.get(str(rear_v.veh_id)))
        if h_base is None and spacetime_gaps and len(spacetime_gaps) >= i + 1:
            h_base = _coerce_headway_value(spacetime_gaps[i])
        out.append(h_base)
    return out


def _project_times_with_pairwise_gaps(
    times: List[float],
    windows: List[TimeWindow],
    min_gaps: List[float],
) -> Tuple[List[float], float]:
    """Project sampled ToAs back into box constraints plus pairwise raw-gap constraints."""
    if not times:
        return [], 0.0

    Ts = [float(t) for t in times]
    shift_sum = 0.0
    n = len(Ts)
    if n <= 1:
        if n == 1:
            lo = float(windows[0].start)
            hi = float(windows[0].end)
            target = min(max(float(Ts[0]), float(lo)), float(hi))
            shift_sum += abs(float(target) - float(Ts[0]))
            Ts[0] = float(target)
        return Ts, float(shift_sum)

    gaps = [0.0 for _ in range(n - 1)]
    for i in range(n - 1):
        try:
            gaps[i] = float(min_gaps[i])
        except Exception:
            gaps[i] = 0.0

    # Clamp to each vehicle's time window first.
    for i in range(n):
        lo = float(windows[i].start)
        hi = float(windows[i].end)
        target = min(max(float(Ts[i]), float(lo)), float(hi))
        shift_sum += abs(float(target) - float(Ts[i]))
        Ts[i] = float(target)

    # Alternating projection: rear vehicles may need to be delayed, front vehicles
    # may need to be pulled earlier when rear windows are too tight.
    for _ in range(max(2, 2 * n)):
        changed = False

        for i in range(n - 2, -1, -1):
            lower = max(float(windows[i].start), float(Ts[i + 1]) + float(gaps[i]))
            upper = float(windows[i].end)
            if lower > upper + 1e-9:
                target = float(upper)
            else:
                target = min(max(float(Ts[i]), float(lower)), float(upper))
            if abs(float(target) - float(Ts[i])) > 1e-9:
                shift_sum += abs(float(target) - float(Ts[i]))
                Ts[i] = float(target)
                changed = True

        for i in range(1, n):
            lower = float(windows[i].start)
            upper = min(float(windows[i].end), float(Ts[i - 1]) - float(gaps[i - 1]))
            if upper < lower - 1e-9:
                target = float(lower)
            else:
                target = min(max(float(Ts[i]), float(lower)), float(upper))
            if abs(float(target) - float(Ts[i])) > 1e-9:
                shift_sum += abs(float(target) - float(Ts[i]))
                Ts[i] = float(target)
                changed = True

        if not changed:
            break

    return Ts, float(shift_sum)


def _project_times_with_min_headway(
    times: List[float],
    windows: List[TimeWindow],
    h_min: float,
) -> Tuple[List[float], float]:
    return _project_times_with_pairwise_gaps(
        times,
        windows,
        [float(h_min) for _ in range(max(0, len(times) - 1))],
    )


def _pairwise_raw_gap_targets_from_nominals(
    nominals: List[float],
    base_headways: List[Optional[float]],
    gap_target: float,
    gap_clip: Optional[float] = None,
) -> List[float]:
    """Map desired pairwise control headway to raw ToA gap targets.

    For adjacent vehicles, the doc controller predicts:
      h_pred = h_base + (T_rear - T_rear_nom) - (T_front - T_front_nom)
    Requiring `h_pred >= gap_target` yields a raw ToA lower bound:
      T_rear - T_front >= gap_target - h_base + T_rear_nom - T_front_nom
    This avoids falsely treating different control reference points as a common stopline.
    """
    n = len(nominals)
    out: List[float] = []
    limit = float(gap_clip) if gap_clip is not None else None
    for i in range(max(0, n - 1)):
        h_base = base_headways[i] if i < len(base_headways) else None
        raw_gap = float(gap_target)
        if h_base is not None:
            raw_gap = float(gap_target) - float(h_base) + float(nominals[i]) - float(nominals[i + 1])
        if limit is not None:
            raw_gap = max(-float(limit), min(float(limit), float(raw_gap)))
        out.append(float(raw_gap))
    return out


def _virtual_signed_headway(
    rear_v: VehicleState,
    front_v: VehicleState,
    t_rear: float,
    t_front: float,
    rear_speed: float,
    front_speed: float,
) -> float:
    rear_pos = float(getattr(rear_v, "global_distance", 0.0)) + float(rear_v.control_distance())
    front_pos = float(getattr(front_v, "global_distance", 0.0)) + float(front_v.control_distance())
    common_pos = max(float(rear_pos), float(front_pos))
    rear_eta = float(t_rear) + max(0.0, float(common_pos) - float(rear_pos)) / max(float(rear_speed), _EPS)
    front_eta = float(t_front) + max(0.0, float(common_pos) - float(front_pos)) / max(float(front_speed), _EPS)
    return float(rear_eta) - float(front_eta)


def _clip_time_to_window(value: float, window: TimeWindow) -> float:
    return float(min(max(float(value), float(window.start)), float(window.end)))


def _build_doc_time_proposals(
    windows: List[TimeWindow],
    vehicles: List[VehicleState],
    prev_plan_by_id: Dict[str, VehiclePlan],
    t_now: float,
    cfg: ControllerConfig,
    base_headways: Optional[List[Optional[float]]] = None,
) -> List[List[float]]:
    """Build deterministic ToA seeds before enumerating dense time-sample products."""
    n = len(windows)
    if n <= 0:
        return []

    seen: Set[Tuple[float, ...]] = set()
    proposals: List[List[float]] = []
    gap_clip = max(30.0, 4.0 * float(cfg.H_target), 2.0 * float(cfg.h_min))
    base_gap_list = list(base_headways or [])

    def _register(seed: List[float], min_gaps: List[float]) -> None:
        if len(seed) != n:
            return
        clipped = [_clip_time_to_window(float(seed[i]), windows[i]) for i in range(n)]
        projected, _ = _project_times_with_pairwise_gaps(clipped, windows, list(min_gaps))
        key = tuple(round(float(v), 6) for v in projected)
        if key in seen:
            return
        seen.add(key)
        proposals.append([float(v) for v in projected])

    mids = [float(w.mid) for w in windows]
    starts = [float(w.start) for w in windows]
    ends = [float(w.end) for w in windows]
    nominal_current: List[float] = []
    for i, v in enumerate(vehicles):
        v_ref = max(float(cfg.v_min), min(float(cfg.v_max), max(float(v.speed), 0.1)))
        toa = (
            float(t_now)
            + float(getattr(v, "pending_stop_duration", 0.0))
            + float(v.control_distance()) / float(v_ref)
        )
        nominal_current.append(_clip_time_to_window(float(toa), windows[i]))

    min_gaps_hmin = _pairwise_raw_gap_targets_from_nominals(
        nominal_current,
        base_gap_list,
        float(cfg.h_min),
        gap_clip=gap_clip,
    )
    min_gaps_target = _pairwise_raw_gap_targets_from_nominals(
        nominal_current,
        base_gap_list,
        float(cfg.H_target),
        gap_clip=gap_clip,
    )

    _register(mids, min_gaps_hmin)
    _register(starts, min_gaps_hmin)
    _register(ends, min_gaps_hmin)
    _register(mids, min_gaps_target)
    _register(nominal_current, min_gaps_hmin)
    _register(nominal_current, min_gaps_target)

    if prev_plan_by_id:
        prev_toas = []
        for i, v in enumerate(vehicles):
            prev_vp = prev_plan_by_id.get(str(v.veh_id))
            base = float(prev_vp.target_toa) if prev_vp is not None else float(mids[i])
            prev_toas.append(_clip_time_to_window(base, windows[i]))
        _register(prev_toas, min_gaps_hmin)
        _register(prev_toas, min_gaps_target)

    front_anchor_values = {
        float(windows[-1].start),
        float(windows[-1].mid),
        float(windows[-1].end),
    }
    prev_front = prev_plan_by_id.get(str(vehicles[-1].veh_id))
    if prev_front is not None:
        front_anchor_values.add(_clip_time_to_window(float(prev_front.target_toa), windows[-1]))

    for anchor in front_anchor_values:
        seed = [0.0 for _ in range(n)]
        seed[-1] = _clip_time_to_window(float(anchor), windows[-1])
        for i in range(n - 2, -1, -1):
            seed[i] = _clip_time_to_window(float(seed[i + 1]) + float(cfg.H_target), windows[i])
        _register(seed, min_gaps_hmin)
        _register(seed, min_gaps_target)

    tail_anchor_values = {
        float(windows[0].start),
        float(windows[0].mid),
        float(windows[0].end),
    }
    prev_tail = prev_plan_by_id.get(str(vehicles[0].veh_id))
    if prev_tail is not None:
        tail_anchor_values.add(_clip_time_to_window(float(prev_tail.target_toa), windows[0]))

    for anchor in tail_anchor_values:
        seed = [0.0 for _ in range(n)]
        seed[0] = _clip_time_to_window(float(anchor), windows[0])
        for i in range(1, n):
            seed[i] = _clip_time_to_window(float(seed[i - 1]) - float(cfg.H_target), windows[i])
        _register(seed, min_gaps_hmin)
        _register(seed, min_gaps_target)

    return proposals


def _is_tl_controllable(tl_id: Optional[str]) -> bool:
    if tl_id is None:
        return True
    tl_key = str(tl_id)
    if tl_key.startswith("__NO_TLS_"):
        return False
    return tl_key not in NON_CONTROLLABLE_TLS


def _compute_min_dwell(
    vehicle: VehicleState,
    target_toa: float,
    cfg: ControllerConfig,
    t_now: float,
) -> float:
    """Choose extra dwell for at-stop buses."""
    if not bool(vehicle.at_stop):
        return 0.0
    slack = max(0.0, float(cfg.max_extra_dwell) - float(vehicle.dwell_elapsed))
    base_t = float(t_now) + float(getattr(vehicle, "pending_stop_duration", 0.0))
    v_floor = float(cfg.v_min)

    dwell_need = max(
        0.0,
        float(target_toa) - float(base_t) - float(vehicle.control_distance()) / max(float(v_floor), _EPS),
    )
    return float(min(dwell_need, slack))



def _fallback_candidate_for_vehicle(
    vehicle: VehicleState,
    vc: Optional[VehicleCandidates],
    cfg: ControllerConfig,
    t_now: float,
) -> L1Candidate:
    reach_start = float(getattr(vc, "reachable_min_abs", t_now))
    reach_end = float(getattr(vc, "reachable_max_abs", t_now))
    reach_w = TimeWindow(start=reach_start, end=max(reach_start + 1e-3, reach_end))
    dist = float(vehicle.signal_distance())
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


def _apply_signal_action_window(base: TimeWindow, action: str, delta_t: float) -> TimeWindow:
    dt = max(0.0, float(delta_t))
    if action == "GREEN_EXTEND":
        return TimeWindow(start=float(base.start), end=float(base.end) + float(dt))
    if action == "GREEN_CALLBACK":
        return TimeWindow(start=float(base.start) - float(dt), end=float(base.end) - float(dt))
    return TimeWindow(start=float(base.start), end=float(base.end))


def _build_delta_samples(
    action: str,
    per_vehicle_cands: List[List[L1Candidate]],
    delta_t_max: float,
) -> List[float]:
    if action == "KEEP":
        return [0.0]

    lim = max(0.0, float(delta_t_max))
    vals = {0.0, float(lim)}
    for veh_cands in per_vehicle_cands:
        for c in veh_cands:
            lo = max(0.0, min(float(lim), float(getattr(c, "delta_t", 0.0))))
            hi_raw = float(getattr(c, "delta_t_hi", lo))
            hi = max(lo, min(float(lim), hi_raw))
            vals.add(float(lo))
            vals.add(float(hi))
            vals.add(float((lo + hi) * 0.5))

    xs = sorted(float(v) for v in vals if 0.0 <= float(v) <= float(lim) + 1e-9)
    if len(xs) <= 12:
        return xs

    # Keep search bounded for realtime runs.
    idxs = np.linspace(0, len(xs) - 1, 12)
    reduced = sorted({float(xs[int(round(i))]) for i in idxs})
    return reduced


def _doc_signal_constraints_binding(
    snapshot: Snapshot,
    candidates: List[VehicleCandidates],
) -> Tuple[bool, Dict[str, object]]:
    vehicles_sorted: List[VehicleState] = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    cand_by_idx = {int(vc.order_index): vc for vc in candidates}
    binding = False
    checked = 0
    binding_reasons: Dict[str, Dict[str, object]] = {}

    for v in vehicles_sorted:
        tl_id = str(getattr(v, "next_tl_id", "") or "")
        if not tl_id or tl_id.startswith("__NO_TLS_"):
            continue
        if bool(getattr(v, "signal_locked_keep", False)):
            continue
        vc = cand_by_idx.get(int(v.order_index))
        if vc is None:
            continue

        checked += 1
        reach_lo = float(getattr(vc, "reachable_min_abs", snapshot.t_now))
        reach_hi = float(getattr(vc, "reachable_max_abs", snapshot.t_now))
        reach_span = max(0.0, float(reach_hi) - float(reach_lo))
        keep_cands = list(vc.by_action.get("KEEP", []))
        if not keep_cands:
            binding = True
            binding_reasons[str(v.veh_id)] = {
                "tl_id": str(tl_id),
                "reason": "keep_empty",
            }
            continue

        cover = sum(max(0.0, float(c.window.width)) for c in keep_cands)
        keep_start = min(float(c.window.start) for c in keep_cands)
        keep_end = max(float(c.window.end) for c in keep_cands)
        cover_ratio = 1.0 if reach_span <= 1e-6 else min(1.0, float(cover) / float(reach_span))
        gap_before = max(0.0, float(keep_start) - float(reach_lo))
        gap_after = max(0.0, float(reach_hi) - float(keep_end))
        nonkeep_count = sum(len(vc.by_action.get(a, [])) for a in ACTIONS if a != "KEEP")

        is_binding = bool(
            cover_ratio < 0.98
            or gap_before > 0.5
            or gap_after > 0.5
        )
        if is_binding:
            binding = True
            binding_reasons[str(v.veh_id)] = {
                "tl_id": str(tl_id),
                "reason": "signal_window_binding",
                "coverage_ratio": float(cover_ratio),
                "gap_before_keep": float(gap_before),
                "gap_after_keep": float(gap_after),
                "keep_candidates": int(len(keep_cands)),
                "nonkeep_candidates": int(nonkeep_count),
            }

    return bool(binding), {
        "binding": bool(binding),
        "vehicles_checked": int(checked),
        "binding_reasons": binding_reasons,
    }


def l2_decide_doc_speed(
    snapshot: Snapshot,
    ctx: L2Context,
    signal_binding_debug: Optional[Dict[str, object]] = None,
) -> Plan:
    """Speed-dominant doc mode for non-binding signal scenarios.

    This branch no longer delegates to ``plan_fleet_global``. Instead it solves a
    small adjacent-headway speed coordination problem directly in speed space:

      min_v  w_h ||e + alpha * D v||^2
           + w_rel ||D v||^2
           + w_nom ||v - v_nom||^2
           + w_prev ||v - v_prev||^2
           + w_cur ||v - v_cur||^2

    where:
      - e: current adjacent headway error (seconds), tail->head pairs only
      - D: forward difference operator, (Dv)_i = v_front - v_rear
      - alpha: prediction horizon / reference speed

    The result is converted back to per-vehicle target_toa so that L0 and the
    runner do not need interface changes.
    """
    cfg = ctx.config
    t_now = float(ctx.t_now)
    dt = max(float(cfg.time_step), _EPS)
    vehicles: List[VehicleState] = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    n = len(vehicles)
    if n <= 0:
        raise ValueError("snapshot.vehicles must be non-empty")

    weights = adapt_weights(snapshot)
    w_align = float(max(0.5, 3.0 * float(weights.get("w_align", 0.8))))
    w_rel = float(max(0.2, 0.75 * float(weights.get("w_balance", 1.2))))
    w_nom = float(max(0.2, 0.6 * float(weights.get("w_effort", 1.0))))
    w_cur = float(max(0.1, 0.5 * float(weights.get("w_exec", 0.4))))
    w_prev = float(max(0.1, float(cfg.switch_penalty)))

    loop_len = max(1.0, float(getattr(cfg, "route_length", 0.0) or 0.0))
    h_target_raw = max(float(cfg.H_target), 1.0)
    h_target_min_feasible = loop_len / max(float(n) * float(cfg.v_max), _EPS)
    h_target_max_feasible = loop_len / max(float(n) * max(float(cfg.v_min), _EPS), _EPS)
    h_target_eff = float(h_target_raw)
    v_nom_raw = loop_len / max(float(n) * float(h_target_eff), _EPS)
    v_nom = float(max(float(cfg.v_min), min(float(cfg.v_max), float(v_nom_raw))))
    v_nom = max(float(v_nom), 1.0)

    dists = [float(getattr(v, "global_distance", 0.0)) for v in vehicles]
    gaps_m: List[float] = []
    for i in range(max(0, n - 1)):
        gap = (float(dists[i + 1]) - float(dists[i])) % float(loop_len)
        gaps_m.append(float(gap))
    headways_geom = [float(g) / float(v_nom) for g in gaps_m]

    headways_meas: List[float] = []
    headways_src: List[str] = []
    for i in range(len(headways_geom)):
        rear_id = str(vehicles[i].veh_id)
        h_val: Optional[float] = None
        if snapshot.global_spacetime_gaps:
            h_val = _coerce_headway_value(snapshot.global_spacetime_gaps.get(rear_id))
        if h_val is None:
            h_val = float(headways_geom[i])
            headways_src.append("geom")
        else:
            headways_src.append("meas")
        headways_meas.append(float(h_val))

    prev_speed_by_id: Dict[str, float] = {}
    prev_accel_by_id: Dict[str, float] = {}
    if ctx.prev_plan is not None:
        for vp in ctx.prev_plan.per_vehicle:
            prev_speed_by_id[str(vp.veh_id)] = float(getattr(vp, "target_speed", 0.0) or 0.0)
            prev_accel_by_id[str(vp.veh_id)] = float(getattr(vp, "target_accel", 0.0) or 0.0)

    v_curr = np.array(
        [
            float(max(float(cfg.v_min), min(float(cfg.v_max), max(float(v.speed), 0.0))))
            for v in vehicles
        ],
        dtype=float,
    )
    v_prev = np.array(
        [
            float(
                max(
                    float(cfg.v_min),
                    min(
                        float(cfg.v_max),
                        prev_speed_by_id.get(str(v.veh_id), float(v_curr[i])),
                    ),
                )
            )
            for i, v in enumerate(vehicles)
        ],
        dtype=float,
    )
    v_nom_vec = np.full(n, float(v_nom), dtype=float)

    control_times = [
        float(v.control_distance()) / max(float(v_nom), float(cfg.v_min), 0.1)
        for v in vehicles
        if float(v.control_distance()) > 1e-3
    ]
    if control_times:
        t_pred_raw = float(np.median(np.array(control_times, dtype=float)))
    else:
        t_pred_raw = float(h_target_eff) / 3.0
    t_pred = float(max(3.0 * dt, min(float(t_pred_raw), max(6.0, min(18.0, 0.5 * float(h_target_eff))))))
    alpha = float(t_pred) / max(float(v_nom), 1.0)

    m = max(0, n - 1)
    D = np.zeros((m, n), dtype=float)
    for i in range(m):
        D[i, i] = -1.0
        D[i, i + 1] = 1.0

    errors = np.array([float(h) - float(h_target_eff) for h in headways_meas], dtype=float)
    deadband = float(min(4.0, max(1.5, 0.05 * float(h_target_eff))))
    errors_eff = np.array(
        [
            float(np.sign(e) * max(0.0, abs(float(e)) - float(deadband)))
            for e in list(errors)
        ],
        dtype=float,
    )
    max_abs_err = float(np.max(np.abs(errors_eff))) if errors_eff.size else 0.0
    dynamic_scale = 1.0 + max(0.0, (float(max_abs_err) - 0.15 * float(h_target_eff)) / max(float(h_target_eff), 1.0))
    w_align_eff = float(w_align) * float(dynamic_scale)

    eye = np.eye(n, dtype=float)
    DtD = D.T @ D if m > 0 else np.zeros((n, n), dtype=float)
    system = (
        float(w_align_eff) * (float(alpha) ** 2) * DtD
        + float(w_rel) * DtD
        + (float(w_nom) + float(w_prev) + float(w_cur)) * eye
    )
    rhs = (
        float(w_nom) * v_nom_vec
        + float(w_prev) * v_prev
        + float(w_cur) * v_curr
    )
    if m > 0:
        rhs = rhs - float(w_align_eff) * float(alpha) * (D.T @ errors_eff)

    try:
        v_star = np.linalg.solve(system + 1e-6 * eye, rhs)
    except np.linalg.LinAlgError:
        v_star = np.linalg.lstsq(system + 1e-6 * eye, rhs, rcond=None)[0]
    v_star = np.asarray(v_star, dtype=float).reshape((n,))

    speed_bounds: List[Tuple[float, float]] = []
    safety_caps: List[Optional[float]] = []
    leader_range_m = 100.0
    leader_speed_buffer = 0.5
    for i, v in enumerate(vehicles):
        v_self = max(0.0, float(v.speed))
        lo = float(cfg.v_min)
        hi = float(cfg.v_max)

        pending_stop = float(getattr(v, "pending_stop_duration", 0.0) or 0.0)
        if not bool(v.at_stop) and float(pending_stop) <= float(dt) + 1e-6:
            lo = max(float(lo), float(v_self) + float(cfg.a_min) * float(dt))
            hi = min(float(hi), float(v_self) + float(cfg.a_max) * float(dt))

            a_prev = prev_accel_by_id.get(str(v.veh_id))
            if a_prev is None:
                a_prev = float(v.accel) if v.accel is not None else 0.0
            jerk_window = float(cfg.jerk_max) * float(dt)
            lo = max(float(lo), float(v_self) + max(float(cfg.a_min), float(a_prev) - float(jerk_window)) * float(dt))
            hi = min(float(hi), float(v_self) + min(float(cfg.a_max), float(a_prev) + float(jerk_window)) * float(dt))

        v_cap: Optional[float] = None
        if v.front_gap is not None and v.front_rel_speed is not None:
            gap = max(0.0, float(v.front_gap))
            leader_speed = max(0.0, float(v_self) + float(v.front_rel_speed))
            if gap <= float(leader_range_m):
                v_cap = float(leader_speed) + float(leader_speed_buffer)
                if gap < float(cfg.safety_gap_min):
                    ratio = max(0.0, min(1.0, float(gap) / max(float(cfg.safety_gap_min), 1e-3)))
                    v_cap = min(float(v_cap), max(0.0, float(leader_speed) * float(ratio)))
            if v_cap is not None:
                hi = min(float(hi), float(v_cap))
        if float(hi) < float(lo):
            mid = max(0.0, min(float(cfg.v_max), 0.5 * (float(lo) + float(hi))))
            lo = max(float(cfg.v_min), min(float(cfg.v_max), float(mid)))
            hi = float(lo)
        speed_bounds.append((float(lo), float(hi)))
        safety_caps.append(float(v_cap) if v_cap is not None else None)

    v_target = np.array(
        [
            float(max(speed_bounds[i][0], min(speed_bounds[i][1], float(v_star[i]))))
            for i in range(n)
        ],
        dtype=float,
    )

    predicted_headways: List[float] = []
    for i in range(m):
        h_pred = float(headways_meas[i]) + float(alpha) * (float(v_target[i + 1]) - float(v_target[i]))
        predicted_headways.append(max(0.0, float(h_pred)))

    align = sum((float(h) - float(h_target_eff)) ** 2 for h in predicted_headways)
    balance = 0.0
    if len(predicted_headways) > 1:
        avg_h = sum(predicted_headways) / float(len(predicted_headways))
        balance = sum((float(h) - float(avg_h)) ** 2 for h in predicted_headways)
    rel_speed_cost = float(np.sum((D @ v_target) ** 2)) if m > 0 else 0.0
    nominal_cost = float(np.sum((v_target - v_nom_vec) ** 2))
    current_cost = float(np.sum((v_target - v_curr) ** 2))
    switch_cost = float(np.sum((v_target - v_prev) ** 2))

    per_vehicle: List[VehiclePlan] = []
    per_vehicle_signal: Dict[str, Dict[str, object]] = {}
    tls_count = 0
    accel_refs: List[float] = []
    for i, v in enumerate(vehicles):
        tl_id = str(getattr(v, "next_tl_id", "") or "__NO_TLS_GROUP")
        if tl_id and not tl_id.startswith("__NO_TLS_"):
            tls_count += 1
        target_speed = float(v_target[i])
        accel_ref = (float(target_speed) - max(0.0, float(v.speed))) / float(dt)
        accel_ref = float(max(float(cfg.a_min), min(float(cfg.a_max), float(accel_ref))))
        accel_refs.append(float(accel_ref))
        extra_dwell = 0.0
        target_toa = (
            float(t_now)
            + float(getattr(v, "pending_stop_duration", 0.0))
            + float(v.control_distance()) / max(float(target_speed), _EPS)
        )
        if bool(v.at_stop):
            extra_dwell = _compute_min_dwell(v, float(target_toa), cfg, t_now)
            target_toa += float(extra_dwell)

        per_vehicle.append(
            VehiclePlan(
                veh_id=str(v.veh_id),
                target_toa=float(target_toa),
                target_speed=float(target_speed),
                target_accel=float(accel_ref),
                extra_dwell_cmd=float(extra_dwell),
                exec_speed_cmd=0.0,
                exec_mode="PENDING",
            )
        )
        per_vehicle_signal[str(v.veh_id)] = {
            "tl_id": str(tl_id),
            "action": "KEEP",
            "delta_t": 0.0,
            "delta_t_lo": 0.0,
            "delta_t_hi": 0.0,
            "tag": "speed_mode",
            "window_start": None,
            "window_end": None,
        }

    plan = Plan(
        t_now=float(t_now),
        intersection_id=str(ctx.intersection_id),
        signal_action=SignalAction(action="KEEP", delta_t=0.0, cost=0.0),
        per_vehicle=per_vehicle,
        predicted_headways=[float(h) for h in predicted_headways],
        objective_breakdown={
            "J_total": float(
                float(w_align_eff) * float(align)
                + float(w_rel) * float(rel_speed_cost)
                + float(w_nom) * float(nominal_cost)
                + float(w_cur) * float(current_cost)
                + float(w_prev) * float(switch_cost)
                + float(weights.get("w_balance", 1.2)) * float(balance)
            ),
            "align": float(align),
            "balance": float(balance),
            "rel_speed_cost": float(rel_speed_cost),
            "nominal_cost": float(nominal_cost),
            "current_cost": float(current_cost),
            "switch_cost": float(switch_cost),
            "doc_speed_mode": 1.0,
            "doc_signal_mode": 0.0,
        },
        infeasible_flag=False,
        notes=["Doc L2: speed-dominant adjacent-headway control (non-binding TLS)."],
        debug={
            "headways_geom": [float(h) for h in headways_geom],
            "headways_meas": [float(h) for h in headways_meas],
            "headways_source": list(headways_src),
            "gaps_m": [float(g) for g in gaps_m],
            "speed_bounds": {
                str(v.veh_id): {
                    "lo": float(speed_bounds[i][0]),
                    "hi": float(speed_bounds[i][1]),
                    "safety_cap": safety_caps[i],
                }
                for i, v in enumerate(vehicles)
            },
            "speed_only_meta": {
                "prediction_horizon_s": float(t_pred),
                "alpha_headway": float(alpha),
                "deadband_s": float(deadband),
                "dynamic_scale": float(dynamic_scale),
                "v_nom": float(v_nom),
                "H_target_raw": float(h_target_raw),
                "H_target_effective": float(h_target_eff),
                "H_target_min_feasible": float(h_target_min_feasible),
                "H_target_max_feasible": float(h_target_max_feasible),
            },
        },
    )
    plan.debug["per_vehicle_signal"] = per_vehicle_signal
    plan.debug["doc_global_signal"] = {
        "mode": "speed_only",
        "tls_count": int(tls_count),
        "tls_vector": {},
        "search_stats": {
            "mode": "speed_only",
            "signal_binding": bool((signal_binding_debug or {}).get("binding", False)),
        },
    }
    if signal_binding_debug:
        plan.debug["doc_signal_binding"] = dict(signal_binding_debug)
    return plan


def l2_decide_global(
    snapshot: Snapshot,
    candidates: List[VehicleCandidates],
    ctx: L2Context,
    spacetime_gaps: Optional[List[Optional[float]]] = None,
) -> Plan:
    """Global L2: allow per-vehicle signal actions (no single-action coupling)."""
    cfg = ctx.config
    t_now = float(ctx.t_now)
    vehicles_sorted: List[VehicleState] = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    n = len(vehicles_sorted)

    cand_by_idx = {int(vc.order_index): vc for vc in candidates}

    # Objective weights for global-joint L2.
    weights_global = adapt_weights(snapshot)
    w_align = weights_global["w_align"]
    w_balance = weights_global["w_balance"]
    w_signal = weights_global["w_signal"]
    w_dwell = weights_global.get("w_dwell", 0.02)
    w_exec = weights_global.get("w_exec", 0.4)
    w_jerk = weights_global.get("w_jerk", 0.1)
    w_effort = float(weights_global.get("w_effort", 1.0))
    hard_penalty = weights_global.get("hard_penalty", 200.0)
    w_speed_hint = max(1.0, 1.5 * float(w_align))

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
        ideal_toa = t_now + float(v.signal_distance()) / max(float(v.speed), float(cfg.v_min), 0.1)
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
                + float(v.control_distance()) / v_ref_h
                for v in vehicles_sorted
            ]
            delays = [float(Ts[i]) - float(nominals[i]) for i in range(n)]

            for i in range(n - 1):
                h_safety = max(0.0, float(Ts[i]) - float(Ts[i + 1]))
                headways_safety.append(h_safety)

                rear_v = vehicles_sorted[i]
                h_base = None
                if snapshot.global_spacetime_gaps:
                    h_base = _coerce_headway_value(snapshot.global_spacetime_gaps.get(str(rear_v.veh_id)))
                if h_base is None and spacetime_gaps and len(spacetime_gaps) >= n - 1:
                    h_base = _coerce_headway_value(spacetime_gaps[i])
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
            dynamic_w_align = w_align
            dynamic_scale = 1.0
            for h in headways_control:
                err = abs(float(h) - float(cfg.H_target))
                threshold = 0.2 * float(cfg.H_target)
                scale = 1.0
                if err > threshold:
                    excess_ratio = (err - threshold) / float(cfg.H_target)
                    scale = 1.0 + 5.0 * (excess_ratio ** 2)
                    
                align += scale * (float(h) - float(cfg.H_target)) ** 2
                dynamic_w_align = max(dynamic_w_align, w_align * scale)
                dynamic_scale = max(dynamic_scale, scale)

            local_w_effort = float(w_effort) / max(1.0, np.sqrt(dynamic_scale))
            local_w_exec = float(w_exec) / max(1.0, np.sqrt(dynamic_scale))

            balance = 0.0
            if len(headways_control) > 1:
                avg = sum(headways_control) / len(headways_control)
                balance = sum((h - avg) ** 2 for h in headways_control)

            dwell_list = [
                _compute_min_dwell(vehicles_sorted[i], Ts[i], cfg, t_now) for i in range(n)
            ]
            dwell_sum = float(sum(dwell_list))

            # Execution consistency penalty.
            accel_violation_sum = 0.0
            jerk_violation_sum = 0.0
            speed_hint_cost = 0.0
            effort_cost = 0.0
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
                dist = float(v.control_distance())
                v_ref_raw = dist / travel if dist > 0 else 0.0
                v_ref = max(float(cfg.v_min), min(float(cfg.v_max), float(v_ref_raw)))
                v0 = max(0.0, float(v.speed))
                dt = max(float(cfg.time_step), _EPS)
                a_req = (v_ref - v0) / dt
                effort_cost += float(a_req) ** 2
                if a_req > float(cfg.a_max):
                    accel_violation_sum += (a_req - float(cfg.a_max)) ** 2
                if a_req < float(cfg.a_min):
                    accel_violation_sum += (float(cfg.a_min) - a_req) ** 2
                if v.accel is not None and float(cfg.jerk_max) > 0:
                    jerk_req = (float(a_req) - float(v.accel)) / dt
                    jerk_violation = max(0.0, abs(float(jerk_req)) - float(cfg.jerk_max))
                    jerk_violation_sum += float(jerk_violation) ** 2
                    
                v_anchor = max(
                    float(cfg.v_min),
                    min(float(cfg.v_max), float(getattr(cfg, "v_cruise", 15.0 / 3.6))),
                )

                local_w_speed = w_speed_hint * (dynamic_w_align / max(1e-9, float(w_align)))
                speed_hint_cost += local_w_speed * (float(v_ref) - float(v_anchor)) ** 2

            exec_penalty = local_w_exec * float(accel_violation_sum) + w_jerk * float(jerk_violation_sum)
            signal_cost = sum(abs(float(c.delta_t)) for c in cand_combo)

            penalty = hard_penalty * (order_violation + headway_violation)
            J = (
                w_align * float(align)
                + w_balance * float(balance)
                + w_signal * float(signal_cost)
                + w_dwell * float(dwell_sum)
                + float(exec_penalty)
                + float(local_w_effort) * float(effort_cost)
                + float(penalty)
                + float(speed_hint_cost) # Weight folded internally as local_w_speed
            )

            plan = Plan(
                t_now=t_now,
                intersection_id=str(ctx.intersection_id),
                signal_action=SignalAction(action="KEEP", delta_t=0.0, cost=0.0),
                per_vehicle=[
                    VehiclePlan(
                        veh_id=str(vehicles_sorted[i].veh_id),
                        target_toa=float(Ts[i]),
                        target_speed=compute_v_ref(
                            float(vehicles_sorted[i].control_distance()),
                            t_now,
                            float(Ts[i]),
                            float(dwell_list[i]),
                            float(getattr(vehicles_sorted[i], "pending_stop_duration", 0.0))
                        ),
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
                    "speed_hint_cost": float(speed_hint_cost),
                    "effort_cost": float(effort_cost),
                    "w_effort": float(local_w_effort),
                    "w_speed_hint_base": float(w_speed_hint),
                    "w_align_dynamic": float(dynamic_w_align),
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
            return t_now + float(v.control_distance()) / v_ref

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


def l2_decide_doc_global(
    snapshot: Snapshot,
    candidates: List[VehicleCandidates],
    ctx: L2Context,
    spacetime_gaps: Optional[List[Optional[float]]] = None,
) -> Plan:
    """Document-style L2: optimize a per-TLS signal action vector under one global headway objective."""
    cfg = ctx.config
    t_now = float(ctx.t_now)
    vehicles_sorted: List[VehicleState] = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    n = len(vehicles_sorted)
    cand_by_idx = {int(vc.order_index): vc for vc in candidates}

    weights = adapt_weights(snapshot)
    w_align = float(weights.get("w_align", 0.8))
    w_balance = float(weights.get("w_balance", 1.2))
    w_signal = float(weights.get("w_signal", 0.2))
    w_dwell = float(weights.get("w_dwell", 0.02))
    w_exec = float(weights.get("w_exec", 0.4))
    w_jerk = float(weights.get("w_jerk", 0.1))
    w_effort = float(weights.get("w_effort", 1.0))
    w_switch = max(0.0, float(cfg.switch_penalty))
    hard_penalty = float(weights.get("hard_penalty", 200.0))
    max_options_per_tls = 4
    dt = max(float(cfg.time_step), _EPS)
    gap_clip = max(30.0, 4.0 * float(cfg.H_target), 2.0 * float(cfg.h_min))
    prev_plan_by_id: Dict[str, VehiclePlan] = {}
    if ctx.prev_plan is not None:
        prev_plan_by_id = {str(vp.veh_id): vp for vp in ctx.prev_plan.per_vehicle}
    base_headways = _collect_pairwise_base_headways(
        vehicles_sorted,
        snapshot.global_spacetime_gaps,
        spacetime_gaps,
    )
    group_map: Dict[str, List[int]] = {}
    for idx, v in enumerate(vehicles_sorted):
        tl_id = str(getattr(v, "next_tl_id", "") or f"__NO_TLS_{idx}")
        group_map.setdefault(tl_id, []).append(int(idx))
    tls_groups: List[Tuple[str, List[int]]] = sorted(group_map.items(), key=lambda item: int(item[1][0]))

    search_stats: Dict[str, object] = {
        "mode": "per_tls_vector",
        "tls_count": int(len(tls_groups)),
        "per_tls": {},
        "group_option_combos": 0,
        "window_combos": 0,
    }

    tls_options_all: List[List[_DocTlsOption]] = []
    for tl_id, indices in tls_groups:
        allowed_actions: Tuple[SignalActionType, ...]
        if _is_tl_controllable(str(tl_id)):
            allowed_actions = ACTIONS
        else:
            allowed_actions = ("KEEP",)

        tls_options: List[_DocTlsOption] = []
        tls_stat = {
            "vehicle_count": int(len(indices)),
            "actions_considered": int(len(allowed_actions)),
            "delta_samples": 0,
            "candidate_options": 0,
        }
        denom = max(1, len(indices))
        keep_ref_mid_gap = 0.0
        keep_ref_width = 0.0
        keep_missing_count = 0
        for idx in indices:
            v = vehicles_sorted[idx]
            vc = cand_by_idx.get(idx)
            ideal_toa = t_now + float(v.signal_distance()) / max(float(v.speed), float(cfg.v_min), 0.1)
            keep_candidates: List[L1Candidate] = []
            if vc is not None:
                keep_candidates.extend(vc.by_action.get("KEEP", []))
            if not keep_candidates:
                keep_candidates = [_fallback_candidate_for_vehicle(v, vc, cfg, t_now)]
                keep_missing_count += 1
            best_keep = min(
                keep_candidates,
                key=lambda c: (
                    abs(float(c.window.mid) - float(ideal_toa)),
                    -float(c.window.width),
                    float(c.cost),
                ),
            )
            keep_ref_mid_gap += abs(float(best_keep.window.mid) - float(ideal_toa))
            keep_ref_width += float(best_keep.window.width)
        keep_ref_mid_gap /= float(denom)
        keep_ref_width /= float(denom)

        for action in allowed_actions:
            per_vehicle_action_cands: List[List[L1Candidate]] = []
            action_feasible = True
            for idx in indices:
                v = vehicles_sorted[idx]
                vc = cand_by_idx.get(idx)
                action_cands: List[L1Candidate] = []
                if vc is not None:
                    action_cands.extend(vc.by_action.get(action, []))
                if not action_cands and action == "KEEP":
                    action_cands = [_fallback_candidate_for_vehicle(v, vc, cfg, t_now)]
                if not action_cands:
                    action_feasible = False
                    break
                per_vehicle_action_cands.append(action_cands)

            if not action_feasible:
                continue

            delta_samples = _build_delta_samples(str(action), per_vehicle_action_cands, float(cfg.delta_t_max))
            tls_stat["delta_samples"] = int(tls_stat["delta_samples"]) + int(len(delta_samples))

            for delta_t in delta_samples:
                per_vehicle_feasible: List[Tuple[Tuple[L1Candidate, TimeWindow], ...]] = []
                feasible_delta = True
                avg_mid_gap = 0.0
                avg_width = 0.0

                for local_pos, cand_list in enumerate(per_vehicle_action_cands):
                    idx = int(indices[local_pos])
                    v = vehicles_sorted[idx]
                    vc = cand_by_idx.get(idx)
                    reach_start = float(getattr(vc, "reachable_min_abs", t_now))
                    reach_end = float(getattr(vc, "reachable_max_abs", t_now))
                    if reach_end < reach_start:
                        reach_end = reach_start
                    reach_w = TimeWindow(start=float(reach_start), end=float(reach_end))

                    ideal_toa = t_now + float(v.signal_distance()) / max(float(v.speed), float(cfg.v_min), 0.1)
                    candidates_at_delta: List[Tuple[L1Candidate, TimeWindow]] = []
                    for c in cand_list:
                        lo = max(0.0, float(getattr(c, "delta_t", 0.0)))
                        hi_raw = float(getattr(c, "delta_t_hi", lo))
                        hi = max(lo, hi_raw)
                        if float(delta_t) < float(lo) - 1e-9 or float(delta_t) > float(hi) + 1e-9:
                            continue
                        adjusted = _apply_signal_action_window(c.base_window, str(action), float(delta_t))
                        w_start = max(float(adjusted.start), float(reach_w.start))
                        w_end = min(float(adjusted.end), float(reach_w.end))
                        if w_end + 1e-9 < w_start:
                            continue
                        candidates_at_delta.append(
                            (
                                c,
                                TimeWindow(start=float(w_start), end=float(w_end)),
                            )
                        )

                    if not candidates_at_delta:
                        feasible_delta = False
                        break

                    candidates_at_delta.sort(
                        key=lambda item: (
                            abs(float(item[1].mid) - float(ideal_toa)),
                            -float(item[1].width),
                            float(item[0].cost),
                        )
                    )
                    trimmed = tuple(candidates_at_delta[: int(cfg.top_m)])
                    per_vehicle_feasible.append(trimmed)
                    avg_mid_gap += abs(float(trimmed[0][1].mid) - float(ideal_toa))
                    avg_width += float(trimmed[0][1].width)

                if not feasible_delta:
                    continue

                avg_mid_gap_value = float(avg_mid_gap) / float(denom)
                avg_width_value = float(avg_width) / float(denom)
                signal_cost_raw = abs(float(delta_t))
                signal_gain = 0.0
                if str(action) != "KEEP":
                    signal_gain = max(0.0, float(keep_ref_mid_gap) - float(avg_mid_gap_value))
                    signal_gain += 0.25 * max(0.0, float(avg_width_value) - float(keep_ref_width))
                    if keep_missing_count > 0:
                        signal_gain += 0.5 * float(keep_missing_count)
                signal_penalty = max(0.0, float(signal_cost_raw) - 0.75 * float(signal_gain))
                tls_options.append(
                    _DocTlsOption(
                        tl_id=str(tl_id),
                        action=action,
                        delta_t=float(delta_t),
                        signal_cost=float(signal_cost_raw),
                        signal_penalty=float(signal_penalty),
                        signal_gain=float(signal_gain),
                        vehicle_indices=tuple(int(i) for i in indices),
                        per_vehicle_feasible=tuple(per_vehicle_feasible),
                        avg_mid_gap=float(avg_mid_gap_value),
                        avg_width=float(avg_width_value),
                    )
                )

        tls_options.sort(
            key=lambda opt: (
                float(opt.signal_penalty),
                float(opt.signal_cost),
                float(opt.avg_mid_gap),
                -float(opt.avg_width),
            )
        )
        if not tls_options:
            tls_stat["candidate_options"] = 0
            search_stats["per_tls"][str(tl_id)] = tls_stat
            tls_options_all.append([])
            continue

        tls_options = tls_options[: max_options_per_tls]
        tls_stat["candidate_options"] = int(len(tls_options))
        search_stats["per_tls"][str(tl_id)] = tls_stat
        tls_options_all.append(tls_options)

    best: Optional[
        Tuple[
            Tuple[float, float, float],
            float,
            Plan,
            Tuple[Tuple[L1Candidate, TimeWindow], ...],
            Dict[str, _DocTlsOption],
        ]
    ] = None

    if tls_options_all and all(bool(opts) for opts in tls_options_all):
        for tls_combo in product(*tls_options_all):
            search_stats["group_option_combos"] = int(search_stats["group_option_combos"]) + 1
            per_vehicle_feasible_full: List[Tuple[Tuple[L1Candidate, TimeWindow], ...]] = [tuple() for _ in range(n)]
            selected_tls: Dict[str, _DocTlsOption] = {}
            signal_cost = 0.0
            signal_penalty = 0.0
            signal_gain = 0.0
            for opt in tls_combo:
                selected_tls[str(opt.tl_id)] = opt
                signal_cost += float(opt.signal_cost)
                signal_penalty += float(opt.signal_penalty)
                signal_gain += float(opt.signal_gain)
                for idx_local, veh_idx in enumerate(opt.vehicle_indices):
                    per_vehicle_feasible_full[int(veh_idx)] = opt.per_vehicle_feasible[idx_local]

            if any(not choices for choices in per_vehicle_feasible_full):
                continue

            for cand_combo in product(*per_vehicle_feasible_full):
                search_stats["window_combos"] = int(search_stats["window_combos"]) + 1
                effective_windows = [w for _c, w in cand_combo]
                time_samples = [
                    _sample_times(float(w.start), float(w.end), int(cfg.sample_per_window))
                    for w in effective_windows
                ]
                candidate_time_vectors: List[List[float]] = _build_doc_time_proposals(
                    effective_windows,
                    vehicles_sorted,
                    prev_plan_by_id,
                    float(t_now),
                    cfg,
                    base_headways=base_headways,
                )
                for T_combo in product(*time_samples):
                    candidate_time_vectors.append([float(t) for t in T_combo])

                for raw_times in candidate_time_vectors:
                    speed_hints = [
                        max(
                            float(cfg.v_min),
                            min(
                                float(cfg.v_max),
                                float(
                                    prev_plan_by_id.get(str(v.veh_id)).target_speed
                                    if prev_plan_by_id.get(str(v.veh_id)) is not None
                                    else max(float(v.speed), float(getattr(cfg, "v_cruise", float(cfg.v_min))))
                                ),
                            ),
                        )
                        for v in vehicles_sorted
                    ]
                    nominals = [
                        t_now
                        + float(getattr(v, "pending_stop_duration", 0.0))
                        + float(v.control_distance()) / max(float(speed_hints[i]), _EPS)
                        for i, v in enumerate(vehicles_sorted)
                    ]
                    min_raw_gaps = _pairwise_raw_gap_targets_from_nominals(
                        nominals,
                        base_headways,
                        float(cfg.h_min),
                        gap_clip=gap_clip,
                    )
                    Ts, repair_shift_sum = _project_times_with_min_headway(
                        list(raw_times),
                        effective_windows,
                        0.0,
                    )
                    Ts, extra_shift = _project_times_with_pairwise_gaps(
                        list(Ts),
                        effective_windows,
                        min_raw_gaps,
                    )
                    repair_shift_sum += float(extra_shift)

                    headways_control: List[float] = []
                    delays = [float(Ts[i]) - float(nominals[i]) for i in range(n)]
                    order_violation = 0.0
                    headway_violation = 0.0

                    for i in range(n - 1):
                        h_base = base_headways[i] if i < len(base_headways) else None
                        if h_base is not None:
                            signed_h_ctrl = float(h_base) + float(delays[i]) - float(delays[i + 1])
                        else:
                            signed_h_ctrl = _virtual_signed_headway(
                                vehicles_sorted[i],
                                vehicles_sorted[i + 1],
                                float(Ts[i]),
                                float(Ts[i + 1]),
                                float(speed_hints[i]),
                                float(speed_hints[i + 1]),
                            )
                        order_violation += max(0.0, -float(signed_h_ctrl))
                        headway_violation += max(0.0, float(cfg.h_min) - float(signed_h_ctrl))
                        headways_control.append(max(0.0, float(signed_h_ctrl)))

                    align = sum((float(h) - float(cfg.H_target)) ** 2 for h in headways_control)
                    balance = 0.0
                    if len(headways_control) > 1:
                        avg_h = sum(headways_control) / float(len(headways_control))
                        balance = sum((float(h) - float(avg_h)) ** 2 for h in headways_control)

                    dwell_list = [
                        _compute_min_dwell(vehicles_sorted[i], Ts[i], cfg, t_now) for i in range(n)
                    ]
                    dwell_sum = float(sum(dwell_list))

                    target_speeds = [
                        compute_v_ref(
                            float(vehicles_sorted[i].control_distance()),
                            float(t_now),
                            float(Ts[i]),
                            float(dwell_list[i]),
                            float(getattr(vehicles_sorted[i], "pending_stop_duration", 0.0)),
                        )
                        for i in range(n)
                    ]
                    speed_effort = sum(
                        abs(float(target_speeds[i]) - float(vehicles_sorted[i].speed)) for i in range(n)
                    ) / float(max(1, n))
                    accel_budget = max(abs(float(cfg.a_min)), abs(float(cfg.a_max))) * float(dt)
                    exec_proxy = sum(
                        max(0.0, abs(float(target_speeds[i]) - float(vehicles_sorted[i].speed)) - float(accel_budget))
                        for i in range(n)
                    ) / float(max(1, n))
                    jerk_proxy = 0.0
                    switch_cost = 0.0
                    if prev_plan_by_id:
                        jerk_budget = max(0.0, float(cfg.jerk_max) * float(dt) * float(dt))
                        for i, v in enumerate(vehicles_sorted):
                            prev_vp = prev_plan_by_id.get(str(v.veh_id))
                            if prev_vp is None:
                                continue
                            switch_cost += (
                                abs(float(Ts[i]) - float(prev_vp.target_toa))
                                + 0.5 * abs(float(dwell_list[i]) - float(prev_vp.extra_dwell_cmd))
                                + 0.25 * abs(float(target_speeds[i]) - float(prev_vp.target_speed))
                            )
                            jerk_proxy += max(
                                0.0,
                                abs(float(target_speeds[i]) - float(prev_vp.target_speed)) - float(jerk_budget),
                            )
                        switch_cost /= float(max(1, n))
                        jerk_proxy /= float(max(1, n))

                    penalty = float(hard_penalty) * (float(order_violation) + float(headway_violation))
                    J = (
                        float(w_align) * float(align)
                        + float(w_balance) * float(balance)
                        + float(w_signal) * float(signal_penalty)
                        + float(w_dwell) * float(dwell_sum)
                        + float(w_exec) * float(exec_proxy)
                        + 0.25 * float(w_effort) * float(speed_effort)
                        + float(w_jerk) * float(jerk_proxy)
                        + float(w_switch) * float(switch_cost)
                        + 0.1 * float(w_switch) * float(repair_shift_sum)
                        + float(penalty)
                    )

                    primary_signal = SignalAction(action="KEEP", delta_t=0.0, cost=float(signal_penalty))
                    if len(selected_tls) == 1:
                        only = next(iter(selected_tls.values()))
                        primary_signal = SignalAction(
                            action=str(only.action),
                            delta_t=float(only.delta_t),
                            cost=float(signal_penalty),
                        )

                    plan = Plan(
                        t_now=float(t_now),
                        intersection_id=str(ctx.intersection_id),
                        signal_action=primary_signal,
                        per_vehicle=[
                            VehiclePlan(
                                veh_id=str(vehicles_sorted[i].veh_id),
                                target_toa=float(Ts[i]),
                                target_speed=float(target_speeds[i]),
                                target_accel=0.0,
                                extra_dwell_cmd=float(dwell_list[i]),
                                exec_speed_cmd=0.0,
                                exec_mode="PENDING",
                            )
                            for i in range(n)
                        ],
                        predicted_headways=[float(h) for h in headways_control],
                        objective_breakdown={
                            "J_total": float(J),
                            "align": float(align),
                            "balance": float(balance),
                            "signal_cost": float(signal_cost),
                            "signal_penalty": float(signal_penalty),
                            "signal_gain": float(signal_gain),
                            "dwell_sum": float(dwell_sum),
                            "speed_effort": float(speed_effort),
                            "exec_proxy": float(exec_proxy),
                            "jerk_proxy": float(jerk_proxy),
                            "switch_cost": float(switch_cost),
                            "repair_shift_sum": float(repair_shift_sum),
                            "order_violation": float(order_violation),
                            "headway_violation": float(headway_violation),
                            "penalty": float(penalty),
                            "tls_group_count": float(len(selected_tls)),
                        },
                        infeasible_flag=bool(order_violation > 1e-9 or headway_violation > 1e-9),
                        notes=["Doc L2: per-TLS signal vector + global headway objective."],
                    )

                    violation_total = float(order_violation) + float(headway_violation)
                    selection_key = (
                        1.0 if bool(plan.infeasible_flag) else 0.0,
                        float(violation_total),
                        float(J),
                    )
                    if best is None or tuple(selection_key) < tuple(best[0]):
                        best = (selection_key, float(J), plan, cand_combo, dict(selected_tls))

    if best is None:
        def eta(v: VehicleState) -> float:
            v_ref = max(float(cfg.v_min), min(float(cfg.v_max), max(float(v.speed), 0.1)))
            return float(t_now) + float(v.control_distance()) / float(v_ref)

        Ts = [eta(v) for v in vehicles_sorted]
        speed_hints = [
            max(float(cfg.v_min), min(float(cfg.v_max), max(float(v.speed), float(getattr(cfg, "v_cruise", float(cfg.v_min))))))
            for v in vehicles_sorted
        ]
        fallback_headways: List[float] = []
        for i in range(n - 1):
            h_base = base_headways[i] if i < len(base_headways) else None
            if h_base is not None:
                fallback_headways.append(float(h_base))
            else:
                fallback_headways.append(
                    max(
                        0.0,
                        _virtual_signed_headway(
                            vehicles_sorted[i],
                            vehicles_sorted[i + 1],
                            float(Ts[i]),
                            float(Ts[i + 1]),
                            float(speed_hints[i]),
                            float(speed_hints[i + 1]),
                        ),
                    )
                )

        fallback = Plan(
            t_now=float(t_now),
            intersection_id=str(ctx.intersection_id),
            signal_action=SignalAction(action="KEEP", delta_t=0.0, cost=0.0),
            per_vehicle=[
                VehiclePlan(
                    veh_id=str(vehicles_sorted[i].veh_id),
                    target_toa=float(Ts[i]),
                    target_speed=compute_v_ref(
                        float(vehicles_sorted[i].control_distance()),
                        float(t_now),
                        float(Ts[i]),
                        0.0,
                        float(getattr(vehicles_sorted[i], "pending_stop_duration", 0.0)),
                    ),
                    target_accel=0.0,
                    extra_dwell_cmd=0.0,
                    exec_speed_cmd=0.0,
                    exec_mode="INFEASIBLE_FALLBACK",
                )
                for i in range(n)
            ],
            predicted_headways=[float(h) for h in fallback_headways],
            objective_breakdown={"fallback": 1.0},
            infeasible_flag=True,
            notes=["Doc L2 fallback: no feasible per-TLS signal vector."],
            debug={"doc_global_signal": {"mode": "per_tls_vector", "search_stats": search_stats}},
        )
        return fallback

    plan = best[2]
    selected = best[3]
    selected_tls = best[4]
    per_vehicle_signal: Dict[str, Dict[str, object]] = {}
    for idx, (cand, win) in enumerate(selected):
        tl_id = str(getattr(vehicles_sorted[idx], "next_tl_id", "") or f"__NO_TLS_{idx}")
        chosen_tls = selected_tls.get(str(tl_id))
        action = str(chosen_tls.action) if chosen_tls is not None else "KEEP"
        delta_t = float(chosen_tls.delta_t) if chosen_tls is not None else 0.0
        per_vehicle_signal[str(vehicles_sorted[idx].veh_id)] = {
            "tl_id": str(tl_id),
            "action": str(action),
            "delta_t": float(delta_t),
            "delta_t_lo": float(getattr(cand, "delta_t", 0.0)),
            "delta_t_hi": float(getattr(cand, "delta_t_hi", getattr(cand, "delta_t", 0.0))),
            "tag": str(getattr(cand, "tag", "")),
            "window_start": float(win.start),
            "window_end": float(win.end),
        }

    plan.debug = plan.debug or {}
    plan.debug["per_vehicle_signal"] = per_vehicle_signal
    tls_vector = {
        str(tl_id): {
            "action": str(opt.action),
            "delta_t": float(opt.delta_t),
            "signal_cost": float(opt.signal_cost),
            "signal_penalty": float(opt.signal_penalty),
            "signal_gain": float(opt.signal_gain),
            "vehicle_count": int(len(opt.vehicle_indices)),
        }
        for tl_id, opt in selected_tls.items()
    }
    plan.debug["doc_global_signal"] = {
        "mode": "per_tls_vector",
        "tls_count": int(len(tls_vector)),
        "tls_vector": tls_vector,
        "search_stats": search_stats,
    }
    return plan


def plan_network_global(
    snapshot: Snapshot,
    candidates: List[VehicleCandidates],
    prev_plan: Optional[Plan],
    spacetime_gaps: Optional[List[Optional[float]]] = None,
) -> Plan:
    """Global L2 entry: per-vehicle signal actions + global headway objective."""
    ctx = l2_perceive(snapshot, prev_plan)
    return l2_decide_global(snapshot, candidates, ctx, spacetime_gaps=spacetime_gaps)


def plan_network_doc(
    snapshot: Snapshot,
    candidates: List[VehicleCandidates],
    prev_plan: Optional[Plan],
    spacetime_gaps: Optional[List[Optional[float]]] = None,
) -> Plan:
    """Document-style L2 entry with automatic speed/signal mode switching."""
    ctx = l2_perceive(snapshot, prev_plan)
    signal_binding, binding_debug = _doc_signal_constraints_binding(snapshot, candidates)
    if not bool(signal_binding):
        return l2_decide_doc_speed(snapshot, ctx, signal_binding_debug=binding_debug)

    plan = l2_decide_doc_global(snapshot, candidates, ctx, spacetime_gaps=spacetime_gaps)
    plan.debug = dict(plan.debug or {})
    plan.debug["doc_signal_binding"] = dict(binding_debug)
    plan.objective_breakdown = dict(plan.objective_breakdown)
    plan.objective_breakdown["doc_speed_mode"] = 0.0
    plan.objective_breakdown["doc_signal_mode"] = 1.0
    plan.notes = list(plan.notes) + ["Doc L2: signal-coupled mode (signal windows binding)."]
    return plan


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
    h_target_raw = max(float(cfg.H_target), 1.0)
    h_target_min_feasible = loop_len / max(float(n) * float(cfg.v_max), _EPS)
    h_target_max_feasible = loop_len / max(float(n) * max(float(cfg.v_min), _EPS), _EPS)
    # User preference: do not clamp the target by loop-level feasibility.
    # Keep min/max only for diagnostics.
    h_target_eff = float(h_target_raw)
    v_nom_raw = loop_len / max(float(n) * float(h_target_eff), _EPS)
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
    k_gain = 0.45 * v_range / max(float(h_target_eff), 1.0)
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
    errors = [float(h) - float(h_target_eff) for h in headways_meas]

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
    err_deadband_s = 3.0  # avoid reacting to tiny headway noise
    k_i = 0.2  # weaker integral action to reduce speed oscillation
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
        e_rear_eff = 0.0 if abs(float(e_rear)) <= float(err_deadband_s) else float(e_rear)
        k_rear_eff = float(k_rear_eff_global)
        adaptive_scale = 1.0

        # Provisional speed without integral term, used for anti-windup detection.
        v_no_i = (
            float(v_anchor)
            + float(k_front) * float(e_front_eff)
            - float(k_rear_eff) * float(e_rear_eff)
            + float(ff)
        )
        if veh_id in prev_by_id:
            v_no_i = 0.9 * float(v_no_i) + 0.1 * float(prev_by_id[veh_id])
        v_no_i = float(max(float(cfg.v_min), min(float(v_cap), float(v_no_i))))
        v_no_i = float(max(float(v_min_cmd), min(float(v_max_cmd), float(v_no_i))))

        # lyf 逻辑：积分项（带防 windup）
        prev_accum = float(prev_accum_error_by_id.get(str(veh_id), 0.0))
        if (float(v_no_i) >= float(v_max_cmd) - 1e-6 and float(e_front_eff) > 0.0) or (
            float(v_no_i) <= float(v_min_cmd) + 1e-6 and float(e_front_eff) < 0.0
        ):
            # Anti-windup: do not integrate in the direction that is currently saturating.
            new_accum = float(prev_accum)
        else:
            new_accum = float(prev_accum) + float(e_front_eff) * float(dt)
        accum_limit = 200.0
        new_accum = max(-float(accum_limit), min(float(accum_limit), float(new_accum)))
        new_accum_error_by_id[str(veh_id)] = float(new_accum)
        v_integral = float(k_i) * float(new_accum)

        v_des = float(v_no_i) + float(v_integral)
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
        tl_controllable = _is_tl_controllable(tl_id)
        sig_dbg.update({"tl_controllable": bool(tl_controllable)})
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

            if (not arrive_in_green) and (not is_early) and float(cfg.delta_t_max) > 1e-6 and bool(tl_controllable):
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
    align = sum((float(h) - float(h_target_eff)) ** 2 for h in h_best)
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
        dist_m = float(v.control_distance())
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

            err = float(h_rear) - float(h_target_eff) if h_rear is not None else 0.0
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
        dist_h = max(1.0, float(v.control_distance()))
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
            "H_target_raw": float(h_target_raw),
            "H_target_effective": float(h_target_eff),
            "H_target_min_feasible": float(h_target_min_feasible),
            "H_target_max_feasible": float(h_target_max_feasible),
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
                "H_target_raw": float(h_target_raw),
                "H_target_effective": float(h_target_eff),
                "H_target_min_feasible": float(h_target_min_feasible),
                "H_target_max_feasible": float(h_target_max_feasible),
            },
            "stop_dwell": {
                "per_vehicle": stop_state,
            },
        },
    )
