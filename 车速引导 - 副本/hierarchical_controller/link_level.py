from __future__ import annotations

"""L1 (Link level): perception -> prediction -> decision.

Given a synchronized Snapshot, generate per-vehicle feasible-domain candidates Fi.

Key outputs:
  - For each vehicle i, candidates are grouped by action to support the L2 global constraint:
      "one intersection => one global signal action + delta_t".
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .models import (
    ControllerConfig,
    L1Candidate,
    SignalActionType,
    SignalState,
    Snapshot,
    SpeedRange,
    TimeWindow,
    VehicleCandidates,
    VehicleState,
)

ACTIONS: Tuple[SignalActionType, ...] = (
    "KEEP",
    "GREEN_EXTEND",
    "GREEN_CALLBACK",
)

_EPS = 1e-6


@dataclass(frozen=True)
class L1Context:
    t_now: float
    signal: SignalState
    config: ControllerConfig
    base_green_windows: List[TimeWindow]
    allowed_actions: Tuple[SignalActionType, ...]


@dataclass(frozen=True)
class Reachability:
    """Reachability prediction for a single vehicle."""

    t_min_abs: float
    t_max_abs: float
    travel_time_min: float
    travel_time_max: float
    dwell_slack: float


def l1_perceive(snapshot: Snapshot) -> L1Context:
    """L1-Perception: build base green windows for the next horizon cycles."""
    t_now = float(snapshot.t_now)
    signal = snapshot.signal
    cfg = snapshot.config

    # Shrink green windows slightly to reduce boundary misses under execution clamps.
    # Use 2 simulation steps as safety margin (min 0.1s).
    guard = max(0.1, 2.0 * float(cfg.time_step))

    def _add_window(start: float, end: float) -> None:
        # Only shrink the end boundary: arriving slightly early can wait at the stopline,
        # but arriving late may miss the green due to L0 clamps / disturbances.
        s = float(start)
        e = float(end) - float(guard)
        if e <= s + 1e-9:
            return
        if e < t_now - 1e-3:
            return
        base.append(TimeWindow(start=s, end=e))

    base: List[TimeWindow] = []
    # Multi-segment mode: use explicit green segments if available.
    if signal.green_segments_abs:
        segments = [(float(a), float(b)) for a, b in signal.green_segments_abs if float(b) > float(a)]
        for k in range(int(cfg.horizon_cycles)):
            shift = k * float(signal.cycle)
            for a, b in segments:
                _add_window(a + shift, b + shift)
    else:
        for k in range(int(cfg.horizon_cycles)):
            start = float(signal.green_start_abs) + k * float(signal.cycle)
            end = float(signal.green_end_abs) + k * float(signal.cycle)
            _add_window(start, end)

    # If the provided window is current/next, base should not be empty; but keep a fallback.
    if not base:
        base.append(TimeWindow(start=float(signal.green_start_abs), end=float(signal.green_end_abs)))

    # Only allow GREEN_EXTEND when currently green; otherwise allow GREEN_CALLBACK.
    is_green_now = bool(float(signal.green_start_abs) <= t_now < float(signal.green_end_abs))
    allowed: List[SignalActionType] = ["KEEP"]
    if is_green_now:
        allowed.append("GREEN_EXTEND")
    else:
        allowed.append("GREEN_CALLBACK")

    return L1Context(
        t_now=t_now,
        signal=signal,
        config=cfg,
        base_green_windows=base,
        allowed_actions=tuple(allowed),
    )


def _solve_time_for_distance(dist: float, v0: float, a: float) -> float:
    """Solve dist = v0*t + 0.5*a*t^2 for t>=0, assuming a!=0 and dist>=0."""
    # 0.5*a*t^2 + v0*t - dist = 0
    A = 0.5 * a
    B = v0
    C = -dist
    disc = B * B - 4.0 * A * C
    if disc < 0:
        disc = 0.0
    t = (-B + float(np.sqrt(disc))) / (2.0 * A)
    return max(0.0, float(t))


def reachable_time_bounds(
    dist: float,
    v0: float,
    v_min: float,
    v_max: float,
    a_min: float,
    a_max: float,
) -> Tuple[float, float]:
    """Compute approximate travel time bounds to cover `dist` meters.

    This uses a simple two-stage model:
      - Minimum time: accelerate at a_max up to v_max, then cruise at v_max.
      - Maximum time: decelerate/accelerate to v_min using the fastest way to reach v_min, then cruise at v_min.

    Notes:
      - v_min is treated as the minimum *reference* speed (L0 will clamp), not a strict instantaneous constraint.
      - If the distance is too short to reach the target speed, solve with constant acceleration.
    """
    dist = max(0.0, float(dist))
    v0 = max(0.0, min(float(v0), float(v_max)))
    v_min = max(0.0, float(v_min))
    v_max = max(v_min + _EPS, float(v_max))

    if abs(a_min) <= _EPS and a_max <= _EPS:
        t_const = dist / max(v0, _EPS)
        return float(t_const), float(t_const)

    # --- t_min (fastest) ---
    if a_max <= 0:
        t_min = dist / max(v0, v_max, _EPS)
    else:
        if v0 >= v_max - 1e-9:
            t_min = dist / max(v_max, _EPS)
        else:
            d_acc = (v_max * v_max - v0 * v0) / (2.0 * a_max)
            if dist <= d_acc + 1e-9:
                t_min = _solve_time_for_distance(dist, v0, a_max)
            else:
                t_acc = (v_max - v0) / a_max
                t_cruise = (dist - d_acc) / v_max
                t_min = t_acc + t_cruise

    # --- t_max (slowest under v_min cruise) ---
    if v_min <= _EPS:
        # Degenerate: no minimum speed; without dwell this could be arbitrarily large.
        t_max = dist / max(v0, _EPS)
        return float(t_min), float(max(t_min, t_max))

    if abs(a_min) <= _EPS and a_max <= _EPS:
        # No acceleration authority; bound by constant-speed travel at v0.
        # We cannot reach v_min if v0 > v_min, nor v_max if v0 < v_max.
        cruise_time = dist / max(v0, _EPS)
        t_min = t_max = cruise_time
        return float(t_min), float(t_max)

    if v0 > v_min + 1e-9 and a_min < 0:
        dec = abs(a_min)
        d_dec = (v0 * v0 - v_min * v_min) / (2.0 * dec)
        if dist <= d_dec + 1e-9:
            # Dist is too short to reach v_min; decelerate as much as possible.
            t_max = _solve_time_for_distance(dist, v0, -dec)
        else:
            t_dec = (v0 - v_min) / dec
            t_cruise = (dist - d_dec) / v_min
            t_max = t_dec + t_cruise
    else:
        # Starting at/below v_min: accelerate up to v_min (if possible), then cruise at v_min.
        if a_max <= 0:
            t_max = dist / max(v0, _EPS)
        else:
            if v0 >= v_min - 1e-9:
                t_max = dist / v_min
            else:
                d_acc = (v_min * v_min - v0 * v0) / (2.0 * a_max)
                if dist <= d_acc + 1e-9:
                    t_max = _solve_time_for_distance(dist, v0, a_max)
                else:
                    t_acc = (v_min - v0) / a_max
                    t_cruise = (dist - d_acc) / v_min
                    t_max = t_acc + t_cruise

    t_max = max(float(t_max), float(t_min))
    return float(t_min), float(t_max)


def l1_predict(vehicle: VehicleState, ctx: L1Context) -> Reachability:
    """L1-Prediction: compute [t_min_abs,t_max_abs] reachability for a vehicle."""
    cfg = ctx.config
    travel_min, travel_max = reachable_time_bounds(
        dist=float(vehicle.dist_to_stopline),
        v0=float(vehicle.speed),
        v_min=float(cfg.v_min),
        v_max=float(cfg.v_max),
        a_min=float(cfg.a_min),
        a_max=float(cfg.a_max),
    )

    dwell_slack = 0.0
    if bool(vehicle.at_stop):
        dwell_slack = max(0.0, float(cfg.max_extra_dwell) - float(vehicle.dwell_elapsed))

    t_min_abs = float(ctx.t_now) + float(travel_min) + float(vehicle.pending_stop_duration)
    t_max_abs = float(ctx.t_now) + float(travel_max) + float(dwell_slack) + float(vehicle.pending_stop_duration)
    return Reachability(
        t_min_abs=t_min_abs,
        t_max_abs=t_max_abs,
        travel_time_min=float(travel_min),
        travel_time_max=float(travel_max),
        dwell_slack=float(dwell_slack),
    )


def _apply_action_to_green_window(base: TimeWindow, action: SignalActionType, delta_t: float) -> TimeWindow:
    """Apply action to a single-cycle green window.

    Definitions (aligned with run_algorithm_test.py setPhaseDuration semantics):
      - KEEP: unchanged
      - GREEN_EXTEND: if connection is currently green, extend the *current phase* duration by +delta_t,
        approximated as extending green end by +delta_t.
      - GREEN_CALLBACK: if connection is currently red, shorten the *current phase* duration by delta_t
        so the next switch happens earlier. Under the simplified window model, this advances the upcoming
        green window earlier by delta_t (both start and end shift earlier; green length unchanged).
    """
    dt = max(0.0, float(delta_t))
    if action == "KEEP":
        return base
    if action == "GREEN_EXTEND":
        return TimeWindow(start=base.start, end=base.end + dt)
    if action == "GREEN_CALLBACK":
        return TimeWindow(start=base.start - dt, end=base.end - dt)
    return base


def _delta_t_range_for_overlap(
    base: TimeWindow,
    reach: TimeWindow,
    action: SignalActionType,
    delta_t_max: float,
) -> Tuple[float, float] | None:
    """Return a feasible delta_t interval [lo,hi] within [0,delta_t_max] to create overlap.

    - For GREEN_EXTEND, the window expands (monotonic): dt in [need, delta_t_max].
    - For GREEN_CALLBACK, the window shifts earlier (non-monotonic in general): dt must satisfy both
      "not too small" (to advance green enough) and "not too large" (green doesn't move too early).
    """
    dt_max = max(0.0, float(delta_t_max))

    # KEEP: only dt=0 makes sense.
    if action == "KEEP":
        if max(base.start, reach.start) <= min(base.end, reach.end):
            return 0.0, 0.0
        return None

    if action == "GREEN_EXTEND":
        # Need end+dt >= max(reach.start, base.start), and also reach.end >= base.start (start is fixed).
        if reach.end < base.start - 1e-9:
            return None
        need = max(0.0, max(reach.start, base.start) - base.end)
        if need <= dt_max + 1e-9:
            return float(min(need, dt_max)), float(dt_max)
        return None

    if action == "GREEN_CALLBACK":
        # Shift window earlier by dt; compute feasible dt interval [lo,hi].
        lo = max(0.0, float(base.start) - float(reach.end))
        hi = min(float(dt_max), float(base.end) - float(reach.start))
        if lo <= hi + 1e-9:
            return float(min(lo, dt_max)), float(max(0.0, min(hi, dt_max)))
        return None

    return None


def l1_decide(vehicle: VehicleState, reach: Reachability, ctx: L1Context) -> VehicleCandidates:
    """L1-Decision: generate Top-M candidates per action for this vehicle."""
    cfg = ctx.config
    dist = float(vehicle.dist_to_stopline)
    t_now = float(ctx.t_now)

    reach_window = TimeWindow(start=float(reach.t_min_abs), end=float(reach.t_max_abs))

    by_action: Dict[SignalActionType, List[L1Candidate]] = {a: [] for a in ACTIONS}

    # Heuristic ideal arrival time based on current speed (for ranking only).
    v_ref = max(float(vehicle.speed), float(cfg.v_min), 0.1)
    ideal_toa = t_now + dist / v_ref

    for action in ctx.allowed_actions:
        candidates: List[L1Candidate] = []
        for k, base in enumerate(ctx.base_green_windows):
            dt_range = _delta_t_range_for_overlap(base, reach_window, action, float(cfg.delta_t_max))
            if dt_range is None:
                continue
            dt_lo, dt_hi = dt_range

            # Use the *minimum* required delta_t as the representative candidate. L2 will later
            # choose a single global delta_t and recompute feasible windows at that value.
            adjusted = _apply_action_to_green_window(base, action, dt_lo)
            if adjusted.end <= adjusted.start + 1e-9:
                continue

            w_start = max(adjusted.start, reach_window.start)
            w_end = min(adjusted.end, reach_window.end)
            # Allow a zero-width feasible window (single feasible ToA point).
            if w_end + 1e-9 < w_start:
                continue

            # Speed interval induced by v = dist / (toa - t_now) (monotonic in toa).
            denom_fast = max(w_start - t_now, _EPS)
            denom_slow = max(w_end - t_now, _EPS)
            v_high = dist / denom_fast
            v_low = dist / denom_slow

            # If vehicle is at stop, extra dwell can absorb lateness so we don't need v < v_min.
            if bool(vehicle.at_stop):
                v_low = max(v_low, float(cfg.v_min))

            v_low = max(float(cfg.v_min), min(float(cfg.v_max), float(v_low)))
            v_high = max(float(cfg.v_min), min(float(cfg.v_max), float(v_high)))
            if v_low > v_high + 1e-9:
                continue

            window = TimeWindow(start=float(w_start), end=float(w_end))
            speed_range = SpeedRange(v_low=float(v_low), v_high=float(v_high))
            cost = abs(float(dt_lo))
            candidates.append(
                L1Candidate(
                    action=action,
                    delta_t=float(dt_lo),
                    delta_t_hi=float(dt_hi),
                    cost=float(cost),
                    base_window=base,
                    window=window,
                    speed_range=speed_range,
                    tag=f"k={k}",
                )
            )

        # Rank: prioritize time coverage (chronological order) over cost.
        # This ensures L2 receives a diverse set of arrival times (cycles), 
        # rather than just the ones with minimal signal adjustment.
        candidates.sort(
            key=lambda c: (
                float(c.window.start),  # Chronological order (earliest first)
                float(c.cost),          # Secondary: min adjustment
                -float(c.window.width),
            )
        )
        by_action[action] = candidates

    return VehicleCandidates(
        veh_id=str(vehicle.veh_id),
        order_index=int(vehicle.order_index),
        reachable_min_abs=float(reach.t_min_abs),
        reachable_max_abs=float(reach.t_max_abs),
        dwell_slack=float(reach.dwell_slack),
        by_action=by_action,
    )


def build_candidates(snapshot: Snapshot) -> List[VehicleCandidates]:
    """Public entry: run L1 for all vehicles in the snapshot."""
    ctx = l1_perceive(snapshot)
    out: List[VehicleCandidates] = []
    for v in sorted(snapshot.vehicles, key=lambda x: int(x.order_index)):
        reach = l1_predict(v, ctx)
        out.append(l1_decide(v, reach, ctx))
    return out
