from __future__ import annotations

"""Top-level controller glue: L1 -> L2 -> L0.

Public API:
  controller = HierarchicalController()
  plan = controller.step(snapshot)
"""

from dataclasses import dataclass
from dataclasses import field
from typing import Dict, Optional, List, Tuple
from collections import defaultdict
import bisect

from .execution_level import apply_execution
from .link_level import ACTIONS, build_candidates, l1_perceive
from .models import L1Candidate, Plan, Snapshot, VehicleCandidates
from .network_level import plan_fleet_global, plan_network


@dataclass
class _ControllerState:
    prev_plan_by_intersection: Dict[str, Plan] = field(default_factory=dict)
    prev_accel_cmds: Dict[str, float] = field(default_factory=dict)
    trajectory_history: Dict[str, List[Tuple[float, float]]] = field(default_factory=lambda: defaultdict(list))


class HierarchicalController:
    """Three-layer (L1/L2/L0) hierarchical controller.

    Notes on ordering:
      - Snapshot.vehicles is indexed tail->head (order_index 0..N-1).
      - For headway to be positive, the passing order at stopline is head -> mid -> tail.
        This is enforced in L2 by the ordering constraint: T[i] >= T[i+1].
    """

    def __init__(self) -> None:
        self._state = _ControllerState()

    def step(self, snapshot: Snapshot) -> Plan:
        """Run one control tick.

        Raises:
            ValueError: if the snapshot fails consistency checks.
        """
        snapshot.validate()

        # L1: generate feasible domains Fi for each vehicle.
        l1 = build_candidates(snapshot)
        # Update history and compute space-time headways (global coordination)
        spacetime_gaps = self._update_history_and_compute_gaps(snapshot)

        # L2: choose one global signal action + per-vehicle target_toa/dwell.
        prev_plan = self._state.prev_plan_by_intersection.get(str(snapshot.intersection_id))
        plan = plan_network(snapshot, l1, prev_plan=prev_plan, spacetime_gaps=spacetime_gaps)


        # Enforce signal bounds at the final boundary (defensive).
        if plan.signal_action.delta_t > snapshot.config.delta_t_max + 1e-9:
            plan.signal_action.delta_t = float(snapshot.config.delta_t_max)
            plan.signal_action.cost = abs(float(plan.signal_action.delta_t))
            plan.notes.append("signal_action.delta_t clamped to delta_t_max (defensive).")

        # L0: compute executable speed commands (with comfort/safety clamps) + feedback.
        plan, accel_cmds = apply_execution(snapshot, plan, prev_accel_cmds=self._state.prev_accel_cmds)
        self._state.prev_accel_cmds = accel_cmds

        # Attach lightweight debug info (JSON-serializable) for observability.
        try:
            ctx_l1 = l1_perceive(snapshot)

            def _cand_to_dict(c: L1Candidate) -> Dict[str, object]:
                return {
                    "action": str(c.action),
                    "delta_t_min": float(c.delta_t),
                    "delta_t_hi": float(c.delta_t_hi),
                    "cost": float(c.cost),
                    "base_window": {"start": float(c.base_window.start), "end": float(c.base_window.end)},
                    "window": {"start": float(c.window.start), "end": float(c.window.end)},
                    "speed_range": {"v_low": float(c.speed_range.v_low), "v_high": float(c.speed_range.v_high)},
                    "tag": str(c.tag),
                }

            per_vehicle: Dict[str, object] = {}
            for vc in l1:
                counts = {str(a): int(len(cands)) for a, cands in vc.by_action.items()}
                tops: List[Dict[str, object]] = []
                for cands in vc.by_action.values():
                    for c in cands[:3]:
                        tops.append(_cand_to_dict(c))
                per_vehicle[str(vc.veh_id)] = {
                    "order_index": int(vc.order_index),
                    "reachable_min_abs": float(vc.reachable_min_abs),
                    "reachable_max_abs": float(vc.reachable_max_abs),
                    "dwell_slack": float(vc.dwell_slack),
                    "candidate_counts": counts,
                    "top_candidates": tops,
                }

            plan.debug = {
                "l1": {
                    "allowed_actions": [str(a) for a in ctx_l1.allowed_actions],
                    "base_window_count": int(len(ctx_l1.base_green_windows)),
                    "base_windows": [
                        {"start": float(w.start), "end": float(w.end)} for w in ctx_l1.base_green_windows[:10]
                    ],
                },
                "per_vehicle": per_vehicle,
            }
            if spacetime_gaps:
                plan.debug["spacetime_gaps"] = [float(g) for g in spacetime_gaps]
        except Exception:
            # Debug info must never break control.
            plan.debug = None

        # Persist for switching penalty.
        self._state.prev_plan_by_intersection[str(snapshot.intersection_id)] = plan
        return plan

    def step_fleet(self, snapshot: Snapshot, prev_plan: Optional[Plan] = None) -> Plan:
        """Run one global (fleet-level) control tick.

        This consumes a Snapshot whose vehicles cover the whole fleet (tail->head on the ring).
        It does not perform signal micro-adjustment; it outputs only per-vehicle speed guidance
        (plus optional extra dwell for vehicles currently at stops).
        """
        snapshot.validate()

        # Fleet-level planning: global headway equalization on the ring.
        if prev_plan is None:
            prev_plan = self._state.prev_plan_by_intersection.get(str(snapshot.intersection_id))
        plan = plan_fleet_global(snapshot, prev_plan=prev_plan)

        # L0: comfort/safety clamps.
        plan, accel_cmds = apply_execution(snapshot, plan, prev_accel_cmds=self._state.prev_accel_cmds)
        self._state.prev_accel_cmds = accel_cmds

        # Persist for stability (optional use by future extensions).
        self._state.prev_plan_by_intersection[str(snapshot.intersection_id)] = plan
        return plan

    
    def _update_history_and_compute_gaps(self, snapshot: Snapshot) -> List[float]:
        """Update global trajectory history and compute space-time headways."""
        t_now = float(snapshot.t_now)
        # 1. Update History
        for v in snapshot.vehicles:
            hist = self._state.trajectory_history[str(v.veh_id)]
            g_dist = float(getattr(v, "global_distance", 0.0))
            if g_dist < 1e-3 and not hist:
                hist.append((g_dist, t_now))
            elif g_dist > 1e-3:
                # Append if moved > 0.5m
                if not hist or g_dist > hist[-1][0] + 0.5:
                    hist.append((g_dist, t_now))
                # Cleanup (keep last 10km to handle loops properly)
                if len(hist) > 1 and hist[-1][0] - hist[0][0] > 10000:
                    hist.pop(0)

        # 2. Compute Gaps (tail->head)
        # Vehicles[0] is tail, Vehicles[-1] is head.
        gaps: List[float] = []
        n = len(snapshot.vehicles)
        if n < 2:
            return []

        for i in range(n - 1):
            rear_v = snapshot.vehicles[i]
            front_v = snapshot.vehicles[i+1]
            rear_dist = float(getattr(rear_v, "global_distance", 0.0))
            front_id = str(front_v.veh_id)

            hist = self._state.trajectory_history.get(front_id)
            if not hist:
                gaps.append(None)
                continue

            # Find when front bus passed rear_dist
            keys = [p[0] for p in hist]
            idx = bisect.bisect_left(keys, rear_dist)

            t_pass = -1.0
            # Try interpolation
            p2_idx = min(idx, len(hist)-1)
            p1_idx = max(0, p2_idx - 1)
            
            d1, t1 = hist[p1_idx]
            d2, t2 = hist[p2_idx]
            
            # Check if rear_dist is within valid interpolation range
            if d1 <= rear_dist <= d2 + 10.0 and d2 > d1:
                 ratio = (rear_dist - d1) / (d2 - d1)
                 t_pass = t1 + ratio * (t2 - t1)
            elif abs(d2 - rear_dist) < 10.0:
                 t_pass = t2
            
            if t_pass > 0:
                 h = max(0.0, t_now - t_pass)
                 # Sanity check: if excessive (e.g. > 1200s), might be loop wrap issue or first lap
                 if h > 3000: 
                     h = float(snapshot.config.H_target)
                 gaps.append(h)
            else:
                 # fallback
                 gaps.append(None)


        # Ring Gap (Head -> Virtual Tail)
        # Head is vehicles[-1], Tail is vehicles[0]
        # We calculate the time elapsed since Tail (previous lap) passed (Head_Pos - Loop_Len).
        if n >= 2:
            head_v = snapshot.vehicles[-1]
            tail_id = str(snapshot.vehicles[0].veh_id)
            head_dist = float(getattr(head_v, "global_distance", 0.0))

            loop_len = float(snapshot.config.route_length)
            target_dist = head_dist - loop_len

            hist = self._state.trajectory_history.get(tail_id)
            if hist and loop_len > 1.0 and target_dist >= 0.0:
                keys = [p[0] for p in hist]
                if keys and keys[0] <= target_dist <= keys[-1] + 10.0:
                    idx = bisect.bisect_left(keys, target_dist)
                    t_pass = -1.0
                    p2_idx = min(idx, len(hist) - 1)
                    p1_idx = max(0, p2_idx - 1)
                    d1, t1 = hist[p1_idx]
                    d2, t2 = hist[p2_idx]

                    if d1 <= target_dist <= d2 + 10.0 and d2 > d1:
                        ratio = (target_dist - d1) / (d2 - d1)
                        t_pass = t1 + ratio * (t2 - t1)
                    elif abs(d2 - target_dist) < 10.0:
                        t_pass = t2

                    if t_pass > 0:
                        h = max(0.0, t_now - t_pass)
                        gaps.append(h)
                    else:
                        gaps.append(None)
                else:
                    gaps.append(None)
            else:
                gaps.append(None)

        return gaps

    def reset(self) -> None:
        """Reset internal memory (previous plan and jerk memory)."""
        self._state = _ControllerState()
