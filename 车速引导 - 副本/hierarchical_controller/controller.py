from __future__ import annotations

"""Top-level controller glue: L1 -> L2 -> L0.

Public API:
  controller = HierarchicalController()
  plan = controller.step_fleet(snapshot)
  plan = controller.step_joint(snapshot)
  plan = controller.step_doc(snapshot)
"""

from dataclasses import dataclass
from dataclasses import field
from typing import Dict, Optional, List, Tuple
from collections import defaultdict
import bisect

from .execution_level import apply_execution
from .link_level import build_candidates_joint
from .models import Plan, Snapshot
from .network_level import plan_fleet_global, plan_network_doc, plan_network_global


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

    def step_joint(self, snapshot: Snapshot, prev_plan: Optional[Plan] = None) -> Plan:
        """Run one ungrouped global joint optimization tick.

        This keeps all vehicles in one optimization and lets each vehicle use its own
        next-TLS signal model in L1.
        
        Note: Uses snapshot.global_spacetime_gaps for consistent headway computation
        across all control modes (fleet/joint/doc).
        """
        snapshot.validate()

        # L1: per-vehicle signal domains (no grouping by intersection).
        l1 = build_candidates_joint(snapshot)
        
        # Convert snapshot.global_spacetime_gaps (Dict[str, float]) to list format
        # expected by plan_network_global (List[Optional[float]]), ordered by vehicle index.
        spacetime_gaps: Optional[List[Optional[float]]] = None
        if snapshot.global_spacetime_gaps:
            vehicles = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
            spacetime_gaps = []
            for i in range(len(vehicles) - 1):
                rear_id = str(vehicles[i].veh_id)
                gap = snapshot.global_spacetime_gaps.get(rear_id)
                spacetime_gaps.append(gap if gap is not None else None)

        if prev_plan is None:
            prev_plan = self._state.prev_plan_by_intersection.get(str(snapshot.intersection_id))
        plan = plan_network_global(snapshot, l1, prev_plan=prev_plan, spacetime_gaps=spacetime_gaps)

        # L0: comfort/safety clamps.
        plan, accel_cmds = apply_execution(snapshot, plan, prev_accel_cmds=self._state.prev_accel_cmds)
        self._state.prev_accel_cmds = accel_cmds

        # Persist for stability.
        self._state.prev_plan_by_intersection[str(snapshot.intersection_id)] = plan
        return plan

    def step_doc(self, snapshot: Snapshot, prev_plan: Optional[Plan] = None) -> Plan:
        """Run one document-style global optimization tick.

        This mode automatically switches between:
          - speed-dominant adjacent-headway control when TLS windows are non-binding
          - signal-coupled global optimization when TLS windows are binding

        All vehicles stay in one global headway objective. Only the signal
        execution variables are conditionally activated by TLS binding.
        
        Note: Uses snapshot.global_spacetime_gaps for consistent headway computation
        across all control modes (fleet/joint/doc).
        """
        snapshot.validate()

        l1 = build_candidates_joint(snapshot)
        
        # Convert snapshot.global_spacetime_gaps (Dict[str, float]) to list format
        # expected by plan_network_doc (List[Optional[float]]), ordered by vehicle index.
        spacetime_gaps: Optional[List[Optional[float]]] = None
        if snapshot.global_spacetime_gaps:
            vehicles = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
            spacetime_gaps = []
            for i in range(len(vehicles) - 1):
                rear_id = str(vehicles[i].veh_id)
                gap = snapshot.global_spacetime_gaps.get(rear_id)
                spacetime_gaps.append(gap if gap is not None else None)

        if prev_plan is None:
            prev_plan = self._state.prev_plan_by_intersection.get(str(snapshot.intersection_id))
        plan = plan_network_doc(snapshot, l1, prev_plan=prev_plan, spacetime_gaps=spacetime_gaps)

        plan, accel_cmds = apply_execution(snapshot, plan, prev_accel_cmds=self._state.prev_accel_cmds)
        self._state.prev_accel_cmds = accel_cmds
        self._state.prev_plan_by_intersection[str(snapshot.intersection_id)] = plan
        return plan

    
    def _update_history_and_compute_gaps(self, snapshot: Snapshot) -> List[Optional[float]]:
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
        gaps: List[Optional[float]] = []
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
        # We explicitly omit the ring gap calculation for the non-closed-loop scenario.
        # This prevents the head bus from trying to maintain a headway relative to the tail bus.
        if n >= 2:
             gaps.append(None)

        return gaps

    def reset(self) -> None:
        """Reset internal memory (previous plan and jerk memory)."""
        self._state = _ControllerState()
