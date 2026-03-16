from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

# Supported actions: KEEP / GREEN_EXTEND / GREEN_CALLBACK (RED_* intentionally omitted).
SignalActionType = Literal["KEEP", "GREEN_EXTEND", "GREEN_CALLBACK"]

@dataclass
class DisturbanceEvent:
    """Represents a random disturbance event (e.g., congestion, roadworks, accidents)."""
    event_type: str  # e.g., "SPEED_LIMIT", "DELAY"
    location_start: float  # global distance start
    location_end: float    # global distance end
    severity: float        # e.g., max_speed in m/s for SPEED_LIMIT, or delay in seconds for DELAY
    active: bool = True
    # Optional metadata used by the coordination layer and deployment adapters.
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    intersection_id: Optional[str] = None
    confidence: float = 1.0

@dataclass
class VehicleState:
    """Vehicle snapshot at a single control tick.

    Units:
      - dist_to_stopline: meters (>=0), legacy planning distance used for backward compatibility.
      - speed: m/s (>=0)
      - accel: m/s^2 (optional)
      - dwell_elapsed: seconds (>=0)
      - front_gap: meters (optional, >=0), physical gap to the immediate leader.
      - front_rel_speed: m/s (optional), relative speed to leader (definition is scenario-dependent).
      - global_distance: meters (>=0), cumulative distance traveled from a global reference point.
    """

    veh_id: str
    order_index: int  # 0=尾车(最靠后), 1=中车, 2=首车(最靠前)
    dist_to_stopline: float
    speed: float
    accel: Optional[float]
    at_stop: bool
    dwell_elapsed: float
    front_gap: Optional[float]
    front_rel_speed: Optional[float]
    pending_stop_duration: float = 0.0
    global_distance: float = 0.0    # GPS coordinates for trajectory matching
    lat: Optional[float] = None
    lon: Optional[float] = None    # Optional: upcoming traffic light (TLS) information for green-window-aware planning.
    # These fields are primarily used by the fleet-global (plan_fleet_global) heuristic.
    next_tl_id: Optional[str] = None
    next_tl_index: Optional[int] = None
    next_tl_dist: Optional[float] = None  # meters to next stopline
    next_tl_conn_state: Optional[str] = None  # one char from SUMO state string, e.g. 'r','g','G'
    next_tl_remaining: Optional[float] = None  # seconds to next switch from now
    next_tl_green_segments_abs: Optional[List[Tuple[float, float]]] = None  # absolute-time green segments
    # Optional: multiple upcoming TLS entries (ordered by distance). Each entry is a dict with keys:
    # tl_id, tl_index, tl_dist, conn_state, remaining, green_segments_abs.
    upcoming_tls: Optional[List[Dict[str, object]]] = None
    # Optional: reference distance for speed/ToA control.
    control_ref_dist: Optional[float] = None
    # Optional: reference distance for signal-window reachability.
    signal_ref_dist: Optional[float] = None
    # When True, the vehicle still participates in global ToA/headway optimization,
    # but its signal action is locked to KEEP (no TLS actuation this tick).
    signal_locked_keep: bool = False

    def control_distance(self) -> float:
        raw = self.control_ref_dist
        if raw is None:
            raw = self.dist_to_stopline
        return max(0.0, float(raw))

    def signal_distance(self) -> float:
        raw = self.signal_ref_dist
        if raw is None:
            raw = self.next_tl_dist if self.next_tl_dist is not None else self.dist_to_stopline
        return max(0.0, float(raw))


@dataclass
class SignalState:
    """Signal state expressed in absolute time.

    The controller core ONLY accepts absolute-time green windows.
    """

    cycle: float  # seconds
    green_start_abs: float  # absolute time seconds
    green_end_abs: float  # absolute time seconds
    # Optional: multiple green segments for the same connection within one cycle (absolute time).
    # When provided, L1 will use these segments instead of the single [green_start_abs, green_end_abs) window.
    green_segments_abs: Optional[List[Tuple[float, float]]] = None
    phase_note: Optional[str] = None
    confidence: float = 1.0  # 1.0=reliable, 0.0=fallback


    def validate(self, t_now: float) -> None:
        if self.cycle <= 0:
            raise ValueError("signal.cycle must be > 0")
        if self.green_segments_abs:
            segs = [(float(a), float(b)) for a, b in self.green_segments_abs]
            for a, b in segs:
                if b <= a:
                    raise ValueError("signal.green_segments_abs must have end>start for every segment")
                if (b - a) > self.cycle + 1e-6:
                    raise ValueError("each green segment length cannot exceed cycle length")

            # Staleness check: at least one segment should be within the last cycle.
            latest_end = max(b for _a, b in segs)
            if latest_end < t_now - self.cycle:
                raise ValueError("signal green segments are stale relative to t_now")
            return

        # Single-window mode (backward compatible).
        if self.green_end_abs <= self.green_start_abs:
            raise ValueError("signal.green_end_abs must be > signal.green_start_abs")
        if (self.green_end_abs - self.green_start_abs) > self.cycle + 1e-6:
            raise ValueError("green window length cannot exceed cycle length")
        if self.green_end_abs < t_now - self.cycle:
            raise ValueError("signal green window is stale relative to t_now")


@dataclass
class ControllerConfig:
    """Controller configuration.

    All constraints are hard limits at L0 (execution level) unless explicitly noted as 'soft' in L2.
    """

    v_min: float
    v_max: float
    a_min: float
    a_max: float
    jerk_max: float
    H_target: float  # target headway (s)
    h_min: float  # minimum safe headway (s)
    delta_t_max: float  # max signal micro-adjust (s)
    horizon_cycles: int  # number of future cycles to enumerate
    top_m: int  # candidates per action (per vehicle)
    time_step: float  # controller tick (s)
    sample_per_window: int  # number of samples inside each feasible window
    switch_penalty: float  # weight for plan switching (relative to previous plan)
    max_extra_dwell: float  # max additional dwell allowed (s)
    safety_gap_min: float  # minimum physical gap (m) for following safety clamp
    route_length: float = 3000.0  # Total loop length for ring headway calculation
    # Desired cruising speed (m/s). Used by fleet-global controller as a speed anchor.
    # Default: 15 km/h.
    v_cruise: float = 15.0 / 3.6


@dataclass
class Snapshot:
    """One control-cycle snapshot (all fields must be synchronized to t_now)."""

    t_now: float
    intersection_id: str
    vehicles: List[VehicleState]  # indexed tail->head (order_index 0..N-1)
    signal: SignalState
    config: ControllerConfig
    global_spacetime_gaps: Optional[Dict[str, float]] = None  # {veh_id: gap_to_front_s}
    events: List[DisturbanceEvent] = field(default_factory=list)  # Random disturbance events

    def validate(self) -> None:
        if self.t_now < 0:
            raise ValueError("t_now must be >= 0")
        if len(self.vehicles) < 1:
            raise ValueError("vehicles must be non-empty")
        if len(self.vehicles) > 10:
            raise ValueError("vehicles too many for this controller (max=10)")
        expected = list(range(len(self.vehicles)))
        if sorted(int(v.order_index) for v in self.vehicles) != expected:
            raise ValueError(f"vehicles.order_index must be exactly {expected}")

        for v in self.vehicles:
            if v.dist_to_stopline < 0:
                raise ValueError(f"{v.veh_id}: dist_to_stopline must be >= 0")
            if v.speed < 0:
                raise ValueError(f"{v.veh_id}: speed must be >= 0")
            if v.dwell_elapsed < 0:
                raise ValueError(f"{v.veh_id}: dwell_elapsed must be >= 0")
            if v.front_gap is not None and v.front_gap < 0:
                raise ValueError(f"{v.veh_id}: front_gap must be >= 0")

        self.signal.validate(self.t_now)

        cfg = self.config
        if not (0 < cfg.v_min <= cfg.v_max):
            raise ValueError("config.v_min/v_max invalid")
        if not (cfg.a_min < 0 < cfg.a_max):
            raise ValueError("config.a_min/a_max invalid; require a_min<0<a_max")
        if cfg.jerk_max <= 0:
            raise ValueError("config.jerk_max must be > 0")
        if cfg.H_target <= 0:
            raise ValueError("config.H_target must be > 0")
        if cfg.h_min <= 0 or cfg.h_min > cfg.H_target * 2:
            raise ValueError("config.h_min must be >0 and not unreasonably large")
        if cfg.delta_t_max < 0:
            raise ValueError("config.delta_t_max must be >= 0")
        if cfg.horizon_cycles <= 0:
            raise ValueError("config.horizon_cycles must be >= 1")
        if cfg.top_m <= 0:
            raise ValueError("config.top_m must be >= 1")
        if cfg.time_step <= 0:
            raise ValueError("config.time_step must be > 0")
        if cfg.sample_per_window <= 0:
            raise ValueError("config.sample_per_window must be >= 1")
        if cfg.max_extra_dwell < 0:
            raise ValueError("config.max_extra_dwell must be >= 0")
        if cfg.safety_gap_min < 0:
            raise ValueError("config.safety_gap_min must be >= 0")


@dataclass
class SignalAction:
    """Global signal micro-adjustment for one intersection in this planning step."""

    action: SignalActionType
    delta_t: float  # seconds, 0<=delta_t<=delta_t_max enforced by controller
    cost: float = 0.0

    def __post_init__(self) -> None:
        if self.delta_t < 0:
            raise ValueError("SignalAction.delta_t must be >= 0")
        if self.cost == 0.0:
            self.cost = abs(float(self.delta_t))


@dataclass
class VehiclePlan:
    """Per-vehicle plan output (aligned with Snapshot.vehicles)."""

    veh_id: str
    target_toa: float  # absolute seconds
    target_speed: float  # m/s (reference)
    target_accel: float  # m/s^2 (reference)
    extra_dwell_cmd: float  # seconds, only effective if at_stop
    exec_speed_cmd: float  # m/s, after safety/comfort clamps
    exec_mode: str  # NORMAL / SAFETY_CLAMP / INFEASIBLE_FALLBACK / ACCEL_CLAMP / JERK_CLAMP
    accumulated_error: float = 0.0  # Integral error state for PID control


@dataclass
class Plan:
    """Global plan for a single control tick."""

    t_now: float
    intersection_id: str
    signal_action: SignalAction
    per_vehicle: List[VehiclePlan]
    predicted_headways: List[float]  # [h0, h1] (seconds)
    objective_breakdown: Dict[str, float]
    infeasible_flag: bool
    notes: List[str] = field(default_factory=list)
    # Optional debug payload (must be JSON-serializable if you plan to dump it).
    debug: Optional[Dict[str, object]] = None


# ---------- L1 output models (internal to the controller, but kept here for typing) ----------


@dataclass(frozen=True)
class TimeWindow:
    """Absolute-time window [start,end] in seconds."""

    start: float
    end: float

    @property
    def width(self) -> float:
        return max(0.0, float(self.end) - float(self.start))

    @property
    def mid(self) -> float:
        return (float(self.start) + float(self.end)) / 2.0


@dataclass(frozen=True)
class SpeedRange:
    """Speed range [v_low, v_high] in m/s."""

    v_low: float
    v_high: float


@dataclass(frozen=True)
class L1Candidate:
    """One feasible domain candidate for a vehicle under one global signal action."""

    action: SignalActionType
    delta_t: float  # seconds (minimum required under this action)
    # For non-monotonic actions (e.g. callback shifting the green earlier), feasibility may only hold
    # within a bounded delta_t interval. delta_t_hi captures the maximum allowed delta_t.
    delta_t_hi: float
    cost: float  # default abs(delta_t)
    # Base green window (absolute time) before applying action.
    base_window: TimeWindow
    window: TimeWindow  # feasible arrival time window at stopline (abs seconds)
    speed_range: SpeedRange  # feasible speed range for reaching within this window (m/s)
    tag: str  # debugging tag, e.g. "k=0"


@dataclass
class VehicleCandidates:
    """L1 result for a single vehicle: candidates grouped by action."""

    veh_id: str
    order_index: int
    reachable_min_abs: float
    reachable_max_abs: float
    dwell_slack: float
    by_action: Dict[SignalActionType, List[L1Candidate]]
