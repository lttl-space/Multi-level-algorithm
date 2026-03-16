from __future__ import annotations

import os
import sys
import math
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Mapping

# Ensure sumolib is available (Optional)
try:
    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        if tools not in sys.path:
            sys.path.append(tools)
    import sumolib
    SUMO_AVAILABLE = True
except ImportError:
    # print("[Info] SUMO_HOME not set or sumolib not found. Running in GPS-only mode.")
    SUMO_AVAILABLE = False

from .models import ControllerConfig, SignalState, Snapshot, VehicleState, SignalActionType, Plan

# Mapping from external phaseID to (Action, InternalPhaseIndex) logic
# This is a placeholder; real deployment requires exact signal config mapping.
@dataclass(frozen=True)
class KafkaAdapterConfig:
    net_file: str
    junction_map: Dict[str, str]  # flattened external-id -> internal-junction lookup
    route_length: float = 0.0
    use_negative_dist_as_global: bool = True
    origin_edge_id: Optional[str] = None
    origin_junction_id: Optional[str] = None
    max_speed_mps: Optional[float] = None
    max_jump_factor: float = 2.0
    jitter_threshold_m: float = 2.0
    station_gps: Optional[Dict[str, Dict[str, float]]] = None # {id: {lat: x, lon: y, radius: r}}
    # Helper to map external signal ID to the SUMO junction ID
    fixed_vehicle_order: Optional[List[str]] = None # List of IDs [Tail, ..., Head]
    order_by_id: bool = False
    reference_trajectory: Optional[List[Dict[str, Any]]] = None  # For inferring vehicle order from GPS
    # Data freshness validation
    max_data_age_seconds: float = 30.0  # Maximum age of input data before considered stale
    enable_timeout_check: bool = True   # Enable/disable timeout validation
    
class KafkaStateAdapter:
    """Adapts Kafka JSON messages to internal Snapshot."""

    def __init__(self, config: ControllerConfig, adapter_config: KafkaAdapterConfig):
        self.cfg = config
        self.adapter_cfg = adapter_config
        self.net = None
        
        if adapter_config.net_file and os.path.exists(adapter_config.net_file):
            try:
                self.net = sumolib.net.readNet(adapter_config.net_file)
            except Exception as e:
                print(f"[Warning] Failed to load SUMO net file: {e}. Map matching will be disabled.")
                self.net = None
        
        self.radius = 20.0  # Search radius for map matching (meters)
        self._tracks: Dict[str, VehicleTrack] = {}
        self._origin_edge = None
        
        if self.net:
            if adapter_config.origin_edge_id:
                try:
                    self._origin_edge = self.net.getEdge(str(adapter_config.origin_edge_id))
                except Exception:
                    self._origin_edge = None
            if self._origin_edge is None and adapter_config.origin_junction_id:
                try:
                    node = self.net.getNode(str(adapter_config.origin_junction_id))
                    incoming = list(node.getIncoming())
                    if incoming:
                        self._origin_edge = incoming[0]
                except Exception:
                    self._origin_edge = None

    def parse_messages(self, participants_data: Dict[str, Any], signal_data: Dict[str, Any]) -> Snapshot:
        """
        Combine participants data and signal data into a single Snapshot.
        
        Args:
            participants_data: JSON dict from 'gq_participants_data' topic.
            signal_data: JSON dict from 'gq_signal_realtime_status' topic.
        """
        # 1. Parse Timestamp
        # Prefer message timestamps (ms or s), fallback to system time.
        t_now = self._extract_timestamp(participants_data, signal_data)
        
        # 2. Data Timeout Check (P1 improvement)
        if self.adapter_cfg.enable_timeout_check:
            current_time = time.time()
            data_age = current_time - t_now
            
            if data_age > self.adapter_cfg.max_data_age_seconds:
                print(f"[WARNING] 数据超时：当前时间={current_time:.1f}, 数据时间={t_now:.1f}, 超时={data_age:.1f}s (阈值：{self.adapter_cfg.max_data_age_seconds:.1f}s)")
                # Continue processing but log warning. In production, could raise exception or return None.
        
        # 3. Parse Signal
        # We need the intersection ID to filter relevant signal info
        # output signal state
        if signal_data and "intersections" in signal_data:
            signal = self._parse_spat(signal_data, t_now)
            intersection_id = str(self.adapter_cfg.junction_map.get("target_intersection_id", "13")) # Default or config
            # Use intersectionID found in SPAT if it matches
            found_id = signal_data.get("intersections", [{}])[0].get("intersectionId", {}).get("id")
            if found_id:
                mapped = self.adapter_cfg.junction_map.get(str(found_id))
                intersection_id = str(mapped if mapped is not None else found_id)
        else:
            signal = self._parse_signal(signal_data, t_now)
            raw_signal_id = signal_data.get("trafficSignalId", "UNKNOWN")
            mapped = self.adapter_cfg.junction_map.get(str(raw_signal_id))
            intersection_id = str(mapped if mapped is not None else raw_signal_id)
        
        # 3. Parse Vehicles
        target_junction_id = self.adapter_cfg.junction_map.get(str(intersection_id))
        if target_junction_id is None and str(intersection_id) in set(self.adapter_cfg.junction_map.values()):
            target_junction_id = str(intersection_id)
        vehicles = self._parse_vehicles(participants_data, t_now, target_junction_id)

        return Snapshot(
            t_now=float(t_now),
            intersection_id=intersection_id,
            vehicles=vehicles,
            signal=signal,
            config=self.cfg
        )

    def _parse_signal(self, data: Dict[str, Any], t_now: float) -> SignalState:
        # Default / Fallback
        cycle = 63.0
        green_remain = 0
        phase_id = 0
        
        if data:
            green_remain = float(data.get("greenRemainTime", 0))
            phase_id = int(data.get("phasePosition", 0))
            # Note: Protocol says "timestamp: control machine time". 
            # We might need to sync this. For now, assume t_now is close.

        # Construct a simple Green Window based on remaining time
        # This is a simplification. Ideally we know the full stage sequence.
        # If green_remain > 0, we are in green.
        # Window = [t_now, t_now + green_remain]
        
        green_start = t_now
        green_end = t_now + green_remain
        
        # Validation checks
        if cycle <= 0: cycle = 63.0
        
        return SignalState(
            cycle=cycle,
            green_start_abs=float(green_start),
            green_end_abs=float(green_end),
            green_segments_abs=[(float(green_start), float(green_end))],
            phase_note=f"Phase={phase_id}",
            confidence=1.0
        )

    def _parse_spat(self, data: Dict[str, Any], t_now: float) -> SignalState:
        """
        Parse V2X SPAT format (GB/T 31024.3 style).
        Data structure example:
        {
            "intersections": [
                {
                    "intersectionId": {"id": 13},
                    "phases": [
                        {
                            "id": 2,
                            "phaseStates": [
                                {"light": 5, "timing": {"counting": {"startTime": 0, "likelyEndTime": 60}}},
                                ...
                            ]
                        }
                    ]
                }
            ]
        }
        """
        # Default fallback
        cycle = 63.0
        green_start = t_now
        green_end = t_now + 1.0 # Minimal window
        segments: List[Tuple[float, float]] = []
        phase_note = "SPAT_Unknown"
        if not data:
             return SignalState(cycle, float(green_start), float(green_end), segments, phase_note)

        try:
            intersections = data.get("intersections", [])
            if not intersections:
                return SignalState(cycle, float(green_start), float(green_end), segments, "NoIntersections")

            # Target filtering: For now, we take the first intersection or match by ID if config implies one.
            # Assuming single intersection control for now.
            target = intersections[0]
            
            phases = target.get("phases", [])
            if phases:
                spat_green_segments = []

                # Use light==5 (permissive-green) as bus-lane green.
                for p in phases:
                    phase_states = p.get("phaseStates", [])
                    for state in phase_states:
                        light = state.get("light")
                        if light != 5:
                            continue
                        timing = state.get("timing", {}).get("counting", {})
                        start_offset = timing.get("startTime", 0)
                        end_offset = timing.get("likelyEndTime", 0)

                        # Convert to seconds (0.1s units)
                        start_s = float(start_offset) * 0.1
                        end_s = float(end_offset) * 0.1
                        if end_s <= start_s:
                            continue
                        abs_start = t_now + start_s
                        abs_end = t_now + end_s
                        spat_green_segments.append((abs_start, abs_end))

                if spat_green_segments:
                    spat_green_segments.sort(key=lambda x: x[0])
                    segments = spat_green_segments
                    first_valid = None
                    for s, e in segments:
                        if e > t_now:
                            first_valid = (s, e)
                            break
                    if first_valid:
                        green_start, green_end = first_valid
                    else:
                        green_start, green_end = segments[0]
                    phase_note = "SPAT_bus_green(light=5)"
        except Exception as e:
            print(f"[Warning] SPAT Parse Error: {e}")

        return SignalState(
            cycle=float(cycle),
            green_start_abs=float(green_start),
            green_end_abs=float(green_end),
            green_segments_abs=segments,
            phase_note=phase_note,
        )
        
    def _extract_timestamp(self, participants_data: Dict[str, Any], signal_data: Dict[str, Any]) -> float:
        def _pick_ts(obj: Dict[str, Any]) -> Optional[float]:
            if not isinstance(obj, dict):
                return None
            # common keys
            for key in ("timestamp", "ts", "time"):
                if key in obj:
                    try:
                        return float(obj.get(key))
                    except Exception:
                        pass
            header = obj.get("header")
            if isinstance(header, dict) and "timestamp" in header:
                try:
                    return float(header.get("timestamp"))
                except Exception:
                    pass
            trajectories = obj.get("participantTrajectories")
            if isinstance(trajectories, list):
                group_candidates: List[float] = []
                vehicle_candidates: List[float] = []
                for group in trajectories:
                    if not isinstance(group, dict):
                        continue
                    try:
                        group_ts = float(group.get("timestamp"))
                    except Exception:
                        group_ts = None
                    if group_ts is not None:
                        group_candidates.append(float(group_ts))
                    values = group.get("value", [])
                    if not isinstance(values, list):
                        continue
                    for vehicle in values:
                        if not isinstance(vehicle, dict):
                            continue
                        for key in ("timestamp", "globalTimeStamp", "ts", "time"):
                            try:
                                vehicle_ts = float(vehicle.get(key))
                            except Exception:
                                vehicle_ts = None
                            if vehicle_ts is not None:
                                vehicle_candidates.append(float(vehicle_ts))
                                break
                if group_candidates:
                    return float(max(group_candidates))
                if vehicle_candidates:
                    return float(max(vehicle_candidates))
            return None

        ts = _pick_ts(participants_data) or _pick_ts(signal_data)
        if ts is None or ts <= 0:
            return float(time.time())
        # If timestamp looks like ms (>= 1e12), convert to seconds.
        if ts >= 1e12:
            ts = ts / 1000.0
        return float(ts)

    def _parse_vehicles(self, data: Dict[str, Any], t_now: float, target_junction_id: Optional[str]) -> List[VehicleState]:
        vehicles: List[VehicleState] = []
        
        trajectories = data.get("participantTrajectories", [])
        if not isinstance(trajectories, list):
            return vehicles

        for role_group in trajectories:
            if not isinstance(role_group, dict): 
                continue
            
            # We strictly iterate the 'value' list which contains vehicle states
            vehicle_list = role_group.get("value", [])
            if not isinstance(vehicle_list, list): 
                continue
            
            for v_data in vehicle_list:
                try:
                    v_id = str(v_data.get("id"))
                    speed_kmh = float(v_data.get("speed", 0))
                    speed_mps = speed_kmh / 3.6
                    lon = float(v_data.get("longitude"))
                    lat = float(v_data.get("latitude"))
                    
                    # Map match
                    if SUMO_AVAILABLE and self.net:
                        (
                            dist_to_stopline,
                            edge_id,
                            pos_along,
                            proj_x,
                            proj_y,
                        ) = self._map_match(lon, lat, target_junction_id)
                        global_dist = self._estimate_global_distance(
                            veh_id=str(v_id),
                            edge_id=str(edge_id),
                            pos_along=float(pos_along),
                            dist_to_junction=float(dist_to_stopline),
                            x=float(proj_x),
                            y=float(proj_y),
                            speed_mps=float(speed_mps),
                            t_now=float(t_now),
                        )
                    else:
                        # No SUMO net: defaults (will be overridden by GPS)
                        dist_to_stopline = 0.0
                        edge_id = ""
                        pos_along = 0.0
                        proj_x = 0.0
                        proj_y = 0.0
                        global_dist = 0.0
                    
                    
                    
                    # Dwell / Stop Detection (Station Aware)
                    at_stop = False
                    dwell = 0.0
                    pending_stop_remaining = 0.0
                    track = self._tracks.get(str(v_id))
                    
                    if track:
                        # Criteria: Speed < 0.2 AND Location near Station
                        # If station_gps is not configured, fallback to just speed? 
                        # User wants explicit station awareness. 
                        # If stations are configured, we strictly enforce "Near Station".
                        is_near_station = self._is_at_station(lat, lon)
                        
                        # Speed threshold for "stopped"
                        if speed_mps < 0.2 and is_near_station:
                            if track.stop_start_time is None:
                                track.stop_start_time = float(t_now)
                            dwell = max(0.0, float(t_now) - float(track.stop_start_time))
                            at_stop = True
                            
                            # Calculate pending_stop_remaining_s
                            # Use configured average dwell time per station, or default
                            station_id = self._get_current_station_id(lat, lon)
                            avg_dwell = self._get_station_avg_dwell(station_id)
                            pending_stop_remaining = max(0.0, avg_dwell - dwell)
                        else:
                            # Reset if moving OR left station area
                            track.stop_start_time = None
                    
                    # Initialize or update vehicle track for acceleration calculation
                    if v_id not in self._tracks:
                        self._tracks[v_id] = VehicleTrack()
                    
                    track = self._tracks[v_id]
                    
                    # Add current point to trajectory history
                    track.add_point(float(t_now), speed_mps, global_dist)
                    
                    # Compute acceleration from trajectory if not available from sensor
                    lon_acc = v_data.get("lonAcc", None)
                    try:
                        accel_mps2 = float(lon_acc) if lon_acc is not None else None
                    except Exception:
                        accel_mps2 = None
                    
                    # Use trajectory-based acceleration if sensor data unavailable
                    if accel_mps2 is None:
                        accel_mps2 = track.compute_acceleration(float(t_now), speed_mps)

                    vehicles.append(VehicleState(
                        veh_id=v_id,
                        order_index=0, # Placeholder, will sort
                        dist_to_stopline=dist_to_stopline,
                        speed=speed_mps,
                        accel=accel_mps2, # Use lonAcc if available
                        at_stop=at_stop, 
                        dwell_elapsed=dwell,
                        front_gap=None,
                        front_rel_speed=None,
                        pending_stop_duration=pending_stop_remaining,
                        global_distance=global_dist,
                        lat=lat,
                        lon=lon
                    ))
                except Exception as e:
                    # Skip malformed vehicle
                    continue
        
        # Sort vehicles
        # Priority: 1) Reference trajectory matching, 2) Fixed order, 3) Order by ID, 4) Default distance sort
        
        # Get fixed_vehicle_order from config
        fixed_order = self.adapter_cfg.fixed_vehicle_order
        
        # Try reference trajectory matching first
        if self.adapter_cfg.reference_trajectory and len(self.adapter_cfg.reference_trajectory) > 0:
            vehicles = self._infer_order_from_reference_trajectory(vehicles, t_now)
        elif fixed_order:
            # Fixed Order Sort: Tail (index 0) -> Head (index N)
            # The list provided in config is [Tail, ..., Head].
            # We filter out vehicles not in the list (or append them at end? User said fixed order is known)
            # Let's keep only those in fixed_order if provided? Or just prioritize them?
            # User intent: "Vehicle 1 is first..."
            
            # Map ID -> Fixed Index
            order_map = {vid: idx for idx, vid in enumerate(fixed_order)}
            
            # Filter and Sort
            # Note: Vehicles not in fixed_order will rely on default sort or be appended?
            # For strictness, let's partition.
            in_list = []
            others = []
            for v in vehicles:
                if v.veh_id in order_map:
                    in_list.append(v)
                else:
                    others.append(v)
            
            in_list.sort(key=lambda v: order_map[v.veh_id])
            # order_index 0 is TAIL. fixed_order[0] is TAIL.
            vehicles = in_list + others
        elif bool(self.adapter_cfg.order_by_id):
            vehicles.sort(key=self._veh_id_sort_key)
        else:
            # Default Sort: reverse=True -> Descending dist -> [Furthest, ..., Closest]
            # So v[0] is furthest (Tail), v[-1] is closest (Head).
            vehicles.sort(key=lambda x: x.dist_to_stopline, reverse=True)
        
        # Assign order_index if not already set by trajectory matching
        has_trajectory_order = self.adapter_cfg.reference_trajectory and len(self.adapter_cfg.reference_trajectory) > 0
        if not has_trajectory_order:
            for i in range(len(vehicles)):
                v = vehicles[i]
                v.order_index = i
                
                # Calculate gap to the vehicle in front (i+1)
                if i < len(vehicles) - 1 and not bool(self.adapter_cfg.order_by_id):
                    v_front = vehicles[i+1]
                    # Dist is to stopline. v is further, v_front is closer.
                    # Gap = v.dist - v_front.dist (positive value)
                    # Note: This is center-to-center approx if we ignore length.
                    gap = v.dist_to_stopline - v_front.dist_to_stopline
                    v.front_gap = max(0.0, gap)
                    
                    # Relative speed = v_front.speed - v.speed
                    v.front_rel_speed = v_front.speed - v.speed
                else:
                    # Leading vehicle (Head)
                    v.front_gap = None
                    v.front_rel_speed = None
            
        return vehicles

    def _haversine_m(self, lat1, lon1, lat2, lon2):
        r = 6371000.0
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        d_phi = math.radians(lat2 - lat1)
        d_lam = math.radians(lon2 - lon1)
        a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return r * c

    def _is_at_station(self, lat: float, lon: float) -> bool:
        if not self.adapter_cfg.station_gps:
            return False
        for _s_idx, info in self.adapter_cfg.station_gps.items():
            s_lat = info.get("lat")
            s_lon = info.get("lon")
            # Default radius 15m if not specified
            radius = info.get("radius", 15.0)
            if s_lat is None or s_lon is None:
                continue
            dist = self._haversine_m(lat, lon, float(s_lat), float(s_lon))
            if dist <= float(radius):
                return True
        return False
    
    def _get_current_station_id(self, lat: float, lon: float) -> Optional[str]:
        """
        Get the station ID for the current GPS location.
        
        Args:
            lat: Vehicle latitude
            lon: Vehicle longitude
        
        Returns:
            Station ID if near a station, None otherwise
        """
        if not self.adapter_cfg.station_gps:
            return None
        
        for station_id, info in self.adapter_cfg.station_gps.items():
            s_lat = info.get("lat")
            s_lon = info.get("lon")
            radius = info.get("radius", 15.0)
            if s_lat is None or s_lon is None:
                continue
            dist = self._haversine_m(lat, lon, float(s_lat), float(s_lon))
            if dist <= float(radius):
                return str(station_id)
        
        return None
    
    def _get_station_avg_dwell(self, station_id: Optional[str]) -> float:
        """
        Get the average dwell time for a station.
        
        Args:
            station_id: Station identifier
        
        Returns:
            Average dwell time in seconds (default 20s if not configured)
        """
        if station_id is None or not self.adapter_cfg.station_gps:
            return 20.0  # Default dwell time
        
        info = self.adapter_cfg.station_gps.get(station_id)
        if info is None:
            return 20.0
        
        # Support avg_dwell field in station config
        avg_dwell = info.get("avg_dwell")
        if avg_dwell is not None:
            return float(avg_dwell)
        
        return 20.0  # Default

    @staticmethod
    def _veh_id_sort_key(v: VehicleState):
        vid = str(v.veh_id)
        try:
            return (0, int(vid))
        except Exception:
            return (1, vid)

    def _infer_order_from_reference_trajectory(
        self, vehicles: List[VehicleState], t_now: float
    ) -> List[VehicleState]:
        """
        Infer vehicle order_index from reference trajectory matching.
        
        Args:
            vehicles: List of vehicles with GPS coordinates
            t_now: Current timestamp
        
        Returns:
            Vehicles with updated order_index based on trajectory matching
        """
        ref_traj = self.adapter_cfg.reference_trajectory
        if not ref_traj or len(ref_traj) == 0:
            return vehicles
        
        # Match each vehicle to reference trajectory
        vehicle_matches = []
        unmatched_vehicles = []
        
        for veh in vehicles:
            best_match = None
            best_dist = float('inf')
            best_order = 0
            
            for traj_point in ref_traj:
                # Support both dict and object-like structures
                if isinstance(traj_point, dict):
                    traj_lat = float(traj_point.get('latitude', 0.0))
                    traj_lon = float(traj_point.get('longitude', 0.0))
                    traj_order = int(traj_point.get('order_index', 0))
                else:
                    # Assume object with attributes
                    traj_lat = float(getattr(traj_point, 'latitude', 0.0))
                    traj_lon = float(getattr(traj_point, 'longitude', 0.0))
                    traj_order = int(getattr(traj_point, 'order_index', 0))
                
                dist = self._haversine_m(veh.lat, veh.lon, traj_lat, traj_lon)
                if dist < best_dist:
                    best_dist = dist
                    best_match = traj_point
                    best_order = traj_order
            
            # Match threshold: 50 meters
            if best_match and best_dist < 50.0:
                vehicle_matches.append((veh, best_order, best_dist))
            else:
                unmatched_vehicles.append(veh)
        
        # Sort matched vehicles by trajectory order
        vehicle_matches.sort(key=lambda x: x[1])
        
        # Assign order_index based on trajectory position
        for new_order, (veh, traj_order, dist) in enumerate(vehicle_matches):
            veh.order_index = new_order
        
        # Append unmatched vehicles at the end
        for i, veh in enumerate(unmatched_vehicles):
            veh.order_index = len(vehicle_matches) + i
        
        # Return all vehicles in order
        sorted_vehicles = [v for v, _, _ in vehicle_matches] + unmatched_vehicles
        return sorted_vehicles

    def _map_match(
        self, lon: float, lat: float, target_junction: Optional[str]
    ) -> Tuple[float, str, float, float, float]:
        """
        Map (lon, lat) to (edge, pos) and compute distance to stopline.
        Returns (dist_to_stopline, edge_id, pos_along, proj_x, proj_y).
        """
        x, y = self.net.convertLonLat2XY(lon, lat)
        edges = self.net.getNeighboringEdges(x, y, self.radius)
        if not edges:
            return 0.0, "", 0.0, float(x), float(y)  # Off-road

        # Pick closest edge
        best_edge, dist_perp = edges[0]
        edge_id = str(best_edge.getID())
        
        # Project point onto edge shape to get along-edge position.
        shape = best_edge.getShape()
        pos_along = 0.0
        if shape and len(shape) >= 2:
            pos_along, _ = self._project_to_shape(shape, x, y)

        edge_len = float(best_edge.getLength())
        dist_to_end = max(0.0, edge_len - float(pos_along))

        # If we know target junction, add shortest path length from this edge to junction incoming edges.
        dist_to_junction = dist_to_end
        if target_junction:
            try:
                node = self.net.getNode(str(target_junction))
                incoming = list(node.getIncoming())
            except Exception:
                incoming = []
            if incoming and best_edge not in incoming:
                best_path = None
                for edge in incoming:
                    try:
                        path = self.net.getShortestPath(best_edge, edge)
                        if path and len(path) >= 2:
                            _edges, length = path
                            if length is not None and length >= 0:
                                if best_path is None or float(length) < float(best_path):
                                    best_path = float(length)
                    except Exception:
                        continue
                if best_path is not None:
                    dist_to_junction = float(dist_to_end) + float(best_path)

        proj_x, proj_y = self._project_point_on_shape(shape, x, y)
        return float(dist_to_junction), str(edge_id), float(pos_along), float(proj_x), float(proj_y)

    @staticmethod
    def _project_to_shape(shape: List[Tuple[float, float]], x: float, y: float) -> Tuple[float, float]:
        """Project point to polyline shape. Returns (along_length, perp_dist)."""
        best_along = 0.0
        best_dist = float("inf")
        accum = 0.0
        for i in range(len(shape) - 1):
            x1, y1 = shape[i]
            x2, y2 = shape[i + 1]
            dx = x2 - x1
            dy = y2 - y1
            seg_len2 = dx * dx + dy * dy
            if seg_len2 <= 1e-9:
                continue
            # projection factor
            t = ((x - x1) * dx + (y - y1) * dy) / seg_len2
            t = max(0.0, min(1.0, t))
            px = x1 + t * dx
            py = y1 + t * dy
            dist = math.hypot(x - px, y - py)
            along = accum + math.hypot(px - x1, py - y1)
            if dist < best_dist:
                best_dist = dist
                best_along = along
            accum += math.hypot(dx, dy)
        if best_dist == float("inf"):
            return 0.0, 0.0
        return float(best_along), float(best_dist)

    @staticmethod
    def _project_point_on_shape(shape: List[Tuple[float, float]], x: float, y: float) -> Tuple[float, float]:
        """Return closest point on shape to (x,y)."""
        best_px, best_py = x, y
        best_dist = float("inf")
        for i in range(len(shape) - 1):
            x1, y1 = shape[i]
            x2, y2 = shape[i + 1]
            dx = x2 - x1
            dy = y2 - y1
            seg_len2 = dx * dx + dy * dy
            if seg_len2 <= 1e-9:
                continue
            t = ((x - x1) * dx + (y - y1) * dy) / seg_len2
            t = max(0.0, min(1.0, t))
            px = x1 + t * dx
            py = y1 + t * dy
            dist = math.hypot(x - px, y - py)
            if dist < best_dist:
                best_dist = dist
                best_px, best_py = px, py
        return float(best_px), float(best_py)

    def _estimate_global_distance(
        self,
        *,
        veh_id: str,
        edge_id: str,
        pos_along: float,
        dist_to_junction: float,
        x: float,
        y: float,
        speed_mps: float,
        t_now: float,
    ) -> float:
        """Estimate cumulative distance along route using multi-frame GPS."""
        track = self._tracks.get(str(veh_id))
        if track is None:
            base_offset = None
            abs_s = None
            if self._origin_edge is not None:
                try:
                    curr_edge = self.net.getEdge(str(edge_id))
                    path = self.net.getShortestPath(self._origin_edge, curr_edge)
                    if path and len(path) >= 2:
                        _edges, length = path
                        if length is not None:
                            abs_s = float(length) + float(pos_along)
                except Exception:
                    abs_s = None
            if abs_s is not None:
                base_offset = float(abs_s)
            elif self.adapter_cfg.use_negative_dist_as_global:
                base_offset = -float(dist_to_junction)
            else:
                base_offset = 0.0
            track = VehicleTrack(
                last_edge_id=str(edge_id),
                last_pos=float(pos_along),
                last_time=float(t_now),
                last_x=float(x),
                last_y=float(y),
                cum_dist=0.0,
                base_offset=float(base_offset),
            )
            self._tracks[str(veh_id)] = track
            return float(track.base_offset)

        dt = max(0.0, float(t_now) - float(track.last_time))
        delta = 0.0
        if track.last_edge_id == str(edge_id):
            delta = float(pos_along) - float(track.last_pos)
        else:
            # edge switch: remaining on last edge + shortest path + new pos
            path_len = None
            try:
                prev_edge = self.net.getEdge(str(track.last_edge_id))
                curr_edge = self.net.getEdge(str(edge_id))
                edge_len = float(prev_edge.getLength())
                path = self.net.getShortestPath(prev_edge, curr_edge)
                if path and len(path) >= 2:
                    _edges, length = path
                    if length is not None:
                        path_len = float(length)
                if path_len is not None:
                    delta = max(0.0, float(edge_len) - float(track.last_pos)) + float(path_len) + float(pos_along)
                else:
                    delta = math.hypot(float(x) - float(track.last_x), float(y) - float(track.last_y))
            except Exception:
                delta = math.hypot(float(x) - float(track.last_x), float(y) - float(track.last_y))

        # jitter/rollback handling
        if delta < float(self.adapter_cfg.jitter_threshold_m):
            if delta < 0.0:
                delta = 0.0
        elif delta < 0.0:
            delta = 0.0

        # clamp large jumps by speed * dt
        max_speed = float(self.adapter_cfg.max_speed_mps) if self.adapter_cfg.max_speed_mps else None
        if max_speed is None or max_speed <= 0.1:
            max_speed = max(float(self.cfg.v_max) * 1.5, float(speed_mps) * 1.5, 1.0)
        max_delta = float(max_speed) * float(dt) * float(self.adapter_cfg.max_jump_factor) if dt > 0 else 0.0
        if dt <= 0.0:
            delta = 0.0
        elif max_delta > 0.0 and delta > float(max_delta):
            delta = float(max_delta)

        track.cum_dist = float(track.cum_dist) + max(0.0, float(delta))
        track.last_edge_id = str(edge_id)
        track.last_pos = float(pos_along)
        track.last_time = float(t_now)
        track.last_x = float(x)
        track.last_y = float(y)

        return float(track.base_offset) + float(track.cum_dist)


@dataclass
class VehicleTrack:
    def __init__(self):
        self.last_edge_id: Optional[str] = None
        self.last_pos: float = 0.0
        self.last_time: float = 0.0
        self.last_x: float = 0.0
        self.last_y: float = 0.0
        self.cum_dist: float = 0.0
        self.base_offset: float = 0.0
        self.stop_start_time: Optional[float] = None
        # History for acceleration calculation (last N points)
        self.history: List[Tuple[float, float, float]] = []  # (time, speed, cum_dist)
        self.max_history = 10  # Keep last 10 points
    
    def add_point(self, t: float, speed: float, cum_dist: float):
        """Add a trajectory point for acceleration calculation."""
        self.history.append((t, speed, cum_dist))
        if len(self.history) > self.max_history:
            self.history.pop(0)
    
    def compute_acceleration(self, current_time: float, current_speed: float) -> float:
        """
        Compute acceleration from recent trajectory points.
        
        Uses linear regression on speed-time pairs from recent history.
        Returns acceleration in m/s^2, or 0.0 if insufficient data.
        """
        if len(self.history) < 2:
            return 0.0
        
        # Use last 5 points for stability
        recent = self.history[-min(5, len(self.history)):]
        
        # Simple finite difference: (v_current - v_oldest) / (t_current - t_oldest)
        t_old, v_old, _ = recent[0]
        t_curr = current_time
        v_curr = current_speed
        
        dt = t_curr - t_old
        if dt < 0.5:  # Need at least 0.5s for stable calculation
            return 0.0
        
        dv = v_curr - v_old
        accel = dv / dt
        
        # Sanity check: typical bus acceleration is -2.0 to 2.0 m/s^2
        accel = max(-3.0, min(3.0, accel))
        
        return accel


def convert_plan_to_control_data(
    plan: Plan, 
    traffic_light_id: int = 0,
    intersection_id: Optional[str] = None,
    timestamp_ms: Optional[int] = None,
    action: Optional[str] = None,
    delta_t: Optional[float] = None,
    msg_cnt: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Format internal Plan to 'gq_signal_control_data' protocol.
    """
    cmd = plan.signal_action
    cmd_action = str(action if action is not None else cmd.action)
    
    # Map action/delta_t to integer seconds
    # Protocol: "controlTime": integer seconds, positive=extend, negative=shorten.
    control_time = 0
    try:
        delta_t_value = max(0.0, float(delta_t if delta_t is not None else cmd.delta_t))
    except Exception:
        delta_t_value = 0.0

    # Keep sub-second non-zero commands effective at protocol level.
    delta_seconds = int(round(float(delta_t_value)))
    if float(delta_t_value) > 0.0 and delta_seconds <= 0:
        delta_seconds = 1

    if cmd_action == "GREEN_EXTEND":
        control_time = int(delta_seconds)
    elif cmd_action == "GREEN_CALLBACK":
        control_time = -int(delta_seconds)

    if timestamp_ms is None:
        timestamp_ms = int(time.time() * 1000)
    if msg_cnt is None:
        msg_cnt = int(time.time())

    return {
        "timestamp": int(timestamp_ms),
        "msgCnt": int(msg_cnt),
        "intersectionId": str(intersection_id if intersection_id is not None else plan.intersection_id),
        "trafficLightId": int(traffic_light_id), # Need correct phase ID
        "controlTime": int(control_time)
    }
