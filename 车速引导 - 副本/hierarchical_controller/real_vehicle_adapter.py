from __future__ import annotations

"""Real-vehicle adapter (global mode only).

This module adapts the external control-frame JSON (control_frame_input.json) into the
core controller input model: hierarchical_controller.models.Snapshot.

Design goals:
  - Keep core algorithm unchanged (no SUMO/TraCI dependency).
  - Be strict on ordering and required fields to avoid silent wrong control.
  - Load ControllerConfig once (static), not per frame.
"""

from dataclasses import dataclass
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .models import ControllerConfig, SignalState, Snapshot, VehicleState


_EPS = 1e-9


def _as_float(x: Any, *, path: str) -> float:
    if isinstance(x, bool) or x is None:
        raise ValueError(f"{path} must be a number, got {type(x).__name__}")
    try:
        return float(x)
    except Exception as e:
        raise ValueError(f"{path} must be a number, got {x!r}") from e


def _as_int(x: Any, *, path: str) -> int:
    if isinstance(x, bool) or x is None:
        raise ValueError(f"{path} must be an integer, got {type(x).__name__}")
    try:
        return int(x)
    except Exception as e:
        raise ValueError(f"{path} must be an integer, got {x!r}") from e


def _as_bool(x: Any, *, path: str) -> bool:
    if isinstance(x, bool):
        return bool(x)
    raise ValueError(f"{path} must be a boolean, got {type(x).__name__}")


def _as_str(x: Any, *, path: str) -> str:
    if isinstance(x, str) and x:
        return str(x)
    raise ValueError(f"{path} must be a non-empty string, got {x!r}")


def _as_opt_float(x: Any, *, path: str) -> Optional[float]:
    if x is None:
        return None
    return _as_float(x, path=path)


def _as_opt_str(x: Any, *, path: str) -> Optional[str]:
    if x is None:
        return None
    if isinstance(x, str) and x:
        return str(x)
    raise ValueError(f"{path} must be a string or null, got {x!r}")


def _as_opt_int(x: Any, *, path: str) -> Optional[int]:
    if x is None:
        return None
    return _as_int(x, path=path)


def _get_mapping(obj: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError(f"{path} must be an object, got {type(obj).__name__}")
    return obj


def _get_sequence(obj: Any, *, path: str) -> Sequence[Any]:
    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes, bytearray)):
        raise ValueError(f"{path} must be an array, got {type(obj).__name__}")
    return obj


def _first_key(d: Mapping[str, Any], keys: Sequence[str]) -> Tuple[Optional[str], Any]:
    for k in keys:
        if k in d:
            return k, d.get(k)
    return None, None


def load_controller_config_json(path: str) -> ControllerConfig:
    """Load static ControllerConfig from a JSON file.

    The JSON keys should match hierarchical_controller.models.ControllerConfig fields, e.g.:
      v_min, v_max, a_min, a_max, jerk_max, H_target, h_min, delta_t_max, horizon_cycles, top_m,
      time_step, sample_per_window, switch_penalty, max_extra_dwell, safety_gap_min, route_length, v_cruise
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, Mapping):
        raise ValueError(f"config file must be a JSON object: {path}")
    return ControllerConfig(**dict(raw))  # rely on dataclass field validation in Snapshot.validate()


@dataclass(frozen=True)
class ControlFrameMeta:
    timestamp: float
    frame_id: Optional[int]
    intersection_id: Optional[str]


@dataclass(frozen=True)
class ParsedControlFrame:
    meta: ControlFrameMeta
    snapshot: Snapshot


@dataclass(frozen=True)
class GlobalAdapterOptions:
    """Adapter behavior options (global mode)."""

    fleet_intersection_id: str = "FLEET"
    require_pending_stop_duration_when_at_stop: bool = True


class GlobalControlFrameAdapter:
    """Parse external control-frame JSON into core Snapshot (global mode only)."""

    def __init__(self, *, config: ControllerConfig, options: Optional[GlobalAdapterOptions] = None) -> None:
        self._config = config
        self._opt = options or GlobalAdapterOptions()

    def parse_dict(self, data: Mapping[str, Any]) -> ParsedControlFrame:
        root = _get_mapping(data, path="$")

        header = _get_mapping(root.get("header"), path="$.header")
        t_now = _as_float(header.get("timestamp"), path="$.header.timestamp")
        frame_id = _as_opt_int(header.get("frame_id"), path="$.header.frame_id")
        intersection_id = _as_opt_str(header.get("intersection_id"), path="$.header.intersection_id")

        meta = ControlFrameMeta(timestamp=float(t_now), frame_id=frame_id, intersection_id=intersection_id)

        signal, signal_segments = self._parse_signal_state(root.get("signal_info"), t_now=float(t_now))
        vehicles = self._parse_vehicles(
            root.get("vehicles"),
            t_now=float(t_now),
            signal_window_source_by_tl_id={intersection_id: signal_segments} if intersection_id and signal_segments else {},
        )

        snapshot = Snapshot(
            t_now=float(t_now),
            intersection_id=str(self._opt.fleet_intersection_id),
            vehicles=vehicles,
            signal=signal,
            config=self._config,
            global_spacetime_gaps=self._parse_global_spacetime_gaps(root.get("global_spacetime_gaps")),
        )

        try:
            snapshot.validate()
        except Exception as e:
            fid = f" frame_id={frame_id}" if frame_id is not None else ""
            raise ValueError(f"control frame invalid{fid}: {e}") from e

        return ParsedControlFrame(meta=meta, snapshot=snapshot)

    def load_json(self, path: str) -> ParsedControlFrame:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return self.parse_dict(data)

    def _parse_global_spacetime_gaps(self, obj: Any) -> Optional[Dict[str, float]]:
        if obj is None:
            return None
        m = _get_mapping(obj, path="$.global_spacetime_gaps")
        out: Dict[str, float] = {}
        for k, v in m.items():
            if v is None:
                continue
            try:
                out[str(k)] = float(v)
            except Exception:
                continue
        return out or None

    def _parse_signal_state(self, obj: Any, *, t_now: float) -> Tuple[SignalState, List[Tuple[float, float]]]:
        if obj is None:
            return self._dummy_signal(t_now=float(t_now), note="missing_signal_info"), []

        s = _get_mapping(obj, path="$.signal_info")
        cycle = _as_opt_float(s.get("cycle_length"), path="$.signal_info.cycle_length")
        confidence = _as_opt_float(s.get("confidence", 1.0), path="$.signal_info.confidence") or 1.0
        phase_status = s.get("current_phase_status")

        green_windows = s.get("green_windows")
        segments: List[Tuple[float, float]] = []
        if green_windows is not None:
            seq = _get_sequence(green_windows, path="$.signal_info.green_windows")
            for i, w in enumerate(seq):
                w_m = _get_mapping(w, path=f"$.signal_info.green_windows[{i}]")
                a = _as_float(w_m.get("start_abs"), path=f"$.signal_info.green_windows[{i}].start_abs")
                b = _as_float(w_m.get("end_abs"), path=f"$.signal_info.green_windows[{i}].end_abs")
                segments.append((float(a), float(b)))

        if not segments:
            return self._dummy_signal(t_now=float(t_now), note="empty_green_windows"), []

        # Use segments-mode so validate uses the provided list directly.
        cycle_eff = float(cycle) if cycle is not None and float(cycle) > _EPS else 1_000_000.0
        note = None
        if phase_status is not None:
            note = f"phase={phase_status}"
        return (
            SignalState(
                cycle=float(cycle_eff),
                green_start_abs=float(segments[0][0]),
                green_end_abs=float(segments[0][1]),
                green_segments_abs=[(float(a), float(b)) for a, b in segments],
                phase_note=note,
                confidence=float(confidence),
            ),
            [(float(a), float(b)) for a, b in segments],
        )

    def _dummy_signal(self, *, t_now: float, note: str) -> SignalState:
        cycle = 1_000_000.0
        return SignalState(
            cycle=float(cycle),
            green_start_abs=float(t_now),
            green_end_abs=float(t_now) + float(cycle),
            green_segments_abs=None,
            phase_note=str(note),
            confidence=1.0,
        )

    def _parse_vehicles(
        self,
        obj: Any,
        *,
        t_now: float,
        signal_window_source_by_tl_id: Mapping[str, List[Tuple[float, float]]],
    ) -> List[VehicleState]:
        seq = _get_sequence(obj, path="$.vehicles")
        vehicles: List[VehicleState] = []
        for i, raw in enumerate(seq):
            v = _get_mapping(raw, path=f"$.vehicles[{i}]")
            veh_id = _as_str(v.get("veh_id"), path=f"$.vehicles[{i}].veh_id")
            order_index = _as_int(v.get("order_index"), path=f"$.vehicles[{i}].order_index")

            state = _get_mapping(v.get("state"), path=f"$.vehicles[{i}].state")
            global_distance = _as_float(state.get("global_distance"), path=f"$.vehicles[{i}].state.global_distance")
            dist_to_stopline = _as_float(state.get("dist_to_stopline"), path=f"$.vehicles[{i}].state.dist_to_stopline")

            speed_key, speed_val = _first_key(state, ["speed_mps", "speed", "v_mps"])
            if speed_key is None:
                raise ValueError(f"$.vehicles[{i}].state.speed_mps is required")
            speed = _as_float(speed_val, path=f"$.vehicles[{i}].state.{speed_key}")

            accel_key, accel_val = _first_key(state, ["accel_mps2", "accel", "a_mps2"])
            accel = _as_opt_float(accel_val, path=f"$.vehicles[{i}].state.{accel_key or 'accel_mps2'}")

            at_stop = _as_bool(state.get("at_stop"), path=f"$.vehicles[{i}].state.at_stop")

            dwell_key, dwell_val = _first_key(state, ["dwell_elapsed_s", "dwell_elapsed", "dwell_s"])
            if dwell_key is None:
                raise ValueError(f"$.vehicles[{i}].state.dwell_elapsed_s is required")
            dwell_elapsed = _as_float(dwell_val, path=f"$.vehicles[{i}].state.{dwell_key}")

            pending_key, pending_val = _first_key(
                state,
                [
                    "pending_stop_remaining_s",
                    "pending_stop_duration_s",
                    "pending_stop_duration",
                    "pending_stop_s",
                ],
            )
            pending_stop = 0.0
            if pending_key is not None:
                pending_stop = _as_float(pending_val, path=f"$.vehicles[{i}].state.{pending_key}")
            else:
                if bool(at_stop) and bool(self._opt.require_pending_stop_duration_when_at_stop):
                    raise ValueError(
                        f"$.vehicles[{i}].state.pending_stop_remaining_s is required when at_stop=true "
                        f"(veh_id={veh_id})"
                    )

            perception = v.get("perception")
            front_gap: Optional[float] = None
            front_rel_speed: Optional[float] = None
            if perception is not None:
                p = _get_mapping(perception, path=f"$.vehicles[{i}].perception")
                front_gap = _as_opt_float(p.get("front_gap_m"), path=f"$.vehicles[{i}].perception.front_gap_m")
                front_rel_speed = _as_opt_float(
                    p.get("front_rel_speed_mps"), path=f"$.vehicles[{i}].perception.front_rel_speed_mps"
                )

            v2x = v.get("v2x_info")
            signal_fallback = None
            if isinstance(v2x, Mapping):
                try:
                    tl_id_raw = v2x.get("next_tl_id")
                except Exception:
                    tl_id_raw = None
                tl_id = str(tl_id_raw) if isinstance(tl_id_raw, str) and tl_id_raw else None
                if tl_id and tl_id in signal_window_source_by_tl_id:
                    signal_fallback = list(signal_window_source_by_tl_id[tl_id])
            (
                next_tl_id,
                next_tl_index,
                next_tl_dist,
                next_tl_conn_state,
                next_tl_remaining,
                next_tl_green_segments_abs,
            ) = self._parse_v2x_info(v2x, signal_info_window_source=None, v2x_path=f"$.vehicles[{i}].v2x_info")
            if next_tl_green_segments_abs is None and signal_fallback:
                next_tl_green_segments_abs = [(float(a), float(b)) for a, b in signal_fallback]

            vehicles.append(
                VehicleState(
                    veh_id=str(veh_id),
                    order_index=int(order_index),
                    dist_to_stopline=float(dist_to_stopline),
                    speed=float(speed),
                    accel=accel,
                    at_stop=bool(at_stop),
                    dwell_elapsed=float(dwell_elapsed),
                    front_gap=front_gap,
                    front_rel_speed=front_rel_speed,
                    pending_stop_duration=float(max(0.0, pending_stop)),
                    global_distance=float(global_distance),
                    next_tl_id=next_tl_id,
                    next_tl_index=next_tl_index,
                    next_tl_dist=next_tl_dist,
                    next_tl_conn_state=next_tl_conn_state,
                    next_tl_remaining=next_tl_remaining,
                    next_tl_green_segments_abs=next_tl_green_segments_abs,
                    upcoming_tls=None,
                )
            )

        # Sort vehicles by order_index (tail -> head) and enforce contiguous indices with a helpful error.
        vehicles_sorted = sorted(vehicles, key=lambda x: int(x.order_index))
        expected = list(range(len(vehicles_sorted)))
        actual = [int(v.order_index) for v in vehicles_sorted]
        if actual != expected:
            raise ValueError(f"$.vehicles.order_index must be exactly {expected} (tail=0..head=N-1), got {actual}")
        return vehicles_sorted

    def _parse_v2x_info(
        self,
        obj: Any,
        *,
        signal_info_window_source: Optional[List[Tuple[float, float]]],
        v2x_path: str,
    ) -> Tuple[Optional[str], Optional[int], Optional[float], Optional[str], Optional[float], Optional[List[Tuple[float, float]]]]:
        if obj is None:
            return None, None, None, None, None, None
        m = _get_mapping(obj, path=v2x_path)

        next_tl_id = _as_opt_str(m.get("next_tl_id"), path=f"{v2x_path}.next_tl_id")
        next_tl_index = _as_opt_int(m.get("next_tl_index"), path=f"{v2x_path}.next_tl_index")
        next_tl_dist = _as_opt_float(m.get("next_tl_dist"), path=f"{v2x_path}.next_tl_dist")
        next_tl_conn_state = _as_opt_str(m.get("next_tl_conn_state"), path=f"{v2x_path}.next_tl_conn_state")

        rem_key, rem_val = _first_key(m, ["next_tl_remaining_s", "next_tl_remaining", "remaining_s"])
        next_tl_remaining = _as_opt_float(rem_val, path=f"{v2x_path}.{rem_key or 'next_tl_remaining_s'}")

        # Optional: V2X-provided green windows for the next TLS.
        green_src = m.get("green_windows") or m.get("next_green_windows") or None
        segments: List[Tuple[float, float]] = []
        if green_src is not None:
            seq = _get_sequence(green_src, path=f"{v2x_path}.green_windows")
            for i, w in enumerate(seq):
                w_m = _get_mapping(w, path=f"{v2x_path}.green_windows[{i}]")
                a = _as_float(w_m.get("start_abs"), path=f"{v2x_path}.green_windows[{i}].start_abs")
                b = _as_float(w_m.get("end_abs"), path=f"{v2x_path}.green_windows[{i}].end_abs")
                segments.append((float(a), float(b)))

        # Fallback: allow the caller to pass a signal-level window list to reuse for next TLS.
        if not segments and signal_info_window_source:
            segments = list(signal_info_window_source)

        next_tl_green_segments_abs = [(float(a), float(b)) for a, b in segments] if segments else None
        return (
            next_tl_id,
            next_tl_index,
            next_tl_dist,
            next_tl_conn_state,
            next_tl_remaining,
            next_tl_green_segments_abs,
        )


def load_snapshot_from_control_frame(
    *,
    control_frame_input_path: str,
    controller_config_path: str,
    options: Optional[GlobalAdapterOptions] = None,
) -> ParsedControlFrame:
    cfg = load_controller_config_json(controller_config_path)
    adapter = GlobalControlFrameAdapter(config=cfg, options=options)
    return adapter.load_json(control_frame_input_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Adapt real-vehicle control frame JSON to Snapshot (global mode).")
    parser.add_argument("--config", required=True, help="Path to static ControllerConfig JSON.")
    parser.add_argument("--input", required=True, help="Path to control_frame_input.json.")
    parser.add_argument(
        "--dump-snapshot",
        default=None,
        help="Optional: dump the adapted Snapshot (as dict) to a JSON file for inspection.",
    )
    args = parser.parse_args()

    parsed = load_snapshot_from_control_frame(
        control_frame_input_path=str(args.input),
        controller_config_path=str(args.config),
        options=GlobalAdapterOptions(),
    )

    print(
        f"[adapter] OK frame_id={parsed.meta.frame_id} timestamp={parsed.meta.timestamp} "
        f"vehicles={len(parsed.snapshot.vehicles)}"
    )

    if args.dump_snapshot:
        dump_obj = {
            "t_now": parsed.snapshot.t_now,
            "intersection_id": parsed.snapshot.intersection_id,
            "vehicles": [vars(v) for v in parsed.snapshot.vehicles],
            "signal": vars(parsed.snapshot.signal),
            "config": vars(parsed.snapshot.config),
            "global_spacetime_gaps": parsed.snapshot.global_spacetime_gaps,
        }
        with open(str(args.dump_snapshot), "w", encoding="utf-8") as f:
            json.dump(dump_obj, f, indent=2, ensure_ascii=False)
        print(f"[adapter] Snapshot dumped to {args.dump_snapshot}")
