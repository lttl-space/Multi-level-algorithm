from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from kafka import KafkaConsumer, KafkaProducer
except Exception as exc:  # pragma: no cover - runtime import
    raise ImportError("kafka-python is required: pip install kafka-python") from exc

if False:  # Type hinting only
    from metrics_collector import MetricsCollector


def _load_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


DEFAULT_KAFKA_OUT_DIR = os.path.join("results", "kafka")


def _init_run_dir(base_dir: Optional[str], *, mode: str) -> str:
    """Create and return an output directory for this run.

    We intentionally keep Kafka artifacts out of the repo root to reduce clutter.
    """
    base = str(base_dir).strip() if base_dir and str(base_dir).strip() else DEFAULT_KAFKA_OUT_DIR
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = str(mode).strip().replace(" ", "_") if mode else "run"
    run_dir = os.path.join(base, f"{timestamp_str}_{suffix}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


EXCLUDED_LOG_TOPICS = {"gq_participants_data_cushion", "gq_participants_data_merge"}


def _should_log_topic(topic: str, include_all: bool) -> bool:
    if include_all:
        return True
    return str(topic) not in EXCLUDED_LOG_TOPICS


def _write_to_log(path: str, topic: str, data: Any) -> None:
    parent = os.path.dirname(str(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    log_entry = {
        "local_save_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
        "topic": topic,
        "data": data,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


def _auto_plot_metrics(metrics_path: str) -> None:
    if not metrics_path:
        return
    if not os.path.exists(metrics_path):
        print(f"[plot] metrics file not found: {metrics_path}")
        return
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "visualize_kafka_metrics.py")
    if not os.path.exists(script_path):
        print(f"[plot] visualize script not found: {script_path}")
        return
    try:
        subprocess.run([sys.executable, script_path, "--input", metrics_path], check=False)
    except Exception as e:
        print(f"[plot] failed to run visualize_kafka_metrics.py: {e}")


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


def _plan_to_vehicle_control_payload(plan: Any) -> Dict[str, Any]:
    per_vehicle = []
    for vp in list(getattr(plan, "per_vehicle", []) or []):
        per_vehicle.append(
            {
                "veh_id": str(getattr(vp, "veh_id")),
                "target_toa": float(getattr(vp, "target_toa")),
                "target_speed": float(getattr(vp, "target_speed")),
                "target_accel": float(getattr(vp, "target_accel")),
                "extra_dwell_cmd": float(getattr(vp, "extra_dwell_cmd")),
                "exec_speed_cmd": float(getattr(vp, "exec_speed_cmd")),
                "exec_mode": str(getattr(vp, "exec_mode")),
            }
        )
    return {
        "topic": "vehicle_control_plans",
        "data": {
            "schema_version": 2,
            "generated_at": int(time.time() * 1000),
            "t_now": float(getattr(plan, "t_now")),
            "per_vehicle": per_vehicle,
        },
    }


class _NullRecorder:
    def record(self, *_args, **_kwargs) -> None:
        return None

    def close(self) -> None:
        return None


def _init_db_recorder(args: argparse.Namespace, run_dir: str):
    mode = str(getattr(args, "db_mode", "mysql") or "mysql").strip().lower()
    if mode == "none":
        print("[db] disabled (--db-mode none)")
        return _NullRecorder()

    if mode == "mysql":
        try:
            from hierarchical_controller.database_mysql_example import DatabaseRecorderMySQL

            recorder = DatabaseRecorderMySQL(
                host=str(args.mysql_host),
                user=str(args.mysql_user),
                password=str(args.mysql_password),
                database=str(args.mysql_database),
            )
            print(
                f"[db] MySQL enabled: host={args.mysql_host} db={args.mysql_database} user={args.mysql_user}"
            )
            return recorder
        except Exception as e:
            print(f"[db][warn] MySQL init failed: {e}. Falling back to SQLite.")
            mode = "sqlite"

    if mode == "sqlite":
        sqlite_path = str(args.sqlite_path).strip() if str(args.sqlite_path).strip() else os.path.join(run_dir, "kafka_control.db")
        try:
            from hierarchical_controller.database import DatabaseRecorder

            recorder = DatabaseRecorder(sqlite_path)
            print(f"[db] SQLite enabled: {sqlite_path}")
            return recorder
        except Exception as e:
            print(f"[db][warn] SQLite init failed: {e}. DB recording disabled.")
            return _NullRecorder()

    print(f"[db][warn] Unknown db mode={mode!r}. DB recording disabled.")
    return _NullRecorder()


def _iter_participant_records(payload: Any) -> Iterable[Tuple[Dict[str, Any], Optional[float]]]:
    if not isinstance(payload, dict):
        return []
    trajectories = payload.get("participantTrajectories", [])
    if not isinstance(trajectories, list):
        return []
    out: List[Tuple[Dict[str, Any], Optional[float]]] = []
    for group in trajectories:
        if not isinstance(group, dict):
            continue
        group_ts = _parse_timestamp(group.get("timestamp"))
        values = group.get("value", [])
        if not isinstance(values, list):
            continue
        for v in values:
            if isinstance(v, dict):
                out.append((v, group_ts))
    return out


def _parse_timestamp(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        ts = float(value)
    except Exception:
        return None
    if ts >= 1e12:
        ts = ts / 1000.0
    return float(ts)


def _extract_vehicle_time(v_data: Dict[str, Any], group_ts: Optional[float]) -> Optional[float]:
    for key in ("timestamp", "globalTimeStamp", "ts", "time"):
        if key in v_data:
            ts = _parse_timestamp(v_data.get(key))
            if ts is not None:
                return ts
    return group_ts


def _get_message_time(payload: Dict[str, Any]) -> Optional[float]:
    if not isinstance(payload, dict):
        return None
    for key in ("timestamp", "ts", "time"):
        if key in payload:
            try:
                ts = float(payload.get(key))
                if ts >= 1e12:
                    ts = ts / 1000.0
                return float(ts)
            except Exception:
                continue
    header = payload.get("header")
    if isinstance(header, dict) and "timestamp" in header:
        try:
            ts = float(header.get("timestamp"))
            if ts >= 1e12:
                ts = ts / 1000.0
            return float(ts)
        except Exception:
            return None
    return None


def _normalize_signal_id(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, dict):
        if "id" in value:
            value = value.get("id")
        else:
            return None
    try:
        text = str(value).strip()
    except Exception:
        return None
    return text or None


def _signal_id_keys(value: Any) -> List[str]:
    text = _normalize_signal_id(value)
    if not text:
        return []
    keys = [text]
    lower = text.lower()
    if lower != text:
        keys.append(lower)
    return keys


def _extract_signal_id(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None

    intersections = payload.get("intersections", [])
    if isinstance(intersections, list):
        for item in intersections:
            if not isinstance(item, dict):
                continue
            signal_id = _normalize_signal_id(item.get("intersectionId"))
            if signal_id:
                return signal_id

    for key in ("trafficSignalId", "intersectionId", "signalId", "id"):
        signal_id = _normalize_signal_id(payload.get(key))
        if signal_id:
            return signal_id
    return None


def _coerce_float(value: Any, *, scale: float = 1.0) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value) * float(scale)
    except Exception:
        return None


def _coerce_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _coerce_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return None


def _normalize_conn_state(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:1]


def _append_unique(items: List[str], value: Any) -> None:
    text = _normalize_signal_id(value)
    if not text:
        return
    if text not in items:
        items.append(text)


def _merge_green_segments(segments: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    cleaned: List[Tuple[float, float]] = []
    for raw_a, raw_b in list(segments or []):
        try:
            a = float(raw_a)
            b = float(raw_b)
        except Exception:
            continue
        if b <= a:
            continue
        cleaned.append((a, b))
    if not cleaned:
        return []
    cleaned.sort(key=lambda item: (item[0], item[1]))
    merged: List[List[float]] = []
    for a, b in cleaned:
        if not merged or a > merged[-1][1] + 1e-6:
            merged.append([a, b])
        else:
            merged[-1][1] = max(float(merged[-1][1]), b)
    return [(float(a), float(b)) for a, b in merged]


def _derive_conn_state_from_segments(
    t_now: float,
    green_segments_abs: Iterable[Tuple[float, float]],
) -> Tuple[Optional[str], Optional[float]]:
    segs = _merge_green_segments(green_segments_abs)
    if not segs:
        return None, None
    for a, b in segs:
        if float(a) <= float(t_now) + 1e-6 <= float(b) + 1e-6:
            return "g", max(0.0, float(b) - float(t_now))
        if float(a) > float(t_now) + 1e-6:
            return "r", max(0.0, float(a) - float(t_now))
    return "r", 0.0


def _build_junction_context(raw_map: Any) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    lookup: Dict[str, str] = {}
    meta_by_junction: Dict[str, Dict[str, Any]] = {}
    if not isinstance(raw_map, dict):
        return lookup, meta_by_junction

    def _ensure_meta(canonical: Any) -> Optional[Dict[str, Any]]:
        canonical_id = _normalize_signal_id(canonical)
        if not canonical_id:
            return None
        meta = meta_by_junction.setdefault(
            canonical_id,
            {
                "junction_id": canonical_id,
                "aliases": [],
                "external_ids": [],
                "spat_ids": [],
                "traffic_signal_ids": [],
                "tl_index": None,
                "conn_state_hint": None,
                "signal_locked_keep": False,
            },
        )
        _append_unique(meta["aliases"], canonical_id)
        return meta

    def _add(alias: Any, canonical: Any, *, bucket: Optional[str] = None) -> None:
        canonical_id = _normalize_signal_id(canonical)
        if not canonical_id:
            return
        meta = _ensure_meta(canonical_id)
        if meta is None:
            return
        alias_id = _normalize_signal_id(alias)
        if alias_id:
            _append_unique(meta["aliases"], alias_id)
            if bucket in {"external_ids", "spat_ids", "traffic_signal_ids"}:
                _append_unique(meta[bucket], alias_id)
        for key in _signal_id_keys(alias):
            lookup[key] = canonical_id

    for raw_key, raw_value in raw_map.items():
        key_id = _normalize_signal_id(raw_key)

        if isinstance(raw_value, str):
            canonical_id = _normalize_signal_id(raw_value) or key_id
            if canonical_id:
                _add(canonical_id, canonical_id)
            if key_id:
                _add(key_id, canonical_id, bucket="external_ids")
            continue

        if isinstance(raw_value, list):
            if not key_id:
                continue
            _add(key_id, key_id)
            for alias in raw_value:
                _add(alias, key_id, bucket="external_ids")
            continue

        if isinstance(raw_value, dict):
            canonical_id = (
                _normalize_signal_id(raw_value.get("junction_id"))
                or _normalize_signal_id(raw_value.get("internal_id"))
                or _normalize_signal_id(raw_value.get("sumo_junction_id"))
                or _normalize_signal_id(raw_value.get("target_junction_id"))
                or key_id
            )
            if not canonical_id:
                continue

            _add(canonical_id, canonical_id)
            if key_id:
                bucket = "external_ids" if key_id != canonical_id else None
                _add(key_id, canonical_id, bucket=bucket)

            meta = _ensure_meta(canonical_id)
            if meta is None:
                continue

            tl_index = None
            for tl_index_key in ("tl_index", "tls_index", "next_tl_index", "link_index"):
                tl_index = _coerce_int(raw_value.get(tl_index_key))
                if tl_index is not None:
                    meta["tl_index"] = tl_index
                    break

            for conn_key in ("conn_state_hint", "default_conn_state", "conn_state"):
                conn_hint = _normalize_conn_state(raw_value.get(conn_key))
                if conn_hint:
                    meta["conn_state_hint"] = conn_hint
                    break

            locked_keep = _coerce_bool(raw_value.get("signal_locked_keep"))
            if locked_keep is not None:
                meta["signal_locked_keep"] = bool(locked_keep)

            for alias_key in (
                "aliases",
                "external_ids",
                "signal_ids",
                "spat_ids",
                "traffic_signal_ids",
            ):
                aliases = raw_value.get(alias_key)
                bucket = None
                if alias_key in {"external_ids", "signal_ids"}:
                    bucket = "external_ids"
                elif alias_key == "spat_ids":
                    bucket = "spat_ids"
                elif alias_key == "traffic_signal_ids":
                    bucket = "traffic_signal_ids"
                if isinstance(aliases, list):
                    for alias in aliases:
                        _add(alias, canonical_id, bucket=bucket)
                elif aliases is not None:
                    _add(aliases, canonical_id, bucket=bucket)
            continue

        if key_id:
            _add(key_id, key_id)

    return lookup, meta_by_junction


def _build_junction_lookup(raw_map: Any) -> Dict[str, str]:
    lookup, _meta = _build_junction_context(raw_map)
    return lookup


def _resolve_junction_id(signal_id: Any, junction_lookup: Dict[str, str]) -> Optional[str]:
    for key in _signal_id_keys(signal_id):
        resolved = junction_lookup.get(key)
        if resolved:
            return resolved
    return None


def _format_signal_log_label(payload: Any, junction_lookup: Dict[str, str]) -> str:
    raw_signal_id = _extract_signal_id(payload)
    if raw_signal_id is None:
        return "Unknown"
    resolved = _resolve_junction_id(raw_signal_id, junction_lookup)
    if resolved and resolved != raw_signal_id:
        return f"{raw_signal_id} -> {resolved}"
    return str(raw_signal_id)


def _extract_spat_green_segments(intersection_payload: Dict[str, Any], t_now: float) -> List[Tuple[float, float]]:
    segments: List[Tuple[float, float]] = []
    if not isinstance(intersection_payload, dict):
        return segments
    phases = intersection_payload.get("phases", [])
    if not isinstance(phases, list):
        return segments
    for phase in phases:
        if not isinstance(phase, dict):
            continue
        phase_states = phase.get("phaseStates", [])
        if not isinstance(phase_states, list):
            continue
        for state in phase_states:
            if not isinstance(state, dict):
                continue
            if _coerce_int(state.get("light")) != 5:
                continue
            counting = state.get("timing", {}).get("counting", {})
            if not isinstance(counting, dict):
                continue
            start_s = _coerce_float(counting.get("startTime"), scale=0.1)
            end_s = _coerce_float(counting.get("likelyEndTime"), scale=0.1)
            if start_s is None or end_s is None or end_s <= start_s:
                continue
            segments.append((float(t_now) + float(start_s), float(t_now) + float(end_s)))
    return _merge_green_segments(segments)


def _merge_signal_cache_entry(
    previous: Optional[Dict[str, Any]],
    incoming: Dict[str, Any],
) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(previous or {})
    for key in (
        "junction_id",
        "tl_index",
        "conn_state",
        "phase_note",
        "source_topic",
        "signal_locked_keep",
    ):
        value = incoming.get(key)
        if value is not None and value != "":
            merged[key] = value

    remaining = incoming.get("remaining")
    if remaining is not None:
        merged["remaining"] = float(remaining)

    timestamp = incoming.get("timestamp")
    if timestamp is not None:
        merged["timestamp"] = float(timestamp)

    green_segments = incoming.get("green_segments_abs")
    if green_segments:
        merged["green_segments_abs"] = _merge_green_segments(green_segments)
    elif "green_segments_abs" not in merged:
        merged["green_segments_abs"] = []

    raw_ids: List[str] = []
    for raw_id in list(merged.get("raw_ids") or []):
        _append_unique(raw_ids, raw_id)
    for raw_id in list(incoming.get("raw_ids") or []):
        _append_unique(raw_ids, raw_id)
    raw_signal_id = incoming.get("raw_signal_id")
    if raw_signal_id is not None:
        _append_unique(raw_ids, raw_signal_id)
    merged["raw_ids"] = raw_ids
    return merged


def _extract_signal_cache_entries(
    payload: Any,
    *,
    source_topic: str,
    junction_lookup: Dict[str, str],
    junction_meta_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not isinstance(payload, dict):
        return entries

    t_now = _get_message_time(payload)
    if t_now is None:
        t_now = float(time.time())

    intersections = payload.get("intersections", [])
    if isinstance(intersections, list) and intersections:
        for item in intersections:
            if not isinstance(item, dict):
                continue
            raw_signal_id = _normalize_signal_id(item.get("intersectionId"))
            if not raw_signal_id:
                continue
            junction_id = _resolve_junction_id(raw_signal_id, junction_lookup) or raw_signal_id
            meta = dict(junction_meta_by_id.get(junction_id) or {})
            green_segments = _extract_spat_green_segments(item, float(t_now))
            conn_state, remaining = _derive_conn_state_from_segments(float(t_now), green_segments)
            entries.append(
                {
                    "junction_id": str(junction_id),
                    "raw_signal_id": str(raw_signal_id),
                    "raw_ids": [str(raw_signal_id)],
                    "timestamp": float(t_now),
                    "green_segments_abs": list(green_segments),
                    "remaining": remaining,
                    "conn_state": conn_state or meta.get("conn_state_hint"),
                    "tl_index": meta.get("tl_index"),
                    "signal_locked_keep": bool(meta.get("signal_locked_keep", False)),
                    "phase_note": f"SPAT:{payload.get('name') or raw_signal_id}",
                    "source_topic": str(source_topic),
                }
            )
        return entries

    raw_signal_id = _extract_signal_id(payload)
    if not raw_signal_id:
        return entries
    junction_id = _resolve_junction_id(raw_signal_id, junction_lookup) or raw_signal_id
    meta = dict(junction_meta_by_id.get(junction_id) or {})
    green_remain = _coerce_float(payload.get("greenRemainTime"))
    yellow_remain = _coerce_float(payload.get("yellowRemainTime"))
    red_remain = _coerce_float(payload.get("redRemainTime"))
    conn_state = None
    remaining = None
    green_segments: List[Tuple[float, float]] = []
    if green_remain is not None and green_remain > 0.0:
        conn_state = "g"
        remaining = float(green_remain)
        green_segments = [(float(t_now), float(t_now) + float(green_remain))]
    elif yellow_remain is not None and yellow_remain > 0.0:
        conn_state = "y"
        remaining = float(yellow_remain)
    elif red_remain is not None and red_remain > 0.0:
        conn_state = "r"
        remaining = float(red_remain)

    entries.append(
        {
            "junction_id": str(junction_id),
            "raw_signal_id": str(raw_signal_id),
            "raw_ids": [str(raw_signal_id)],
            "timestamp": float(t_now),
            "green_segments_abs": list(green_segments),
            "remaining": remaining,
            "conn_state": conn_state or meta.get("conn_state_hint"),
            "tl_index": meta.get("tl_index"),
            "signal_locked_keep": bool(meta.get("signal_locked_keep", False)),
            "phase_note": f"RealtimePhase:{payload.get('phasePosition')}",
            "source_topic": str(source_topic),
        }
    )
    return entries


def _match_vehicle_to_reference_context(
    lat: float,
    lon: float,
    reference_trajectory: List[Any],
    *,
    max_distance_m: float = 3.0,
    max_upcoming_tls: int = 3,
) -> Optional[Dict[str, Any]]:
    if not reference_trajectory:
        return None

    closest_index = -1
    closest_point = None
    min_dist_m = float("inf")
    for idx, pt in enumerate(reference_trajectory):
        try:
            d_m = _haversine_m(float(lat), float(lon), float(pt.latitude), float(pt.longitude))
        except Exception:
            continue
        if d_m < min_dist_m:
            min_dist_m = d_m
            closest_index = idx
            closest_point = pt

    if closest_point is None or min_dist_m > float(max_distance_m):
        return None

    current_global = float(getattr(closest_point, "global_distance", 0.0) or 0.0)
    upcoming_tls: List[Dict[str, Any]] = []
    seen_tls: set[str] = set()
    for pt in reference_trajectory[max(0, int(closest_index)) :]:
        raw_tl_id = _normalize_signal_id(getattr(pt, "traffic_light_id", None))
        tl_local_dist = _coerce_float(getattr(pt, "distance_to_stopline", None))
        future_global = _coerce_float(getattr(pt, "global_distance", None))
        if not raw_tl_id or tl_local_dist is None or future_global is None:
            continue
        if raw_tl_id in seen_tls:
            continue
        tl_dist = max(0.0, float(future_global) - float(current_global) + float(tl_local_dist))
        upcoming_tls.append(
            {
                "raw_tl_id": str(raw_tl_id),
                "tl_dist": float(tl_dist),
            }
        )
        seen_tls.add(raw_tl_id)
        if len(upcoming_tls) >= max(1, int(max_upcoming_tls)):
            break

    return {
        "distance_to_stopline": float(getattr(closest_point, "distance_to_stopline", 0.0) or 0.0),
        "global_distance": float(current_global),
        "next_tl_id": _normalize_signal_id(getattr(closest_point, "traffic_light_id", None)),
        "distance_to_path_m": float(min_dist_m),
        "upcoming_tls": upcoming_tls,
    }


def _compute_headways(
    *,
    snapshot,
    collector: MetricsCollector,
    v_nom: float,
) -> Dict[str, float]:
    """Compute spacetime headways for adjacent pairs and return gaps for control."""
    ordered = sorted(snapshot.vehicles, key=lambda v: int(v.order_index))
    t_now = float(snapshot.t_now)

    for v in ordered:
        collector.update_trajectory(str(v.veh_id), float(v.global_distance), float(t_now))

    realtime: Dict[str, float] = {}
    projected: Dict[str, float] = {}
    for i in range(len(ordered) - 1):
        rear = ordered[i]
        front = ordered[i + 1]
        rear_id = str(rear.veh_id)
        front_id = str(front.veh_id)
        rear_dist = float(rear.global_distance)
        front_dist = float(front.global_distance)
        gap_dist = float(front_dist) - float(rear_dist)
        h_proj = float(gap_dist) / max(1.0, float(v_nom))
        projected[rear_id] = float(h_proj)

        h_true = collector.calculate_spacetime_headway(
            rear_bus_id=rear_id,
            front_bus_id=front_id,
            time=float(t_now),
            rear_dist=float(rear_dist),
        )
        if h_true >= 0.0:
            realtime[rear_id] = float(h_true)
            collector.record_realtime_headway(
                time=float(t_now),
                front_bus=front_id,
                rear_bus=rear_id,
                distance_gap=float(gap_dist),
                rear_bus_speed=float(rear.speed),
                spacetime_headway=float(h_true),
                projected_headway=float(h_proj),
                headway_source="spacetime",
            )

    # Prefer realtime headways if available, otherwise fall back to projected.
    gaps_for_control: Dict[str, float] = {}
    for rear_id, h_proj in projected.items():
        if rear_id in realtime:
            gaps_for_control[rear_id] = float(realtime[rear_id])
        else:
            gaps_for_control[rear_id] = float(h_proj)

    return gaps_for_control


def main() -> int:
    parser = argparse.ArgumentParser(description="Kafka -> Snapshot -> global headway control.")
    # Align defaults with test.py
    parser.add_argument("--bootstrap", default="1.202.169.148:19092", help="Kafka bootstrap servers.")
    parser.add_argument("--topic-participants", default="gq_participants_data")
    parser.add_argument("--topic-signal", default="gq_signal_realtime_status")
    parser.add_argument("--topic-spat", default="master_gq_spat_info") # SPAT support
    parser.add_argument("--topic-control", default="gq_signal_control_data")
    parser.add_argument("--topic-vehicle-control", default="vehicle_control_plans")
    parser.add_argument("--group-id", default="", help="Kafka consumer consumer group id (empty to disable).")
    parser.add_argument("--subscribe-all", action="store_true", help="Subscribe all topics for logging.")
    parser.add_argument("--topic-regex", default="", help="Optional topic regex for logging (overrides topics).")
    parser.add_argument("--metrics-only", action="store_true", help="Compute headway and dist-to-next-TL only.")
    parser.add_argument("--poll-timeout-ms", type=int, default=500)
    parser.add_argument("--max-skew-s", type=float, default=2.0, help="Max allowed timestamp skew to fuse topics.")
    parser.add_argument(
        "--out-dir",
        default="",
        help="Base output directory (default: results/kafka/<timestamp>_<mode>/).",
    )
    parser.add_argument(
        "--log-jsonl",
        help="Optional jsonl path for raw Kafka logging (default: <out-dir>/raw.jsonl).",
    )
    parser.add_argument("--log-include-all", action="store_true", help="Do not filter any topics from raw log.")
    parser.add_argument(
        "--out-metrics-jsonl",
        help="Optional jsonl path for computed headway/dist metrics (default: <out-dir>/metrics.jsonl).",
    )
    parser.add_argument(
        "--reference-trajectory",
        default="config/bus_trajectory_generated.jsonl",
        help="Reference trajectory JSONL for GPS->distance matching.",
    )

    parser.add_argument("--config", default="real_vehicle_examples/controller_config.json", help="Path to controller_config.json")
    parser.add_argument("--net", default="", help="SUMO net file for map matching (Optional)")
    parser.add_argument(
        "--junction-map",
        default="config/junction_map.json",
        help=(
            "JSON file mapping external signal IDs to internal junction IDs. "
            "Supports legacy {'13': 'J15'} and rich entries like "
            "{'J15': {'aliases': ['13'], 'traffic_signal_ids': ['c3'], 'tl_index': 0}}."
        ),
    )
    parser.add_argument("--record-only", action="store_true", help="Run in data recording mode only (no control logic).")
    parser.add_argument("--station-positions", help="Optional JSON {station_id: global_distance}.")
    parser.add_argument("--out-plan", help="Optional path to dump latest internal plan JSON.")
    parser.add_argument("--out-metrics", help="Optional path to dump metrics report on exit.")
    parser.add_argument("--traffic-light-id", type=int, default=0, help="Signal phase id for control message.")
    parser.add_argument("--fixed-order", default="", help="Comma-separated Vehicle IDs defining fixed platoon order (Tail->Head).")
    parser.add_argument("--vehicle-ids", default="", help="Comma-separated vehicle IDs to include in control.")
    parser.add_argument("--max-vehicles", type=int, default=10, help="Maximum vehicles allowed in one control snapshot.")
    parser.add_argument("--station-config", default="config/station_config.json", help="Path to station GPS config JSON.")
    parser.add_argument(
        "--db-mode",
        choices=("none", "sqlite", "mysql"),
        default="mysql",
        help="Database recording backend for input/output logs.",
    )
    parser.add_argument("--sqlite-path", default="", help="SQLite path (default: <run-dir>/kafka_control.db).")
    parser.add_argument("--mysql-host", default=os.getenv("MYSQL_HOST", "127.0.0.1"))
    parser.add_argument("--mysql-user", default=os.getenv("MYSQL_USER", "root"))
    parser.add_argument("--mysql-password", default=os.getenv("MYSQL_PASSWORD", "133655"))
    parser.add_argument("--mysql-database", default=os.getenv("MYSQL_DATABASE", "traffic_control_db"))

    args = parser.parse_args()

    # --- Mode: Metrics Only (no control) ---
    if args.metrics_only:
        import gps

        run_dir = _init_run_dir(args.out_dir, mode="metrics")

        ref_path = str(args.reference_trajectory)
        if not os.path.isabs(ref_path):
            ref_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ref_path)
        reference_trajectory = gps.load_reference_trajectory(ref_path)
        if not reference_trajectory:
            print(f"[Warning] Failed to load reference trajectory from {ref_path}. Distance-to-TL will be None.")

        log_path = str(args.log_jsonl) if args.log_jsonl else os.path.join(run_dir, "raw.jsonl")
        metrics_path = str(args.out_metrics_jsonl) if args.out_metrics_jsonl else os.path.join(run_dir, "metrics.jsonl")
        print(f"系统启动（计算模式）。输出目录: {run_dir}")
        print(f"原始数据保存至: {log_path}")
        print(f"计算结果保存至: {metrics_path}")

        consumer = None
        while True:
            try:
                print(f"[kafka] Connecting to: {args.bootstrap}")
                consumer = KafkaConsumer(
                    bootstrap_servers=args.bootstrap,
                    auto_offset_reset="latest",
                    group_id=args.group_id if args.group_id else None,
                    value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                    request_timeout_ms=5000,
                )
                print("[kafka] Connected successfully.")
                break
            except Exception as e:
                print(f"[kafka] Connection failed: {e}. Retrying in 5s...")
                time.sleep(5)

        if args.subscribe_all:
            consumer.subscribe(pattern=".*")
        elif args.topic_regex.strip():
            consumer.subscribe(pattern=args.topic_regex.strip())
        else:
            consumer.subscribe([args.topic_participants])

        trajectory_history: Dict[str, List[Tuple[float, float, float]]] = {}
        min_sample_interval_s = 0.5

        def _write_metrics(record: Dict[str, Any]) -> None:
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[kafka] Listening to topics: {consumer.subscription()}")
        print("[kafka] Waiting for messages... (Ctrl+C to stop)")
        try:
            while True:
                records = consumer.poll(timeout_ms=int(args.poll_timeout_ms))
                for _tp, msgs in records.items():
                    for msg in msgs:
                        payload = msg.value
                        if _should_log_topic(msg.topic, args.log_include_all):
                            _write_to_log(log_path, msg.topic, payload)

                        if msg.topic != args.topic_participants:
                            continue
                        participants = _iter_participant_records(payload)
                        if not participants:
                            continue

                        # Deduplicate by veh_id (keep latest timestamp)
                        by_id: Dict[str, Tuple[Dict[str, Any], Optional[float]]] = {}
                        for v_data, group_ts in participants:
                            vid = str(v_data.get("id", "")).strip()
                            if not vid:
                                continue
                            ts = _extract_vehicle_time(v_data, group_ts)
                            prev = by_id.get(vid)
                            if prev is None or (ts is not None and (prev[1] is None or ts >= prev[1])):
                                by_id[vid] = (v_data, ts)

                        vehicles: List[Dict[str, Any]] = []
                        for vid, (v_data, v_ts) in by_id.items():
                            try:
                                lat = float(v_data.get("latitude"))
                                lon = float(v_data.get("longitude"))
                            except Exception:
                                continue

                            speed_raw = v_data.get("speed", 0.0)
                            try:
                                speed_kmh = float(speed_raw)
                            except Exception:
                                speed_kmh = 0.0
                            speed_mps = float(speed_kmh) / 3.6

                            dist_to_tl = None
                            global_dist = None
                            next_tl_id = None
                            if reference_trajectory:
                                match = gps.match_gps_to_trajectory(
                                    lat, lon, reference_trajectory, max_distance_m=3.0
                                )
                                if match:
                                    dist_to_tl, global_dist, next_tl_id = match

                            vehicles.append(
                                {
                                    "veh_id": vid,
                                    "lat": lat,
                                    "lon": lon,
                                    "speed_mps": speed_mps,
                                    "timestamp": v_ts,
                                    "next_tl_id": next_tl_id,
                                    "dist_to_next_tl_m": dist_to_tl,
                                    "global_distance_m": global_dist,
                                }
                            )

                            # Update trajectory history for headway
                            if v_ts is None:
                                v_ts = time.time()
                            hist = trajectory_history.setdefault(vid, [])
                            if not hist or (v_ts - hist[-1][2] >= min_sample_interval_s):
                                hist.append((lat, lon, float(v_ts)))

                        # Order by global distance (tail->head)
                        ordered = [v for v in vehicles if v.get("global_distance_m") is not None]
                        ordered.sort(key=lambda x: float(x["global_distance_m"]))
                        ordered_ids = [v["veh_id"] for v in ordered]

                        # Compute headways (rear -> front)
                        headways: Dict[str, float] = {}
                        for i in range(len(ordered) - 1):
                            rear = ordered[i]
                            front = ordered[i + 1]
                            rear_ts = rear.get("timestamp") or time.time()
                            h, updated_hist = gps.calculate_spacetime_headway(
                                float(rear["lat"]),
                                float(rear["lon"]),
                                float(rear_ts),
                                trajectory_history.get(str(front["veh_id"]), []),
                            )
                            if updated_hist is not None:
                                trajectory_history[str(front["veh_id"])] = updated_hist
                            if h is not None:
                                headways[str(rear["veh_id"])] = float(h)

                        record = {
                            "local_save_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                            "topic": msg.topic,
                            "vehicles": vehicles,
                            "ordered_ids": ordered_ids,
                            "headways_s": headways,
                        }
                        _write_metrics(record)

        except KeyboardInterrupt:
            print("[kafka] Metrics-only stopped by user.")
        finally:
            try:
                consumer.close()
            except Exception:
                pass
        _auto_plot_metrics(metrics_path)
        return 0

    # --- Mode: Record Only ---
    if args.record_only:
        run_dir = _init_run_dir(args.out_dir, mode="record")
        log_path = str(args.log_jsonl) if args.log_jsonl else os.path.join(run_dir, "raw.jsonl")
        print(f"启动纯录制模式。输出目录: {run_dir}")
        print(f"数据将保存至: {log_path}")
        consumer = None
        while True:
            try:
                print(f"[kafka] Connecting to: {args.bootstrap}")
                consumer = KafkaConsumer(
                    bootstrap_servers=args.bootstrap,
                    auto_offset_reset="latest",
                    group_id=args.group_id if args.group_id else None,
                    value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                    request_timeout_ms=5000,
                )
                print("[kafka] Connected successfully.")
                break
            except Exception as e:
                print(f"[kafka] Connection failed: {e}. Retrying in 5s...")
                time.sleep(5)

        if args.subscribe_all:
            consumer.subscribe(pattern=".*")
        elif args.topic_regex.strip():
            consumer.subscribe(pattern=args.topic_regex.strip())
        else:
            # Also record control topic if just listening
            consumer.subscribe([args.topic_participants, args.topic_signal, args.topic_control])

        print(f"[kafka] Listening to topics: {consumer.subscription()}")
        print("[kafka] Waiting for messages... (Ctrl+C to stop)")

        try:
            while True:
                records = consumer.poll(timeout_ms=int(args.poll_timeout_ms))
                for _tp, msgs in records.items():
                    for msg in msgs:
                        if _should_log_topic(msg.topic, args.log_include_all):
                            _write_to_log(log_path, msg.topic, msg.value)
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] stored msg from [{msg.topic}]")
        except KeyboardInterrupt:
            print("[kafka] Recording stopped by user.")
        finally:
            consumer.close()
        return 0

    # --- Mode: Control (Validate Args) ---
    if not all([args.config, args.junction_map]):
        parser.error("The following arguments are required unless --record-only is set: --config, --junction-map")
    
    # Optional net file
    net_file_path = str(args.net) if args.net else ""

    # Defer imports to avoid SUMO_HOME errors in record-only mode
    try:
        from hierarchical_controller import HierarchicalController
        from hierarchical_controller.kafka_adapter import KafkaAdapterConfig, KafkaStateAdapter, convert_plan_to_control_data
        from hierarchical_controller.real_vehicle_adapter import load_controller_config_json
        from metrics_collector import MetricsCollector
    except ImportError as e:
        print(f"Error importing control modules: {e}")
        print("Ensure SUMO_HOME is set and required packages are installed for control mode.")
        return 1

    cfg = load_controller_config_json(str(args.config))
    junction_map_raw = _load_json(str(args.junction_map)) or {}
    junction_lookup, junction_meta_by_id = _build_junction_context(junction_map_raw)
    canonical_junction_ids = sorted(junction_meta_by_id.keys())
    external_aliases = sorted(k for k, v in junction_lookup.items() if str(k).lower() != str(v).lower())
    configured_tls_indices = sum(
        1 for meta in junction_meta_by_id.values() if meta.get("tl_index") is not None
    )
    if canonical_junction_ids:
        print(
            f"[cfg] Loaded junction map: {len(canonical_junction_ids)} internal IDs, "
            f"{len(external_aliases)} external aliases, "
            f"{configured_tls_indices} TLS index hints."
        )
    else:
        print(f"[cfg][warn] Junction map is empty: {args.junction_map}")
    if canonical_junction_ids and not external_aliases:
        print(
            "[cfg][warn] Junction map only contains internal IDs. External signal IDs "
            "(for example c2 / 13) will not resolve until aliases are added."
        )

    fixed_order_list = [x.strip() for x in args.fixed_order.split(",") if x.strip()] if args.fixed_order else None
    explicit_vehicle_ids = [x.strip() for x in args.vehicle_ids.split(",") if x.strip()] if args.vehicle_ids else None
    if fixed_order_list and explicit_vehicle_ids:
        print("[warn] --fixed-order and --vehicle-ids are both set; --fixed-order takes precedence.")
    
    station_conf = _load_json(str(args.station_config)) or {}

    adapter_cfg = KafkaAdapterConfig(
        net_file=str(args.net),
        junction_map=dict(junction_lookup),
        route_length=float(getattr(cfg, "route_length", 0.0) or 0.0),
        use_negative_dist_as_global=True,
        fixed_vehicle_order=fixed_order_list,
        order_by_id=False,
        station_gps=station_conf,
    )
    adapter = KafkaStateAdapter(cfg, adapter_cfg)
    controller = HierarchicalController()

    collector = MetricsCollector(expected_headway=float(cfg.H_target))
    station_positions = _load_json(args.station_positions) if args.station_positions else None
    if isinstance(station_positions, dict) and station_positions:
        collector.set_station_positions(station_positions, float(getattr(cfg, "route_length", 0.0) or 0.0))

    group_id = args.group_id.strip()
    consumer = KafkaConsumer(
        bootstrap_servers=args.bootstrap,
        auto_offset_reset="latest",
        group_id=group_id if group_id else None,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    if args.subscribe_all:
        consumer.subscribe(pattern=".*")
    elif args.topic_regex.strip():
        consumer.subscribe(pattern=args.topic_regex.strip())
    else:
        consumer.subscribe([args.topic_participants, args.topic_signal, args.topic_spat])
    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
    )

    latest_participants: Optional[Dict[str, Any]] = None
    latest_signal: Optional[Dict[str, Any]] = None
    latest_signals_by_junction: Dict[str, Dict[str, Any]] = {}
    latest_participants_ts: Optional[float] = None
    latest_signal_ts: Optional[float] = None
    latest_participants_seq: int = 0
    last_processed_participants_seq: int = -1

    # --- GPS Integration Setup ---
    import gps
    
    # Load reference trajectory for GPS matching
    ref_traj_path = str(args.reference_trajectory)
    if not os.path.isabs(ref_traj_path):
        ref_traj_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ref_traj_path)
    reference_trajectory = gps.load_reference_trajectory(ref_traj_path)
    if not reference_trajectory:
        print(f"[Warning] Failed to load reference trajectory from {ref_traj_path}. GPS matching will be disabled.")
    
    # Map of latest raw GPS positions by veh_id (updated per tick).
    latest_latlon: Dict[str, Tuple[float, float]] = {}

    run_dir = _init_run_dir(args.out_dir, mode="control")
    log_path = str(args.log_jsonl) if args.log_jsonl else os.path.join(run_dir, "raw.jsonl")
    result_log_path = os.path.join(run_dir, "result.jsonl")
    print(f"系统启动。输出目录: {run_dir}")
    print(f"原始数据保存至: {log_path}")
    print(f"控制指令结果将保存至: {result_log_path}")
    
    # Init database recorder (input/output persistence for Kafka control mode).
    recorder = _init_db_recorder(args, run_dir)

    print("[kafka] waiting for messages...")
    last_waiting_log_s = 0.0
    last_trim_log_s = 0.0
    prev_plan = None
    warned_unresolved_signal_ids: set[str] = set()
    try:


        while True:
            records = consumer.poll(timeout_ms=int(args.poll_timeout_ms))
            for _tp, msgs in records.items():
                for msg in msgs:
                    payload = msg.value
                    if _should_log_topic(msg.topic, args.log_include_all):
                        _write_to_log(log_path, msg.topic, payload)
                        # Record to DB
                        recorder.record(msg.topic, payload)
                    
                    if msg.topic == args.topic_participants:
                        latest_participants = payload
                        latest_participants_ts = _get_message_time(payload)
                        latest_participants_seq += 1
                        if isinstance(payload, dict):
                            veh_id = payload.get("id") or payload.get("veh_id")
                            if veh_id is not None:
                                print(f"已记录车辆轨迹 [ID: {veh_id}]")

                    elif msg.topic in (args.topic_spat, args.topic_signal):
                        latest_signal = payload
                        latest_signal_ts = _get_message_time(payload)
                        for cache_entry in _extract_signal_cache_entries(
                            payload,
                            source_topic=str(msg.topic),
                            junction_lookup=junction_lookup,
                            junction_meta_by_id=junction_meta_by_id,
                        ):
                            junction_id = str(cache_entry.get("junction_id"))
                            latest_signals_by_junction[junction_id] = _merge_signal_cache_entry(
                                latest_signals_by_junction.get(junction_id),
                                cache_entry,
                            )
                        if isinstance(payload, dict):
                            signal_label = _format_signal_log_label(payload, junction_lookup)
                            print(f"已记录信号数据 [topic={msg.topic}, 路口: {signal_label}]")
                            raw_signal_id = _extract_signal_id(payload)
                            resolved_signal_id = _resolve_junction_id(raw_signal_id, junction_lookup)
                            if raw_signal_id and resolved_signal_id is None and raw_signal_id not in warned_unresolved_signal_ids:
                                print(
                                    f"[warn] Signal ID '{raw_signal_id}' is not mapped in {args.junction_map}. "
                                    "Map matching to internal J* junctions may be degraded."
                                )
                                warned_unresolved_signal_ids.add(raw_signal_id)

            if latest_participants is None:
                now_s = time.time()
                if now_s - last_waiting_log_s > 5.0:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for initial vehicle data (topic={args.topic_participants})...")
                    last_waiting_log_s = now_s
                continue

            # Avoid duplicate control output for the same participant frame.
            if latest_participants_seq == last_processed_participants_seq:
                continue
            
            # --- Fallback: Load signal from file if missing from Kafka ---
            if latest_signal is None:
                # Try file fallback and always use the latest valid line.
                if os.path.exists("signal.jsonl"):
                    try:
                        latest_signal_from_file = None
                        with open("signal.jsonl", "r", encoding="utf-8") as f:
                            for line in f:
                                line = str(line).strip()
                                if not line:
                                    continue
                                rec = json.loads(line)
                                if "data" in rec:
                                    latest_signal_from_file = rec["data"]
                        if latest_signal_from_file is not None:
                            latest_signal = latest_signal_from_file
                            # Override timestamp to match vehicle time to avoid skew rejection
                            latest_signal["timestamp"] = (
                                latest_participants_ts * 1000.0 if latest_participants_ts else time.time() * 1000.0
                            )
                            latest_signal_ts = latest_participants_ts
                            for cache_entry in _extract_signal_cache_entries(
                                latest_signal,
                                source_topic="signal.jsonl",
                                junction_lookup=junction_lookup,
                                junction_meta_by_id=junction_meta_by_id,
                            ):
                                junction_id = str(cache_entry.get("junction_id"))
                                latest_signals_by_junction[junction_id] = _merge_signal_cache_entry(
                                    latest_signals_by_junction.get(junction_id),
                                    cache_entry,
                                )
                    except Exception:
                        pass
                
                if latest_signal is None:
                    now_s = time.time()
                    if now_s - last_waiting_log_s > 5.0:
                        print(
                            f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for signal data "
                            f"(Kafka topic={args.topic_spat}/{args.topic_signal} or signal.jsonl)..."
                        )
                        last_waiting_log_s = now_s
                    continue



            if latest_participants_ts is not None and latest_signal_ts is not None:
                skew = abs(float(latest_participants_ts) - float(latest_signal_ts))
                if skew > float(args.max_skew_s):
                    print(f"[WARN] Timestamp skew too large: {skew:.3f}s > {args.max_skew_s}s. Skipping.")
                    last_processed_participants_seq = latest_participants_seq
                    continue


            try:
                snapshot = adapter.parse_messages(latest_participants, latest_signal)
            except Exception as e:
                print(f"[warn] Failed to parse Kafka messages into snapshot: {e}")
                last_processed_participants_seq = latest_participants_seq
                continue

            # --- GPS / LatLon Integration (Fixed Order, Distance-Based Headway) ---
            raw_veh_map: Dict[str, Any] = {}
            if latest_participants:
                traj_list = latest_participants.get("participantTrajectories", [])
                if isinstance(traj_list, list):
                    for group in traj_list:
                        for v_raw in group.get("value", []):
                            vid = str(v_raw.get("id"))
                            raw_veh_map[vid] = v_raw

            latest_latlon.clear()
            for vid, v_raw in raw_veh_map.items():
                try:
                    lat = float(v_raw.get("latitude"))
                    lon = float(v_raw.get("longitude"))
                except Exception:
                    continue
                latest_latlon[str(vid)] = (lat, lon)

            # Overlay GPS-based distances and per-TLS signal context using the reference trajectory.
            if reference_trajectory and raw_veh_map:
                for v in snapshot.vehicles:
                    raw = raw_veh_map.get(str(v.veh_id))
                    if raw and "latitude" in raw and "longitude" in raw:
                        match = _match_vehicle_to_reference_context(
                            float(raw["latitude"]),
                            float(raw["longitude"]),
                            reference_trajectory,
                            max_distance_m=3.0,
                        )
                        if match:
                            dist_stop = float(match.get("distance_to_stopline", v.dist_to_stopline))
                            dist_global = float(match.get("global_distance", v.global_distance))
                            v.dist_to_stopline = dist_stop
                            v.global_distance = dist_global
                            v.control_ref_dist = float(dist_stop)
                            v.signal_ref_dist = float(dist_stop)

                            upcoming_tls: List[Dict[str, object]] = []
                            for tls_info in list(match.get("upcoming_tls") or []):
                                raw_tl_id = _normalize_signal_id(tls_info.get("raw_tl_id"))
                                if not raw_tl_id:
                                    continue
                                canonical_tl_id = _resolve_junction_id(raw_tl_id, junction_lookup) or raw_tl_id
                                tl_meta = dict(junction_meta_by_id.get(str(canonical_tl_id)) or {})
                                signal_ctx = dict(latest_signals_by_junction.get(str(canonical_tl_id)) or {})
                                green_segments = _merge_green_segments(signal_ctx.get("green_segments_abs") or [])
                                remaining_val = signal_ctx.get("remaining")
                                tl_index = signal_ctx.get("tl_index")
                                if tl_index is None:
                                    tl_index = tl_meta.get("tl_index")
                                conn_state = signal_ctx.get("conn_state") or tl_meta.get("conn_state_hint")
                                upcoming_tls.append(
                                    {
                                        "tl_id": str(canonical_tl_id),
                                        "tl_index": int(tl_index) if tl_index is not None else None,
                                        "tl_dist": float(tls_info.get("tl_dist") or 0.0),
                                        "conn_state": str(conn_state) if conn_state is not None else None,
                                        "remaining": (
                                            float(remaining_val) if remaining_val is not None else None
                                        ),
                                        "green_segments_abs": list(green_segments),
                                    }
                                )

                            if upcoming_tls:
                                first_tl = upcoming_tls[0]
                                v.next_tl_id = str(first_tl.get("tl_id")) if first_tl.get("tl_id") is not None else None
                                v.next_tl_index = (
                                    int(first_tl.get("tl_index")) if first_tl.get("tl_index") is not None else None
                                )
                                v.next_tl_dist = (
                                    float(first_tl.get("tl_dist")) if first_tl.get("tl_dist") is not None else None
                                )
                                v.next_tl_conn_state = (
                                    str(first_tl.get("conn_state")) if first_tl.get("conn_state") is not None else None
                                )
                                v.next_tl_remaining = (
                                    float(first_tl.get("remaining")) if first_tl.get("remaining") is not None else None
                                )
                                first_segments = first_tl.get("green_segments_abs") or []
                                v.next_tl_green_segments_abs = list(first_segments) if first_segments else None
                                v.upcoming_tls = upcoming_tls
                                v.signal_ref_dist = float(v.next_tl_dist) if v.next_tl_dist is not None else float(dist_stop)
                                tl_meta = dict(junction_meta_by_id.get(str(v.next_tl_id)) or {})
                                signal_ctx = dict(latest_signals_by_junction.get(str(v.next_tl_id)) or {})
                                locked_keep = signal_ctx.get("signal_locked_keep")
                                if locked_keep is None:
                                    locked_keep = tl_meta.get("signal_locked_keep")
                                if locked_keep is not None:
                                    v.signal_locked_keep = bool(locked_keep)
                            else:
                                next_tl_id = _normalize_signal_id(match.get("next_tl_id"))
                                v.next_tl_id = next_tl_id
                                v.next_tl_index = None
                                v.next_tl_dist = float(dist_stop)
                                v.next_tl_conn_state = None
                                v.next_tl_remaining = None
                                v.next_tl_green_segments_abs = None
                                v.upcoming_tls = None

            # Optional vehicle filtering before ordering/control.
            if fixed_order_list:
                fixed_set = set(str(x) for x in fixed_order_list)
                snapshot.vehicles = [v for v in snapshot.vehicles if str(v.veh_id) in fixed_set]
            elif explicit_vehicle_ids:
                selected_set = set(str(x) for x in explicit_vehicle_ids)
                snapshot.vehicles = [v for v in snapshot.vehicles if str(v.veh_id) in selected_set]

            if not snapshot.vehicles:
                print("[warn] No controllable vehicles after filtering; skip current participant frame.")
                last_processed_participants_seq = latest_participants_seq
                continue

            max_vehicles = max(1, int(args.max_vehicles))
            if len(snapshot.vehicles) > max_vehicles:
                now_s = time.time()
                if now_s - last_trim_log_s > 5.0:
                    print(
                        f"[warn] Vehicle count {len(snapshot.vehicles)} > max {max_vehicles}; trimming to the closest {max_vehicles}."
                    )
                    last_trim_log_s = now_s
                snapshot.vehicles = sorted(
                    snapshot.vehicles,
                    key=lambda v: float(getattr(v, "dist_to_stopline", 0.0)),
                )[:max_vehicles]

            # Rebuild ordering (tail->head) before computing headways and running controller.
            use_global_dist = False
            if fixed_order_list:
                order_map = {str(vid): idx for idx, vid in enumerate(fixed_order_list)}
                snapshot.vehicles = sorted(
                    snapshot.vehicles,
                    key=lambda v: int(order_map.get(str(v.veh_id), 10**9)),
                )
            elif explicit_vehicle_ids:
                order_map = {str(vid): idx for idx, vid in enumerate(explicit_vehicle_ids)}
                snapshot.vehicles = sorted(
                    snapshot.vehicles,
                    key=lambda v: int(order_map.get(str(v.veh_id), 10**9)),
                )
            else:
                gd_vals = [float(getattr(v, "global_distance", 0.0)) for v in snapshot.vehicles]
                use_global_dist = bool(gd_vals and (max(gd_vals) - min(gd_vals) > 1.0))
                if use_global_dist:
                    snapshot.vehicles = sorted(snapshot.vehicles, key=lambda v: float(getattr(v, "global_distance", 0.0)))
                else:
                    snapshot.vehicles = sorted(
                        snapshot.vehicles,
                        key=lambda v: float(getattr(v, "dist_to_stopline", 0.0)),
                        reverse=True,
                    )

            for idx, v in enumerate(snapshot.vehicles):
                v.order_index = idx
                if idx < len(snapshot.vehicles) - 1:
                    v_front = snapshot.vehicles[idx + 1]
                    if use_global_dist:
                        gap = float(getattr(v_front, "global_distance", 0.0)) - float(
                            getattr(v, "global_distance", 0.0)
                        )
                    else:
                        gap = float(v.dist_to_stopline) - float(v_front.dist_to_stopline)
                    v.front_gap = max(0.0, float(gap))
                    v.front_rel_speed = float(v_front.speed) - float(v.speed)
                else:
                    v.front_gap = None
                    v.front_rel_speed = None

            # Use v_nom from cruise speed if available.
            v_nom = float(getattr(cfg, "v_cruise", 0.0) or 0.0)
            if v_nom <= 0.0:
                v_nom = float(getattr(cfg, "v_max", 1.0) or 1.0)

            # Original compute for fallback/logging
            gaps_for_control = _compute_headways(snapshot=snapshot, collector=collector, v_nom=v_nom)

            # Predicted headway from adjacent bus distance (lat/lon) using fixed order
            gaps_dist: Dict[str, float] = {}
            ordered = list(snapshot.vehicles)
            for i in range(len(ordered) - 1):
                rear = ordered[i]
                front = ordered[i + 1]
                rear_pos = latest_latlon.get(str(rear.veh_id))
                front_pos = latest_latlon.get(str(front.veh_id))
                if rear_pos is None or front_pos is None:
                    continue
                gap_m = _haversine_m(rear_pos[0], rear_pos[1], front_pos[0], front_pos[1])
                headway_pred = float(gap_m) / max(1.0, float(v_nom))
                gaps_dist[str(rear.veh_id)] = float(headway_pred)

            for vid, h in gaps_dist.items():
                gaps_for_control[vid] = h
                
            snapshot.global_spacetime_gaps = gaps_for_control if gaps_for_control else None

            print(f"[{datetime.now().strftime('%H:%M:%S')}] [ALG] Running controller.step_fleet...")
            try:
                plan = controller.step_fleet(snapshot, prev_plan=prev_plan)
            except Exception as e:
                print(f"[warn] Controller step failed: {e}")
                last_processed_participants_seq = latest_participants_seq
                continue
            prev_plan = plan  # Update state for next tick
            last_processed_participants_seq = latest_participants_seq
            # Cost print removed per user request



            vehicle_control_msg = _plan_to_vehicle_control_payload(plan)
            # Log output to file
            _write_to_log(result_log_path, args.topic_vehicle_control, vehicle_control_msg)
            recorder.record(args.topic_vehicle_control, vehicle_control_msg)
            
            producer.send(args.topic_vehicle_control, value=vehicle_control_msg)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [CMD] Vehicle control commands sent for {len(plan.per_vehicle)} vehicles.")

            # Signal control output (optional, based on plan.signal_action)
            control_msg = convert_plan_to_control_data(plan, traffic_light_id=int(args.traffic_light_id))
            # Log output to file
            _write_to_log(result_log_path, args.topic_control, control_msg)
            recorder.record(args.topic_control, control_msg)
            
            producer.send(args.topic_control, value=control_msg)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [CMD] Signal control commands sent.")
            producer.flush()
            try:
                print(
                    f"指令已下发并存档: 调整路口 {control_msg.get('intersectionId')} "
                    f"时长 {control_msg.get('controlTime')}s"
                )
            except Exception:
                pass

            if args.out_plan:
                with open(str(args.out_plan), "w", encoding="utf-8") as f:
                    json.dump(asdict(plan), f, indent=2, ensure_ascii=False)

    except KeyboardInterrupt:
        print("[kafka] interrupted by user")
    finally:
        try:
            if args.out_metrics:
                collector.export_to_json(str(args.out_metrics))
        except Exception:
            pass
        try:
            if 'recorder' in locals():
                recorder.close()
        except Exception:
            pass
        try:
            consumer.close()
        except Exception:
            pass
        try:
            producer.close()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
