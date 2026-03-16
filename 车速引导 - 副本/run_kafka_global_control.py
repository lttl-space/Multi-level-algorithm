from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

try:
    from kafka import KafkaConsumer, KafkaProducer
except Exception:  # pragma: no cover - runtime import
    KafkaConsumer = None  # type: ignore[assignment]
    KafkaProducer = None  # type: ignore[assignment]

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


def _plan_to_vehicle_control_payload(
    plan: Any,
    snapshot: Optional[Any] = None,
    participants_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    current_speed_by_id: Dict[str, float] = {}
    for vehicle in list(getattr(snapshot, "vehicles", []) or []):
        try:
            current_speed_by_id[str(getattr(vehicle, "veh_id"))] = max(
                0.0, float(getattr(vehicle, "speed", 0.0) or 0.0)
            )
        except Exception:
            continue

    per_vehicle = []
    for vp in list(getattr(plan, "per_vehicle", []) or []):
        veh_id = str(getattr(vp, "veh_id"))
        target_speed = float(getattr(vp, "target_speed"))
        extra_dwell_cmd = float(getattr(vp, "extra_dwell_cmd"))
        current_speed = float(current_speed_by_id.get(veh_id, target_speed))
        accel_mag = abs(float(getattr(vp, "target_accel", 0.0) or 0.0))
        delta_v = abs(float(target_speed) - float(current_speed))
        acc_time = float(delta_v / accel_mag) if accel_mag > 1e-6 and delta_v > 1e-6 else 0.0
        per_vehicle.append(
            {
                "veh_id": veh_id,
                "Acc_time": float(acc_time),
                "target_speed": float(target_speed),
                "extra_dwell_cmd": float(extra_dwell_cmd),
            }
        )
    return {
        "timestamp": float(_extract_control_timestamp_ms(participants_payload)),
        "per_vehicle": per_vehicle,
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


def _extract_control_timestamp_ms(payload: Optional[Dict[str, Any]]) -> float:
    def _as_ms(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            ts = float(value)
        except Exception:
            return None
        if ts <= 0:
            return None
        if ts < 1e12:
            ts *= 1000.0
        return float(ts)

    if not isinstance(payload, dict):
        return float(time.time() * 1000.0)

    for key in ("timestamp", "ts", "time"):
        ts = _as_ms(payload.get(key))
        if ts is not None:
            return ts

    header = payload.get("header")
    if isinstance(header, dict):
        ts = _as_ms(header.get("timestamp"))
        if ts is not None:
            return ts

    trajectories = payload.get("participantTrajectories", [])
    if isinstance(trajectories, list):
        group_candidates: List[float] = []
        vehicle_candidates: List[float] = []
        for group in trajectories:
            if not isinstance(group, dict):
                continue
            group_ts = _as_ms(group.get("timestamp"))
            if group_ts is not None:
                group_candidates.append(group_ts)
            values = group.get("value", [])
            if not isinstance(values, list):
                continue
            for v_data in values:
                if not isinstance(v_data, dict):
                    continue
                for key in ("timestamp", "globalTimeStamp", "ts", "time"):
                    raw_ts = _as_ms(v_data.get(key))
                    if raw_ts is not None:
                        vehicle_candidates.append(raw_ts)
                        break
        if group_candidates:
            return float(max(group_candidates))
        if vehicle_candidates:
            return float(max(vehicle_candidates))

    return float(time.time() * 1000.0)


@dataclass(frozen=True)
class _InputMessage:
    topic: str
    value: Dict[str, Any]


def _extract_participants_message_time(payload: Any) -> Optional[float]:
    if not isinstance(payload, dict):
        return None

    top_level = _get_message_time(payload)
    if top_level is not None:
        return float(top_level)

    group_candidates: List[float] = []
    vehicle_candidates: List[float] = []
    for v_data, group_ts in _iter_participant_records(payload):
        if group_ts is not None:
            group_candidates.append(float(group_ts))
        v_ts = _extract_vehicle_time(v_data, group_ts)
        if v_ts is not None:
            vehicle_candidates.append(float(v_ts))

    if group_candidates:
        return float(max(group_candidates))
    if vehicle_candidates:
        return float(max(vehicle_candidates))
    return None


def _extract_message_time_by_topic(topic: str, payload: Any) -> Optional[float]:
    topic_text = str(topic or "")
    if topic_text == "gq_participants_data":
        return _extract_participants_message_time(payload)
    return _get_message_time(payload) if isinstance(payload, dict) else None


def _parse_local_save_time(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        dt = datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S.%f")
    except Exception:
        return None
    return float(dt.timestamp())


def _unwrap_topic_payload(default_topic: str, raw_obj: Any) -> Tuple[str, Any, Optional[float]]:
    if isinstance(raw_obj, dict) and "topic" in raw_obj and "data" in raw_obj:
        wrapped_topic = str(raw_obj.get("topic") or default_topic)
        payload = raw_obj.get("data")
        local_ts = _parse_local_save_time(raw_obj.get("local_save_time"))
        return wrapped_topic, payload, local_ts
    return str(default_topic), raw_obj, None


def _load_offline_messages(topic_dir: str, allowed_topics: Set[str]) -> List[_InputMessage]:
    if not os.path.isdir(topic_dir):
        raise FileNotFoundError(f"offline topic dir not found: {topic_dir}")

    items: List[Tuple[float, int, str, Dict[str, Any]]] = []
    seq = 0
    for name in sorted(os.listdir(topic_dir)):
        path = os.path.join(topic_dir, name)
        if not os.path.isfile(path):
            continue
        stem, ext = os.path.splitext(name)
        if ext.lower() not in {".txt", ".jsonl"}:
            continue
        default_topic = str(stem)
        with open(path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = str(raw_line).strip()
                if not line:
                    continue
                try:
                    raw_obj = json.loads(line)
                except Exception:
                    continue
                topic, payload, local_ts = _unwrap_topic_payload(default_topic, raw_obj)
                if allowed_topics and topic not in allowed_topics:
                    continue
                if not isinstance(payload, dict):
                    continue
                ts = _extract_message_time_by_topic(topic, payload)
                if ts is None:
                    ts = local_ts
                if ts is None:
                    ts = 1e30
                items.append((float(ts), seq, str(topic), payload))
                seq += 1

    items.sort(key=lambda item: (float(item[0]), int(item[1])))
    return [_InputMessage(topic=topic, value=value) for _ts, _seq, topic, value in items]


def _iter_message_batches(
    *,
    consumer: Optional[KafkaConsumer],
    offline_messages: Optional[List[_InputMessage]],
    poll_timeout_ms: int,
) -> Iterator[List[_InputMessage]]:
    if offline_messages is not None:
        for msg in offline_messages:
            yield [msg]
        return

    if consumer is None:
        return

    while True:
        records = consumer.poll(timeout_ms=int(poll_timeout_ms))
        batch: List[_InputMessage] = []
        for _tp, msgs in records.items():
            for msg in msgs:
                batch.append(_InputMessage(topic=str(msg.topic), value=msg.value))
        yield batch


def _extract_config_vehicle_ids(payload: Any) -> List[str]:
    if not isinstance(payload, dict):
        return []
    params = payload.get("params")
    if not isinstance(params, dict):
        return []
    values = params.get("useVehicles")
    if not isinstance(values, list):
        return []
    out: List[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in out:
            out.append(text)
    return out


def _extract_object_status(payload: Any) -> Tuple[Optional[str], Optional[float], Optional[str]]:
    if not isinstance(payload, dict):
        return None, None, None
    agent_status = payload.get("agentStatus")
    if not isinstance(agent_status, dict):
        return None, _extract_message_time_by_topic("gq_object_status_data", payload), None
    veh_id = str(agent_status.get("id") or "").strip() or None
    device_status = str(agent_status.get("deviceStatus") or "").strip().upper() or None
    ts = _extract_message_time_by_topic("gq_object_status_data", payload)
    return veh_id, ts, device_status


def _is_vehicle_online(device_status: Optional[str]) -> Optional[bool]:
    if device_status is None:
        return None
    status = str(device_status).strip().upper()
    if not status:
        return None
    if status in {"ONLINE", "READY", "ACTIVE", "RUNNING"}:
        return True
    if status in {"OFFLINE", "DISCONNECTED", "ERROR", "FAULT"}:
        return False
    return None


def _resolve_selected_vehicle_ids(
    *,
    fixed_order_list: Optional[List[str]],
    explicit_vehicle_ids: Optional[List[str]],
    config_vehicle_ids: Optional[List[str]],
) -> Optional[List[str]]:
    if fixed_order_list:
        return [str(x) for x in fixed_order_list]
    if explicit_vehicle_ids:
        return [str(x) for x in explicit_vehicle_ids]
    if config_vehicle_ids:
        return [str(x) for x in config_vehicle_ids]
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
                "control_intersection_id": None,
                "traffic_light_id": None,
                "traffic_light_id_keep": None,
                "traffic_light_id_extend": None,
                "traffic_light_id_callback": None,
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

            for control_key in ("control_intersection_id", "output_intersection_id", "signal_control_id"):
                control_intersection_id = _normalize_signal_id(raw_value.get(control_key))
                if control_intersection_id:
                    meta["control_intersection_id"] = control_intersection_id
                    break

            for tl_key in ("traffic_light_id", "phase_id"):
                traffic_light_id = _coerce_int(raw_value.get(tl_key))
                if traffic_light_id is not None:
                    meta["traffic_light_id"] = traffic_light_id
                    break
            for tl_key in ("traffic_light_id_keep", "phase_id_keep"):
                traffic_light_id = _coerce_int(raw_value.get(tl_key))
                if traffic_light_id is not None:
                    meta["traffic_light_id_keep"] = traffic_light_id
                    break
            for tl_key in ("traffic_light_id_extend", "phase_id_extend"):
                traffic_light_id = _coerce_int(raw_value.get(tl_key))
                if traffic_light_id is not None:
                    meta["traffic_light_id_extend"] = traffic_light_id
                    break
            for tl_key in ("traffic_light_id_callback", "phase_id_callback"):
                traffic_light_id = _coerce_int(raw_value.get(tl_key))
                if traffic_light_id is not None:
                    meta["traffic_light_id_callback"] = traffic_light_id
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


def _extract_spat_current_phase_id(intersection_payload: Dict[str, Any]) -> Optional[int]:
    if not isinstance(intersection_payload, dict):
        return None
    phases = intersection_payload.get("phases", [])
    if not isinstance(phases, list):
        return None

    active_candidates: List[Tuple[int, int, float, float]] = []
    light_priority = {
        5: 0,  # green
        6: 0,
        7: 1,  # yellow
        8: 1,
        3: 2,  # red
        4: 2,
    }
    for phase in phases:
        if not isinstance(phase, dict):
            continue
        phase_id = _coerce_int(phase.get("id"))
        if phase_id is None:
            continue
        phase_states = phase.get("phaseStates", [])
        if not isinstance(phase_states, list):
            continue
        for state in phase_states:
            if not isinstance(state, dict):
                continue
            counting = state.get("timing", {}).get("counting", {})
            if not isinstance(counting, dict):
                continue
            start_s = _coerce_float(counting.get("startTime"), scale=0.1)
            end_s = _coerce_float(counting.get("likelyEndTime"), scale=0.1)
            if start_s is None or end_s is None:
                continue
            if float(start_s) - 1e-9 <= 0.0 <= float(end_s) + 1e-9:
                light = int(_coerce_int(state.get("light")) or -1)
                active_candidates.append(
                    (
                        int(light_priority.get(light, 99)),
                        int(phase_id),
                        float(start_s),
                        float(end_s),
                    )
                )
    if not active_candidates:
        return None
    active_candidates.sort(key=lambda item: (item[0], item[2], item[1]))
    return int(active_candidates[0][1])


def _merge_signal_cache_entry(
    previous: Optional[Dict[str, Any]],
    incoming: Dict[str, Any],
) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(previous or {})
    for key in (
        "junction_id",
        "tl_index",
        "current_phase_id",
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
            current_phase_id = _extract_spat_current_phase_id(item)
            conn_state, remaining = _derive_conn_state_from_segments(float(t_now), green_segments)
            entries.append(
                {
                    "junction_id": str(junction_id),
                    "raw_signal_id": str(raw_signal_id),
                    "raw_ids": [str(raw_signal_id)],
                    "timestamp": float(t_now),
                    "green_segments_abs": list(green_segments),
                    "remaining": remaining,
                    "current_phase_id": int(current_phase_id) if current_phase_id is not None else None,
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
            "current_phase_id": _coerce_int(payload.get("phasePosition")),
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


def _resolve_signal_output_meta(
    plan: Any,
    junction_meta_by_id: Dict[str, Dict[str, Any]],
    latest_signals_by_junction: Dict[str, Dict[str, Any]],
    fallback_traffic_light_id: int,
) -> Tuple[str, int]:
    action = str(getattr(getattr(plan, "signal_action", None), "action", "") or "").upper()
    canonical_id = str(getattr(plan, "intersection_id", "") or "")
    return _resolve_signal_output_meta_for_tl(
        canonical_id,
        action=action,
        junction_meta_by_id=junction_meta_by_id,
        latest_signals_by_junction=latest_signals_by_junction,
        fallback_traffic_light_id=fallback_traffic_light_id,
    )


def _resolve_signal_output_meta_for_tl(
    canonical_id: str,
    *,
    action: str,
    junction_meta_by_id: Dict[str, Dict[str, Any]],
    latest_signals_by_junction: Dict[str, Dict[str, Any]],
    fallback_traffic_light_id: int,
) -> Tuple[str, int]:
    meta = dict(junction_meta_by_id.get(canonical_id) or {})
    signal_ctx = dict(latest_signals_by_junction.get(canonical_id) or {})
    
    # Try to resolve output_intersection_id from multiple sources
    output_intersection_id = (
        _normalize_signal_id(meta.get("control_intersection_id"))
        or _normalize_signal_id((meta.get("traffic_signal_ids") or [None])[0])
        or _normalize_signal_id((meta.get("external_ids") or [None])[0])
    )
    
    # If still None, use canonical_id but warn if it looks invalid
    if output_intersection_id is None:
        if canonical_id and canonical_id != "None":
            output_intersection_id = canonical_id
        else:
            # Log warning and use fallback
            print(f"[WARNING] 路口 ID 映射失败：canonical_id='{canonical_id}', 元数据中未找到有效 ID。使用 fallback: '{fallback_traffic_light_id}'")
            output_intersection_id = str(fallback_traffic_light_id)
    
    dynamic_phase_id = _coerce_int(signal_ctx.get("current_phase_id"))

    if dynamic_phase_id is not None:
        traffic_light_id = int(dynamic_phase_id)
    elif action == "GREEN_EXTEND" and meta.get("traffic_light_id_extend") is not None:
        traffic_light_id = int(meta["traffic_light_id_extend"])
    elif action == "GREEN_CALLBACK" and meta.get("traffic_light_id_callback") is not None:
        traffic_light_id = int(meta["traffic_light_id_callback"])
    elif action == "KEEP" and meta.get("traffic_light_id_keep") is not None:
        traffic_light_id = int(meta["traffic_light_id_keep"])
    elif meta.get("traffic_light_id") is not None:
        traffic_light_id = int(meta["traffic_light_id"])
    elif action == "GREEN_EXTEND":
        traffic_light_id = 1
    elif action == "GREEN_CALLBACK":
        traffic_light_id = 2
    else:
        traffic_light_id = int(fallback_traffic_light_id)

    return str(output_intersection_id), int(traffic_light_id)


def _normalize_geo_coord(value: Any, *, is_lat: bool) -> Optional[float]:
    if value is None:
        return None
    try:
        num = float(value)
    except Exception:
        return None
    if abs(num) > 1000.0:
        num = num / 1e7
    limit = 90.0 if is_lat else 180.0
    if abs(num) > limit:
        return None
    return float(num)


def _collect_geo_points_from_scene_event(payload: Dict[str, Any], rte: Dict[str, Any]) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []

    def _append_point(lat_raw: Any, lon_raw: Any) -> None:
        lat = _normalize_geo_coord(lat_raw, is_lat=True)
        lon = _normalize_geo_coord(lon_raw, is_lat=False)
        if lat is None or lon is None:
            return
        points.append((float(lat), float(lon)))

    event_pos = rte.get("eventPosition")
    if isinstance(event_pos, dict):
        _append_point(event_pos.get("lat"), event_pos.get("lon"))

    ref_pos = payload.get("refPos")
    if isinstance(ref_pos, dict):
        _append_point(ref_pos.get("lat"), ref_pos.get("lon"))

    for path_info in list(rte.get("referencePaths") or []):
        if not isinstance(path_info, dict):
            continue
        for item in list(path_info.get("activePath") or []):
            if isinstance(item, dict):
                _append_point(item.get("lat"), item.get("lon"))
            elif isinstance(item, list) and len(item) >= 2:
                _append_point(item[1], item[0])
    return points


def _collect_geo_points_from_static_event(rte: Dict[str, Any]) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []

    def _append_point(lat_raw: Any, lon_raw: Any) -> None:
        lat = _normalize_geo_coord(lat_raw, is_lat=True)
        lon = _normalize_geo_coord(lon_raw, is_lat=False)
        if lat is None or lon is None:
            return
        points.append((float(lat), float(lon)))

    _append_point(rte.get("latitude"), rte.get("longitude"))
    for point in list(rte.get("pointList") or []):
        if isinstance(point, dict):
            _append_point(point.get("latitude"), point.get("longitude"))
    for point in list(rte.get("alertPath") or []):
        if isinstance(point, list) and len(point) >= 2:
            _append_point(point[1], point[0])
        elif isinstance(point, dict):
            _append_point(point.get("latitude"), point.get("longitude"))
    return points


def _project_event_points(
    points: Iterable[Tuple[float, float]],
    *,
    reference_trajectory: List[Any],
    junction_lookup: Dict[str, str],
    radius_m: float = 0.0,
    max_distance_m: float = 80.0,
) -> Optional[Dict[str, Any]]:
    matched: List[Tuple[float, str]] = []
    for lat, lon in list(points or []):
        match = _match_vehicle_to_reference_context(
            float(lat),
            float(lon),
            reference_trajectory,
            max_distance_m=max_distance_m,
            max_upcoming_tls=1,
        )
        if not match:
            continue
        global_distance = float(match.get("global_distance", 0.0))
        raw_tl_id = _normalize_signal_id(match.get("next_tl_id"))
        canonical_tl_id = _resolve_junction_id(raw_tl_id, junction_lookup) if raw_tl_id else None
        matched.append((global_distance, str(canonical_tl_id or raw_tl_id or "")))

    if not matched:
        return None

    loc_start = min(item[0] for item in matched)
    loc_end = max(item[0] for item in matched)
    pad = max(0.0, float(radius_m))
    if loc_end - loc_start < 1.0:
        loc_start = max(0.0, loc_start - pad)
        loc_end = loc_end + pad
    else:
        loc_start = max(0.0, loc_start - 0.5 * pad)
        loc_end = loc_end + 0.5 * pad

    intersection_id = ""
    for _dist, tl_id in matched:
        if tl_id:
            intersection_id = str(tl_id)
            break

    return {
        "location_start": float(loc_start),
        "location_end": float(max(loc_start, loc_end)),
        "intersection_id": intersection_id or None,
    }


def _build_snapshot_events(
    *,
    event_cls: Any,
    scene_payloads: List[Dict[str, Any]],
    static_payloads: List[Dict[str, Any]],
    reference_trajectory: List[Any],
    junction_lookup: Dict[str, str],
    selected_vehicle_ids: Optional[List[str]],
    cfg: Any,
) -> List[Any]:
    events: List[Any] = []

    selected_set = set(str(x) for x in list(selected_vehicle_ids or []))

    def _append_event(
        *,
        event_type: str,
        severity: float,
        location_start: float,
        location_end: float,
        active: bool,
        start_time: Optional[float],
        end_time: Optional[float],
        intersection_id: Optional[str],
        confidence: float,
    ) -> None:
        events.append(
            event_cls(
                event_type=str(event_type),
                location_start=float(location_start),
                location_end=float(max(location_start, location_end)),
                severity=float(severity),
                active=bool(active),
                start_time=float(start_time) if start_time is not None else None,
                end_time=float(end_time) if end_time is not None else None,
                intersection_id=str(intersection_id) if intersection_id else None,
                confidence=float(confidence),
            )
        )

    for payload in list(scene_payloads or []):
        if not isinstance(payload, dict):
            continue
        payload_vehicle_ids = set(str(x) for x in list(payload.get("useVehicles") or []))
        if selected_set and payload_vehicle_ids and not (selected_set & payload_vehicle_ids):
            continue
        payload_ts = _extract_message_time_by_topic("gq_rsi_scene_data", payload)
        for rte in list(payload.get("rtes") or []):
            if not isinstance(rte, dict):
                continue
            alert_status = _coerce_int(rte.get("alertStatus"))
            if alert_status is not None and int(alert_status) != 0:
                continue
            event_type_raw = _coerce_int(rte.get("eventType"))
            geo = _project_event_points(
                _collect_geo_points_from_scene_event(payload, rte),
                reference_trajectory=reference_trajectory,
                junction_lookup=junction_lookup,
                radius_m=float(_coerce_float(rte.get("eventRadius")) or 15.0),
            )
            if not geo:
                continue

            if int(event_type_raw or -1) == 950:
                desc_val = _coerce_float(rte.get("eventDescription"))
                if desc_val is None or desc_val <= 0.0:
                    desc_val = max(float(getattr(cfg, "v_min", 0.1)), min(float(getattr(cfg, "v_max", 8.0)), 5.0))
                severity = max(float(getattr(cfg, "v_min", 0.1)), min(float(getattr(cfg, "v_max", 8.0)), float(desc_val)))
                event_type = "SPEED_LIMIT"
                confidence = 0.65
            elif int(event_type_raw or -1) == 707:
                severity = max(4.0, float(_coerce_float(rte.get("duration")) or 6.0))
                event_type = "DELAY"
                confidence = 0.45
            else:
                continue

            duration_s = float(_coerce_float(rte.get("duration")) or 0.0)
            end_time = payload_ts + duration_s if payload_ts is not None and duration_s > 0.0 else None
            _append_event(
                event_type=event_type,
                severity=severity,
                location_start=float(geo["location_start"]),
                location_end=float(geo["location_end"]),
                active=True,
                start_time=payload_ts,
                end_time=end_time,
                intersection_id=geo.get("intersection_id"),
                confidence=confidence,
            )

    seen_static_ids: Set[Tuple[str, str]] = set()
    for payload in list(static_payloads or []):
        if not isinstance(payload, dict):
            continue
        payload_ts = _extract_message_time_by_topic("gq_rsi_static_data", payload)
        for rte in list(payload.get("rteList") or []):
            if not isinstance(rte, dict):
                continue
            status = _coerce_int(rte.get("status"))
            if status is not None and int(status) != 1:
                continue
            rsi_type = _coerce_int(rte.get("rsiType"))
            event_id = (str(rsi_type), str(rte.get("uuid") or ""))
            if event_id in seen_static_ids:
                continue
            seen_static_ids.add(event_id)

            geo = _project_event_points(
                _collect_geo_points_from_static_event(rte),
                reference_trajectory=reference_trajectory,
                junction_lookup=junction_lookup,
                radius_m=float(_coerce_float(rte.get("pathRadius")) or _coerce_float(rte.get("eventRadius")) or 30.0),
            )
            if not geo:
                continue

            if int(rsi_type or -1) == 401:
                severity = max(
                    float(getattr(cfg, "v_min", 0.1)),
                    min(float(getattr(cfg, "v_max", 8.0)), float(getattr(cfg, "v_cruise", 5.0) or 5.0) * 0.8),
                )
                event_type = "SPEED_LIMIT"
                confidence = 0.35
            elif int(rsi_type or -1) == 101:
                severity = 6.0
                event_type = "DELAY"
                confidence = 0.35
            else:
                continue

            _append_event(
                event_type=event_type,
                severity=severity,
                location_start=float(geo["location_start"]),
                location_end=float(geo["location_end"]),
                active=True,
                start_time=payload_ts,
                end_time=None,
                intersection_id=geo.get("intersection_id"),
                confidence=confidence,
            )

    return events


def _plan_to_signal_control_messages(
    *,
    plan: Any,
    convert_plan_to_control_data_fn: Any,
    junction_meta_by_id: Dict[str, Dict[str, Any]],
    latest_signals_by_junction: Dict[str, Dict[str, Any]],
    participants_payload: Optional[Dict[str, Any]],
    fallback_traffic_light_id: int,
    msg_counter_start: int,
) -> Tuple[List[Dict[str, Any]], int]:
    ts_ms = int(_extract_control_timestamp_ms(participants_payload))
    msg_counter = int(msg_counter_start)
    messages: List[Dict[str, Any]] = []

    debug = dict(getattr(plan, "debug", None) or {})
    doc_global_signal = dict(debug.get("doc_global_signal") or {})
    tls_vector = dict(doc_global_signal.get("tls_vector") or {})

    if tls_vector:
        for tl_id in sorted(tls_vector.keys()):
            if str(tl_id).startswith("__NO_TLS_"):
                continue
            spec = dict(tls_vector.get(str(tl_id)) or {})
            action = str(spec.get("action") or "KEEP")
            delta_t = float(spec.get("delta_t") or 0.0)
            output_intersection_id, traffic_light_id = _resolve_signal_output_meta_for_tl(
                str(tl_id),
                action=str(action).upper(),
                junction_meta_by_id=junction_meta_by_id,
                latest_signals_by_junction=latest_signals_by_junction,
                fallback_traffic_light_id=int(fallback_traffic_light_id),
            )
            msg_counter += 1
            messages.append(
                convert_plan_to_control_data_fn(
                    plan,
                    traffic_light_id=int(traffic_light_id),
                    intersection_id=str(output_intersection_id),
                    timestamp_ms=int(ts_ms),
                    action=str(action),
                    delta_t=float(delta_t),
                    msg_cnt=int(msg_counter),
                )
            )

    if not messages:
        raw_requests = debug.get("per_vehicle_signal_request") or {}
        grouped_requests: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw_requests, dict):
            candidates_by_tl_action: Dict[Tuple[str, str], Dict[str, Any]] = {}
            for veh_id, req in raw_requests.items():
                if not isinstance(req, dict):
                    continue
                tl_id = _normalize_signal_id(req.get("tl_id"))
                action = str(req.get("action") or "KEEP").upper()
                try:
                    delta_t = max(0.0, float(req.get("delta_t") or 0.0))
                except Exception:
                    delta_t = 0.0
                try:
                    priority = float(req.get("priority_score") or 0.0)
                except Exception:
                    priority = 0.0
                if not tl_id or action == "KEEP" or float(delta_t) <= 0.0:
                    continue
                key = (str(tl_id), str(action))
                agg = candidates_by_tl_action.get(key)
                if agg is None:
                    candidates_by_tl_action[key] = {
                        "tl_id": str(tl_id),
                        "action": str(action),
                        "delta_t": float(delta_t),
                        "priority_sum": float(priority),
                        "veh_count": 1,
                        "veh_ids": [str(veh_id)],
                    }
                    continue
                agg["delta_t"] = max(float(agg.get("delta_t") or 0.0), float(delta_t))
                agg["priority_sum"] = float(agg.get("priority_sum") or 0.0) + float(priority)
                agg["veh_count"] = int(agg.get("veh_count") or 0) + 1
                agg.setdefault("veh_ids", []).append(str(veh_id))

            for grouped in candidates_by_tl_action.values():
                tl_id = str(grouped.get("tl_id"))
                current = grouped_requests.get(tl_id)
                if current is None:
                    grouped_requests[tl_id] = grouped
                    continue
                current_key = (
                    -int(current.get("veh_count") or 0),
                    -float(current.get("priority_sum") or 0.0),
                    -float(current.get("delta_t") or 0.0),
                )
                grouped_key = (
                    -int(grouped.get("veh_count") or 0),
                    -float(grouped.get("priority_sum") or 0.0),
                    -float(grouped.get("delta_t") or 0.0),
                )
                if tuple(grouped_key) < tuple(current_key):
                    grouped_requests[tl_id] = grouped

        for tl_id in sorted(grouped_requests.keys()):
            req = dict(grouped_requests.get(str(tl_id)) or {})
            action = str(req.get("action") or "KEEP")
            delta_t = float(req.get("delta_t") or 0.0)
            output_intersection_id, traffic_light_id = _resolve_signal_output_meta_for_tl(
                str(tl_id),
                action=str(action).upper(),
                junction_meta_by_id=junction_meta_by_id,
                latest_signals_by_junction=latest_signals_by_junction,
                fallback_traffic_light_id=int(fallback_traffic_light_id),
            )
            msg_counter += 1
            messages.append(
                convert_plan_to_control_data_fn(
                    plan,
                    traffic_light_id=int(traffic_light_id),
                    intersection_id=str(output_intersection_id),
                    timestamp_ms=int(ts_ms),
                    action=str(action),
                    delta_t=float(delta_t),
                    msg_cnt=int(msg_counter),
                )
            )

    if not messages:
        output_intersection_id, traffic_light_id = _resolve_signal_output_meta(
            plan,
            junction_meta_by_id=junction_meta_by_id,
            latest_signals_by_junction=latest_signals_by_junction,
            fallback_traffic_light_id=int(fallback_traffic_light_id),
        )
        msg_counter += 1
        messages.append(
            convert_plan_to_control_data_fn(
                plan,
                traffic_light_id=int(traffic_light_id),
                intersection_id=str(output_intersection_id),
                timestamp_ms=int(ts_ms),
                msg_cnt=int(msg_counter),
            )
        )

    return messages, msg_counter


def main() -> int:
    parser = argparse.ArgumentParser(description="Kafka -> Snapshot -> global headway control.")
    # Align defaults with test.py
    parser.add_argument("--bootstrap", default="1.202.169.148:19092", help="Kafka bootstrap servers.")
    parser.add_argument("--topic-participants", default="gq_participants_data")
    parser.add_argument("--topic-signal", default="gq_signal_realtime_status")
    parser.add_argument("--topic-spat", default="master_gq_spat_info") # SPAT support
    parser.add_argument("--topic-config", default="gq_config_data")
    parser.add_argument("--topic-object-status", default="gq_object_status_data")
    parser.add_argument("--topic-rsi-scene", default="gq_rsi_scene_data")
    parser.add_argument("--topic-rsi-static", default="gq_rsi_static_data")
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
    parser.add_argument(
        "--offline-topic-dir",
        default="",
        help="Optional directory of topic sample files (.txt/.jsonl) to replay instead of consuming Kafka input.",
    )
    parser.add_argument("--station-positions", help="Optional JSON {station_id: global_distance}.")
    parser.add_argument("--out-plan", help="Optional path to dump latest internal plan JSON.")
    parser.add_argument("--out-metrics", help="Optional path to dump metrics report on exit.")
    parser.add_argument("--traffic-light-id", type=int, default=0, help="Signal phase id for control message.")
    parser.add_argument(
        "--controller-mode",
        choices=("fleet", "joint", "doc"),
        default="doc",
        help="Controller branch for control mode.",
    )
    parser.add_argument(
        "--disable-kafka-output",
        action="store_true",
        help="Do not publish control outputs back to Kafka; only write local logs / DB.",
    )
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

        if KafkaConsumer is None:
            raise ImportError("kafka-python is required for metrics mode: pip install kafka-python")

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
        if KafkaConsumer is None:
            raise ImportError("kafka-python is required for record-only mode: pip install kafka-python")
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
            consumer.subscribe(
                [
                    args.topic_participants,
                    args.topic_signal,
                    args.topic_spat,
                    args.topic_config,
                    args.topic_object_status,
                    args.topic_rsi_scene,
                    args.topic_rsi_static,
                    args.topic_control,
                    args.topic_vehicle_control,
                ]
            )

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
        from hierarchical_controller.models import DisturbanceEvent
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
        reference_trajectory=reference_trajectory if reference_trajectory else None,
    )
    adapter = KafkaStateAdapter(cfg, adapter_cfg)
    controller = HierarchicalController()

    collector = MetricsCollector(expected_headway=float(cfg.H_target))
    station_positions = _load_json(args.station_positions) if args.station_positions else None
    if isinstance(station_positions, dict) and station_positions:
        collector.set_station_positions(station_positions, float(getattr(cfg, "route_length", 0.0) or 0.0))

    input_topics: Set[str] = {
        str(args.topic_participants),
        str(args.topic_signal),
        str(args.topic_spat),
        str(args.topic_config),
        str(args.topic_object_status),
        str(args.topic_rsi_scene),
        str(args.topic_rsi_static),
    }

    offline_messages: Optional[List[_InputMessage]] = None
    consumer: Optional[KafkaConsumer] = None
    if str(args.offline_topic_dir).strip():
        offline_messages = _load_offline_messages(str(args.offline_topic_dir).strip(), input_topics)
        print(
            f"[offline] Loaded {len(offline_messages)} input messages from {args.offline_topic_dir}"
        )
    else:
        if KafkaConsumer is None:
            raise ImportError("kafka-python is required for Kafka input mode: pip install kafka-python")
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
            consumer.subscribe(sorted(input_topics))

    producer: Optional[KafkaProducer] = None
    if not args.disable_kafka_output:
        if KafkaProducer is None:
            raise ImportError("kafka-python is required for Kafka output mode: pip install kafka-python")
        producer = KafkaProducer(
            bootstrap_servers=args.bootstrap,
            value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
        )

    latest_participants: Optional[Dict[str, Any]] = None
    latest_signal: Optional[Dict[str, Any]] = None
    latest_config: Optional[Dict[str, Any]] = None
    latest_signals_by_junction: Dict[str, Dict[str, Any]] = {}
    latest_object_status_by_id: Dict[str, Dict[str, Any]] = {}
    latest_scene_events: List[Dict[str, Any]] = []
    latest_static_events_by_key: Dict[str, Dict[str, Any]] = {}
    latest_participants_ts: Optional[float] = None
    latest_signal_ts: Optional[float] = None
    latest_config_ts: Optional[float] = None
    latest_participants_seq: int = 0
    last_processed_participants_seq: int = -1
    signal_msg_counter: int = 0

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

    if offline_messages is not None and not offline_messages:
        print(f"[offline][warn] No usable input messages found in {args.offline_topic_dir}")
        return 1

    input_source_label = "offline replay" if offline_messages is not None else "kafka"
    print(f"[{input_source_label}] waiting for messages...")
    last_waiting_log_s = 0.0
    last_trim_log_s = 0.0
    last_offline_log_s = 0.0
    prev_plan = None
    warned_unresolved_signal_ids: set[str] = set()
    try:
        for batch in _iter_message_batches(
            consumer=consumer,
            offline_messages=offline_messages,
            poll_timeout_ms=int(args.poll_timeout_ms),
        ):
            if not batch and offline_messages is None:
                if latest_participants is None:
                    now_s = time.time()
                    if now_s - last_waiting_log_s > 5.0:
                        print(
                            f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for initial vehicle data "
                            f"(topic={args.topic_participants})..."
                        )
                        last_waiting_log_s = now_s
                continue

            for msg in batch:
                payload = msg.value
                if _should_log_topic(msg.topic, args.log_include_all):
                    _write_to_log(log_path, msg.topic, payload)
                    recorder.record(msg.topic, payload)

                if msg.topic == args.topic_participants:
                    latest_participants = payload
                    latest_participants_ts = _extract_message_time_by_topic(msg.topic, payload)
                    latest_participants_seq += 1
                elif msg.topic in (args.topic_spat, args.topic_signal):
                    latest_signal = payload
                    latest_signal_ts = _extract_message_time_by_topic(msg.topic, payload)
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
                elif msg.topic == args.topic_config:
                    latest_config = payload if isinstance(payload, dict) else None
                    latest_config_ts = _extract_message_time_by_topic(msg.topic, payload)
                    config_vehicle_ids = _extract_config_vehicle_ids(payload)
                    if config_vehicle_ids:
                        print(f"[cfg] Active target vehicles from scene config: {','.join(config_vehicle_ids)}")
                elif msg.topic == args.topic_object_status:
                    veh_id, obj_ts, device_status = _extract_object_status(payload)
                    if veh_id:
                        previous = dict(latest_object_status_by_id.get(veh_id) or {})
                        prev_ts = previous.get("timestamp")
                        if prev_ts is None or obj_ts is None or float(obj_ts) >= float(prev_ts):
                            latest_object_status_by_id[veh_id] = {
                                "timestamp": float(obj_ts) if obj_ts is not None else None,
                                "device_status": device_status,
                                "payload": payload,
                            }
                elif msg.topic == args.topic_rsi_scene:
                    latest_scene_events = [payload] if isinstance(payload, dict) else []
                elif msg.topic == args.topic_rsi_static:
                    if isinstance(payload, dict):
                        static_key = str(payload.get("rsuId") or f"static_{len(latest_static_events_by_key)}")
                        latest_static_events_by_key[static_key] = payload

            if latest_participants is None:
                now_s = time.time()
                if now_s - last_waiting_log_s > 5.0:
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for initial vehicle data "
                        f"(topic={args.topic_participants})..."
                    )
                    last_waiting_log_s = now_s
                continue

            if latest_participants_seq == last_processed_participants_seq:
                continue

            if latest_signal is None:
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

            config_vehicle_ids = _extract_config_vehicle_ids(latest_config)
            selected_vehicle_ids = _resolve_selected_vehicle_ids(
                fixed_order_list=fixed_order_list,
                explicit_vehicle_ids=explicit_vehicle_ids,
                config_vehicle_ids=config_vehicle_ids,
            )
            if selected_vehicle_ids:
                selected_set = set(str(x) for x in selected_vehicle_ids)
                snapshot.vehicles = [v for v in snapshot.vehicles if str(v.veh_id) in selected_set]

            offline_vehicle_ids: List[str] = []
            filtered_online = []
            for vehicle in snapshot.vehicles:
                status_entry = latest_object_status_by_id.get(str(vehicle.veh_id))
                is_online = _is_vehicle_online(
                    None if status_entry is None else status_entry.get("device_status")
                )
                if is_online is False:
                    offline_vehicle_ids.append(str(vehicle.veh_id))
                    continue
                filtered_online.append(vehicle)
            if offline_vehicle_ids:
                now_s = time.time()
                if now_s - last_offline_log_s > 5.0:
                    print(
                        f"[warn] Filtering offline vehicles from control snapshot: {','.join(sorted(offline_vehicle_ids))}"
                    )
                    last_offline_log_s = now_s
            snapshot.vehicles = filtered_online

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
            elif config_vehicle_ids:
                order_map = {str(vid): idx for idx, vid in enumerate(config_vehicle_ids)}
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

            v_nom = float(getattr(cfg, "v_cruise", 0.0) or 0.0)
            if v_nom <= 0.0:
                v_nom = float(getattr(cfg, "v_max", 1.0) or 1.0)

            gaps_for_control = _compute_headways(snapshot=snapshot, collector=collector, v_nom=v_nom)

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
            snapshot.events = _build_snapshot_events(
                event_cls=DisturbanceEvent,
                scene_payloads=list(latest_scene_events),
                static_payloads=list(latest_static_events_by_key.values()),
                reference_trajectory=reference_trajectory,
                junction_lookup=junction_lookup,
                selected_vehicle_ids=selected_vehicle_ids,
                cfg=cfg,
            )

            step_label = f"controller.step_{args.controller_mode}"
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [ALG] Running {step_label}...")
            try:
                if args.controller_mode == "fleet":
                    plan = controller.step_fleet(snapshot, prev_plan=prev_plan)
                elif args.controller_mode == "joint":
                    plan = controller.step_joint(snapshot, prev_plan=prev_plan)
                else:
                    plan = controller.step_doc(snapshot, prev_plan=prev_plan)
            except Exception as e:
                print(f"[warn] Controller step failed: {e}")
                last_processed_participants_seq = latest_participants_seq
                continue

            prev_plan = plan
            last_processed_participants_seq = latest_participants_seq

            vehicle_control_msg = _plan_to_vehicle_control_payload(
                plan,
                snapshot=snapshot,
                participants_payload=latest_participants,
            )
            _write_to_log(result_log_path, args.topic_vehicle_control, vehicle_control_msg)
            recorder.record(args.topic_vehicle_control, vehicle_control_msg)
            if producer is not None:
                producer.send(args.topic_vehicle_control, value=vehicle_control_msg)
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] [CMD] Vehicle control commands prepared for "
                f"{len(plan.per_vehicle)} vehicles."
            )

            signal_msgs, signal_msg_counter = _plan_to_signal_control_messages(
                plan=plan,
                convert_plan_to_control_data_fn=convert_plan_to_control_data,
                junction_meta_by_id=junction_meta_by_id,
                latest_signals_by_junction=latest_signals_by_junction,
                participants_payload=latest_participants,
                fallback_traffic_light_id=int(args.traffic_light_id),
                msg_counter_start=signal_msg_counter,
            )
            for control_msg in signal_msgs:
                _write_to_log(result_log_path, args.topic_control, control_msg)
                recorder.record(args.topic_control, control_msg)
                if producer is not None:
                    producer.send(args.topic_control, value=control_msg)
            if producer is not None:
                producer.flush()
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] [CMD] Signal control commands prepared: "
                f"{len(signal_msgs)} message(s)."
            )
            try:
                verb = "已下发并存档" if producer is not None else "已生成并存档"
                for control_msg in signal_msgs:
                    print(
                        f"指令{verb}: 调整路口 {control_msg.get('intersectionId')} "
                        f"相位 {control_msg.get('trafficLightId')} "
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
