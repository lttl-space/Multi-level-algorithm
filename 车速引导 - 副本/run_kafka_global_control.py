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
    mode = str(getattr(args, "db_mode", "sqlite") or "sqlite").strip().lower()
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
    parser.add_argument("--junction-map", default="config/junction_map.json", help="JSON file mapping signalId->junctionId")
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
        default="sqlite",
        help="Database recording backend for input/output logs.",
    )
    parser.add_argument("--sqlite-path", default="", help="SQLite path (default: <run-dir>/kafka_control.db).")
    parser.add_argument("--mysql-host", default=os.getenv("MYSQL_HOST", "127.0.0.1"))
    parser.add_argument("--mysql-user", default=os.getenv("MYSQL_USER", "root"))
    parser.add_argument("--mysql-password", default=os.getenv("MYSQL_PASSWORD", ""))
    parser.add_argument("--mysql-database", default=os.getenv("MYSQL_DATABASE", "traffic_control_db"))

    args = parser.parse_args()

    # --- Mode: Metrics Only (no control) ---
    if args.metrics_only:
        import os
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
    junction_map = _load_json(str(args.junction_map)) or {}

    fixed_order_list = [x.strip() for x in args.fixed_order.split(",") if x.strip()] if args.fixed_order else None
    explicit_vehicle_ids = [x.strip() for x in args.vehicle_ids.split(",") if x.strip()] if args.vehicle_ids else None
    if fixed_order_list and explicit_vehicle_ids:
        print("[warn] --fixed-order and --vehicle-ids are both set; --fixed-order takes precedence.")
    
    station_conf = _load_json(str(args.station_config)) or {}

    adapter_cfg = KafkaAdapterConfig(
        net_file=str(args.net),
        junction_map=dict(junction_map),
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
                        if isinstance(payload, dict):
                            # Try to extract intersection ID for logging
                            iid = "Unknown"
                            intersections = payload.get("intersections", [])
                            if intersections and isinstance(intersections[0], dict):
                                iid = intersections[0].get("intersectionId", {}).get("id", "Unknown")
                            print(f"已记录信号数据 [topic={msg.topic}, 路口: {iid}]")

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

            # Overlay GPS-based distances using reference trajectory (for dist_to_stopline)
            if reference_trajectory and raw_veh_map:
                for v in snapshot.vehicles:
                    raw = raw_veh_map.get(str(v.veh_id))
                    if raw and "latitude" in raw and "longitude" in raw:
                        match = gps.match_gps_to_trajectory(
                            float(raw["latitude"]),
                            float(raw["longitude"]),
                            reference_trajectory,
                            max_distance_m=3.0,
                        )
                        if match:
                            dist_stop, dist_global, _ = match
                            v.dist_to_stopline = dist_stop
                            v.global_distance = dist_global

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
