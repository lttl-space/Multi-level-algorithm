import argparse
import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _parse_time(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        dt = datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")
        return dt.timestamp()
    except Exception:
        return None


def _append_series(series: Dict[str, Dict[str, List[Tuple[float, float]]]], key: str, t: float, y: Optional[float]):
    if y is None:
        return
    series.setdefault(key, {}).setdefault("points", []).append((t, float(y)))


def _plot_series(series: Dict[str, Dict[str, List[Tuple[float, float]]]], title: str, ylabel: str, out_path: str):
    plt.figure(figsize=(12, 6))
    for veh_id, data in series.items():
        points = data.get("points", [])
        if not points:
            continue
        points = sorted(points, key=lambda x: x[0])
        ts, ys = zip(*points)
        plt.plot(ts, ys, label=str(veh_id))
    plt.title(title)
    plt.xlabel("Time (s, relative)")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize kafka_headway_metrics_*.jsonl")
    parser.add_argument("--input", required=True, help="Path to kafka_headway_metrics_*.jsonl")
    parser.add_argument("--out-dir", default="", help="Output directory for plots (default: same as input)")
    args = parser.parse_args()

    input_path = str(args.input)
    if not os.path.exists(input_path):
        print(f"File not found: {input_path}")
        return 1

    out_dir = str(args.out_dir) if args.out_dir else os.path.dirname(os.path.abspath(input_path))
    os.makedirs(out_dir, exist_ok=True)

    dist_series: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    headway_series: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    speed_series: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}

    t0: Optional[float] = None

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue

            local_time = _parse_time(record.get("local_save_time"))
            vehicles = record.get("vehicles", [])
            if not isinstance(vehicles, list):
                vehicles = []

            # Map vehicle id -> timestamp
            ts_by_id: Dict[str, float] = {}
            for v in vehicles:
                if not isinstance(v, dict):
                    continue
                vid = str(v.get("veh_id", "")).strip()
                if not vid:
                    continue
                v_ts = v.get("timestamp")
                if v_ts is None:
                    v_ts = local_time
                if v_ts is None:
                    continue
                ts_by_id[vid] = float(v_ts)

                if t0 is None:
                    t0 = float(v_ts)

            for v in vehicles:
                if not isinstance(v, dict):
                    continue
                vid = str(v.get("veh_id", "")).strip()
                if not vid:
                    continue
                v_ts = ts_by_id.get(vid, None)
                if v_ts is None:
                    continue
                t_rel = float(v_ts - (t0 or v_ts))

                _append_series(dist_series, vid, t_rel, v.get("dist_to_next_tl_m"))
                _append_series(speed_series, vid, t_rel, v.get("speed_mps"))

            headways = record.get("headways_s", {})
            if isinstance(headways, dict):
                for rear_id, h in headways.items():
                    rear_id = str(rear_id)
                    ts = ts_by_id.get(rear_id)
                    if ts is None and local_time is not None:
                        ts = float(local_time)
                    if ts is None:
                        continue
                    if t0 is None:
                        t0 = float(ts)
                    t_rel = float(ts - (t0 or ts))
                    _append_series(headway_series, rear_id, t_rel, h)

    _plot_series(
        dist_series,
        title="Distance to Next Intersection (Matched)",
        ylabel="Distance (m)",
        out_path=os.path.join(out_dir, "kafka_dist_to_next_tl.png"),
    )
    _plot_series(
        headway_series,
        title="Realtime Headway (Rear -> Front)",
        ylabel="Headway (s)",
        out_path=os.path.join(out_dir, "kafka_headway.png"),
    )
    _plot_series(
        speed_series,
        title="Vehicle Speed (from Kafka)",
        ylabel="Speed (m/s)",
        out_path=os.path.join(out_dir, "kafka_speed.png"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
