"""
可视化模块
生成公交车速引导算法测试结果的图表
"""

import os
import json
import math
import re

# Avoid Intel OpenMP shared-memory failures in some WSL/container environments.
# Must be set before importing numpy (some plots import numpy lazily).
os.environ.setdefault("KMP_SHM_DISABLE", "1")

import matplotlib.pyplot as plt
import matplotlib
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Dict, List, Optional, Union

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def _safe_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        v = float(value)
        if not math.isfinite(v):
            return None
        return v
    except Exception:
        return None


def _bus_sort_key(bus_id: str):
    # Prefer natural ordering like bus_1, bus_2, bus_10
    m = re.search(r"(\d+)$", str(bus_id))
    if not m:
        return (str(bus_id), 10**9)
    prefix = str(bus_id)[: m.start(1)]
    return (prefix, int(m.group(1)))


def _load_algo_io_jsonl(path: str) -> List[dict]:
    snapshots: List[dict] = []
    if not os.path.exists(path):
        return snapshots
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                snapshots.append(obj)
    snapshots.sort(key=lambda x: _safe_float(x.get("time")) or 0.0)
    return snapshots


def _guess_net_xml_path(output_dir: str) -> Optional[str]:
    """
    Guess `*.net.xml` path from output_dir (typically `<repo>/results`).

    This keeps visualization usable without changing the caller interface.
    """
    try:
        project_dir = os.path.dirname(os.path.abspath(str(output_dir)))
    except Exception:
        return None
    candidate = os.path.join(project_dir, "taiheqiao", "guoqi.net.xml")
    return candidate if os.path.exists(candidate) else None


def _load_net_polylines(net_xml_path: str) -> List[List[tuple[float, float]]]:
    """Load lane shapes from a SUMO net.xml for background plotting."""
    polylines: List[List[tuple[float, float]]] = []
    if not net_xml_path or not os.path.exists(net_xml_path):
        return polylines

    try:
        root = ET.parse(net_xml_path).getroot()
    except Exception:
        return polylines

    for edge in root.findall("edge"):
        eid = edge.get("id", "")
        if not eid or eid.startswith(":"):
            continue
        if edge.get("function") is not None:
            continue
        lane = edge.find("lane")
        if lane is None:
            continue
        shape = lane.get("shape")
        if not shape:
            continue
        pts: List[tuple[float, float]] = []
        for p in shape.split():
            if "," not in p:
                continue
            xs, ys = p.split(",", 1)
            try:
                pts.append((float(xs), float(ys)))
            except Exception:
                continue
        if len(pts) >= 2:
            polylines.append(pts)
    return polylines


def _unavailability_level(bus: dict) -> int:
    """
    Map a per-bus snapshot to a severity level for "input not fully available".

    Levels:
      0: ok
      1: partial (e.g., tls_default_count>0)
      2: fallback/missing (remaining_distance fallback, tl_info missing while next_tls exists)
      3: critical (shape mismatch / meta missing)
    """
    meta = bus.get("extractor_meta")
    road_info = bus.get("road_info")
    tl_info = bus.get("tl_info")
    next_tls = bus.get("next_tls")

    if not isinstance(meta, dict):
        return 3

    level = 0
    src = str(meta.get("remaining_distance_source", ""))
    if src and src != "drivingDistance":
        level = max(level, 2)

    tls_default = _safe_float(meta.get("tls_default_count"))
    if tls_default is not None and tls_default > 0:
        level = max(level, 1)

    # Missing per-step TLS features while SUMO says a next TLS exists -> extractor gap.
    if next_tls is not None:
        if not isinstance(tl_info, list) or len(tl_info) == 0:
            level = max(level, 2)

    if not isinstance(road_info, list) or len(road_info) == 0:
        level = max(level, 2)

    if isinstance(road_info, list) and isinstance(tl_info, list):
        if len(road_info) != len(tl_info) + 1:
            level = 3

    return int(level)


def plot_algo_data_unavailability_trajectory(
    snapshots: List[dict],
    output_path: str,
    net_xml_path: Optional[str] = None,
) -> None:
    """
    轨迹图（基于车辆真实 (x,y)）：可视化“输入数据不可获取/回退”发生的位置范围。

    Requires:
      - run_algorithm_test.py 在 algo_io.jsonl 中写入每辆车的 x/y/edge_id 等字段。

    Output:
      - A map-like plot with bus trajectories and colored markers where data was degraded.
    """
    if not snapshots:
        print("[Visualization] algo_io 快照为空，跳过轨迹可用性诊断图")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Collect bus ids
    bus_ids = set()
    for snap in snapshots:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)
    if not bus_list:
        print("[Visualization] algo_io 中未找到公交车数据，跳过轨迹可用性诊断图")
        return

    if net_xml_path is None:
        net_xml_path = _guess_net_xml_path(os.path.dirname(output_path))
    polylines = _load_net_polylines(net_xml_path) if net_xml_path else []

    colors = {'bus_1': '#FF6B6B', 'bus_2': '#4ECDC4', 'bus_3': '#45B7D1'}
    markers = {"bus_1": "o", "bus_2": "s", "bus_3": "^"}

    def _slice_one_loop(
        times: List[float],
        edges: List[str],
        route_indices: List[Optional[int]],
        distances: List[Optional[float]],
        route_length: Optional[float],
        loop_counts: List[Optional[int]],
    ) -> slice:
        """
        Heuristic: keep only ~one loop worth of samples for readability.

        Priority:
          -1) loop_count increments (preferred; robust to setRoute route_index wrap-around)
          0) global distance (odometer) crosses one loop length
          1) route_index wrap-around (decrease) => loop boundary
          2) returning to the initial edge (e.g., E00) after some time
          3) fallback: keep all
        """
        n = len(times)
        if n <= 2:
            return slice(0, n)

        # Prefer explicit loop counter from MetricsCollector (one loop = loop_count increases by 1).
        if loop_counts:
            base = None
            for c in loop_counts:
                if c is not None:
                    base = int(c)
                    break
            if base is not None:
                target = int(base) + 1
                for i in range(1, n):
                    c = loop_counts[i]
                    if c is None:
                        continue
                    if int(c) >= target:
                        return slice(0, i + 1)

        if route_length is not None and route_length > 1.0 and distances:
            d0 = None
            for d in distances:
                if d is not None:
                    d0 = float(d)
                    break
            if d0 is not None:
                target = float(d0) + float(route_length) * 0.95
                for i in range(1, n):
                    d = distances[i]
                    if d is None:
                        continue
                    if float(d) >= target:
                        return slice(0, i + 1)

        for i in range(1, n):
            a = route_indices[i - 1]
            b = route_indices[i]
            if a is None or b is None:
                continue
            if int(b) + 2 < int(a):
                return slice(0, i + 1)

        init_edge = next((e for e in edges if e), "")
        if init_edge:
            # Only consider "return to start edge" after the vehicle has actually left it once.
            left_idx = None
            for i in range(1, n):
                if edges[i] and edges[i] != init_edge:
                    left_idx = i
                    break
            if left_idx is not None:
                t_left = float(times[left_idx])
                for i in range(left_idx + 1, n):
                    if edges[i] == init_edge and float(times[i]) - t_left >= 30.0:
                        return slice(0, i + 1)

        return slice(0, n)

    # Collect trajectories
    route_length = None
    for snap in snapshots:
        rl = _safe_float(snap.get("route_length"))
        if rl is not None and rl > 1.0:
            route_length = float(rl)
            break

    traj: Dict[str, Dict[str, List]] = {
        b: {"t": [], "x": [], "y": [], "lvl": [], "edge": [], "route_index": [], "dist": [], "loop_count": []}
        for b in bus_list
    }
    for snap in snapshots:
        t_abs = _safe_float(snap.get("time"))
        if t_abs is None:
            continue
        buses = snap.get("buses", {})
        if not isinstance(buses, dict):
            continue
        for bus_id in bus_list:
            bus = buses.get(bus_id)
            if not isinstance(bus, dict):
                continue
            x = _safe_float(bus.get("x"))
            y = _safe_float(bus.get("y"))
            if x is None or y is None:
                continue
            lvl = _unavailability_level(bus)
            route_idx = None
            ri = _safe_float(bus.get("route_index"))
            if ri is not None:
                try:
                    route_idx = int(ri)
                except Exception:
                    route_idx = None
            traj[bus_id]["t"].append(float(t_abs))
            traj[bus_id]["x"].append(x)
            traj[bus_id]["y"].append(y)
            traj[bus_id]["lvl"].append(lvl)
            traj[bus_id]["edge"].append(str(bus.get("edge_id") or ""))
            traj[bus_id]["route_index"].append(route_idx)
            traj[bus_id]["dist"].append(_safe_float(bus.get("dist_driven")))
            lc = _safe_float(bus.get("loop_count"))
            traj[bus_id]["loop_count"].append(int(lc) if lc is not None else None)

    # If no coordinates found, skip gracefully.
    if all(len(traj[b]["x"]) == 0 for b in bus_list):
        print("[Visualization] algo_io 中未包含 x/y 轨迹数据（请重新运行仿真生成新 algo_io.jsonl）")
        return

    # Keep only the first loop per bus for readability (per-bus first loop, not time cutoff).
    sliced_traj: Dict[str, Dict[str, List]] = {}
    for bus_id in bus_list:
        xs = traj[bus_id]["x"]
        if not xs:
            continue
        sl = _slice_one_loop(
            times=traj[bus_id]["t"],
            edges=traj[bus_id]["edge"],
            route_indices=traj[bus_id]["route_index"],
            distances=traj[bus_id]["dist"],
            route_length=route_length,
            loop_counts=traj[bus_id]["loop_count"],
        )
        sliced_traj[bus_id] = {k: v[sl] for k, v in traj[bus_id].items()}

    # Determine global bounds so subplots share the same map extent.
    all_x = [x for b in sliced_traj.values() for x in b.get("x", [])]
    all_y = [y for b in sliced_traj.values() for y in b.get("y", [])]
    xlim = None
    ylim = None
    if all_x and all_y:
        pad = 10.0
        xlim = (min(all_x) - pad, max(all_x) + pad)
        ylim = (min(all_y) - pad, max(all_y) + pad)

    n_panels = max(1, len(bus_list))
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 3.8 * n_panels), sharex=True, sharey=True)
    if n_panels == 1:
        axes = [axes]

    fig.suptitle("轨迹可用性诊断（基于真实位置）：单车=一子图；仅展示每车第一圈", fontsize=13)

    # Severity style
    lvl_to_style = {
        1: ("#f1c40f", "部分可用（TLS 默认值）"),
        2: ("#e67e22", "回退/缺失（距离回退/TLS缺失）"),
        3: ("#e74c3c", "严重（输入形状不匹配/元数据缺失）"),
    }

    for ax, bus_id in zip(axes, bus_list):
        bus_traj = sliced_traj.get(bus_id)
        if not bus_traj:
            continue

        # Background network
        if polylines:
            for pts in polylines:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                ax.plot(xs, ys, color="#bdc3c7", linewidth=0.7, alpha=0.25, zorder=1)

        xs = list(bus_traj["x"])
        ys = list(bus_traj["y"])
        lvls = list(bus_traj["lvl"])
        edges = list(bus_traj["edge"])
        times = list(bus_traj["t"])

        ax.plot(
            xs,
            ys,
            color=colors.get(bus_id, "#2c3e50"),
            linewidth=1.4,
            alpha=0.85,
            zorder=2,
            label=f"{bus_id} 轨迹(一圈)",
        )
        if xs:
            ax.scatter([xs[0]], [ys[0]], s=28, color="#2ecc71", alpha=0.9, zorder=4, edgecolors="none", label="起点")
            ax.scatter([xs[-1]], [ys[-1]], s=28, color="#9b59b6", alpha=0.9, zorder=4, edgecolors="none", label="终点")

        # per-bus edge hotspot counts
        edge_bad_counts: Dict[str, int] = defaultdict(int)
        for e, l in zip(edges, lvls):
            if int(l) > 0 and e:
                edge_bad_counts[str(e)] += 1

        for lvl, (c, label) in lvl_to_style.items():
            pts_x = [x for x, l in zip(xs, lvls) if int(l) == int(lvl)]
            pts_y = [y for y, l in zip(ys, lvls) if int(l) == int(lvl)]
            if pts_x:
                ax.scatter(
                    pts_x,
                    pts_y,
                    s=18,
                    marker=markers.get(bus_id, "o"),
                    color=c,
                    alpha=0.9,
                    edgecolors="none",
                    zorder=3,
                    label=label,
                )

        t_range = ""
        if times:
            t_range = f"  (t={min(times):.0f}~{max(times):.0f}s)"
        ax.set_title(f"{bus_id}{t_range}", fontsize=11, loc="left")
        # With shared x/y axes across subplots, Matplotlib requires adjustable='box'.
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.15)

        if edge_bad_counts:
            top = sorted(edge_bad_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
            lines = ["Top edges (bad):"] + [f"{e}: {n}" for e, n in top]
            ax.text(
                0.01,
                0.01,
                "\n".join(lines),
                transform=ax.transAxes,
                fontsize=8,
                va="bottom",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75, edgecolor="#bdc3c7"),
            )

        # Keep a compact legend in each panel (still readable due to 1 bus per panel).
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper right", fontsize=8, ncol=2)

        if xlim is not None and ylim is not None:
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)

    axes[-1].set_xlabel("SUMO X")
    for ax in axes:
        ax.set_ylabel("SUMO Y")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 轨迹可用性诊断图已保存到 {output_path}")


def plot_algo_speed_guidance(snapshots: List[dict], min_speed: float, max_speed: float, output_path: str) -> None:
    """
    基于 algo_io.jsonl 可视化：实际速度 vs 推荐速度 vs 已设置最大速度。

    Args:
        snapshots: algo_io.jsonl 解析后的快照列表
        min_speed/max_speed: 引导速度范围（m/s）
        output_path: 输出路径
    """
    if not snapshots:
        print("[Visualization] algo_io 快照为空，跳过算法IO速度诊断图")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Collect bus ids
    bus_ids = set()
    for snap in snapshots:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)
    if not bus_list:
        print("[Visualization] algo_io 中未找到公交车数据，跳过算法IO速度诊断图")
        return

    fig, axes = plt.subplots(len(bus_list), 1, figsize=(14, 3.2 * len(bus_list)), sharex=True)
    if len(bus_list) == 1:
        axes = [axes]

    min_kmh = float(min_speed) * 3.6
    max_kmh = float(max_speed) * 3.6

    for ax, bus_id in zip(axes, bus_list):
        times: List[float] = []
        v_speed: List[Optional[float]] = []
        rec_speed: List[Optional[float]] = []
        applied_speed: List[Optional[float]] = []
        dwell_times: List[float] = []

        for snap in snapshots:
            t = _safe_float(snap.get("time"))
            if t is None:
                continue
            buses = snap.get("buses", {})
            bus = buses.get(bus_id) if isinstance(buses, dict) else None
            if not isinstance(bus, dict):
                continue

            times.append(t)

            raw_v = _safe_float(bus.get("vehicle_speed"))
            v_speed.append(raw_v * 3.6 if raw_v is not None else None)

            rec = bus.get("recommendation")
            rec_v = None
            if isinstance(rec, (list, tuple)) and len(rec) >= 1:
                rec_v = _safe_float(rec[0])
            rec_speed.append(rec_v * 3.6 if rec_v is not None else None)

            applied = _safe_float(bus.get("applied_max_speed"))
            applied_speed.append(applied * 3.6 if applied is not None else None)

            if bool(bus.get("dwell_active", False)):
                dwell_times.append(t)

        # Plot with None gaps handled by matplotlib (will break lines)
        ax.plot(times, v_speed, color="#2c3e50", linewidth=1.2, alpha=0.9, label="实际速度")
        ax.plot(times, rec_speed, color="#e67e22", linewidth=1.8, linestyle="--", alpha=0.9, label="推荐速度(目标MaxSpeed)")
        ax.plot(times, applied_speed, color="#8e44ad", linewidth=1.2, linestyle=":", alpha=0.9, label="已设置MaxSpeed")

        if dwell_times:
            ax.scatter(dwell_times, [0.0] * len(dwell_times), s=14, color="#c0392b", alpha=0.6, label="站点停车(计划)")

        # target speed band
        if times:
            ax.fill_between([min(times), max(times)], min_kmh, max_kmh, alpha=0.08, color="green", label="目标速度范围")
            ax.axhline(y=min_kmh, color="gray", linestyle=":", linewidth=1, alpha=0.5)
            ax.axhline(y=max_kmh, color="gray", linestyle=":", linewidth=1, alpha=0.5)

        ax.set_ylabel(f"{bus_id}\n速度(km/h)", fontsize=10)
        ax.grid(True, alpha=0.25)
        ax.set_ylim(0, max(25.0, max_kmh + 5.0))

    axes[-1].set_xlabel("仿真时间 (秒)", fontsize=12)
    # One shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle("算法IO诊断：实际速度 vs 推荐/已设置最大速度", fontsize=14)

    plt.tight_layout(rect=[0, 0, 0.98, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 算法IO速度诊断图已保存到 {output_path}")


def plot_algo_input_availability(snapshots: List[dict], output_path: str) -> None:
    """
    基于 algo_io.jsonl 可视化：关键输入数据是否回退/默认。
    - TLS 周期信息是否使用默认值（tls_default_count）
    - 剩余距离是否使用回退来源（remaining_distance_source）
    - 前方信号灯数量
    - 路段数量
    """
    if not snapshots:
        print("[Visualization] algo_io 快照为空，跳过输入可用性诊断图")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    bus_ids = set()
    for snap in snapshots:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)
    if not bus_list:
        print("[Visualization] algo_io 中未找到公交车数据，跳过输入可用性诊断图")
        return

    # Collect series for each bus
    time_series: List[float] = []
    data_by_bus: Dict[str, Dict[str, List]] = {
        b: {
            "tls_default_count": [],
            "tls_used_count": [],
            "road_segment_count": [],
            "remaining_distance": [],
            "remaining_distance_source": [],
        }
        for b in bus_list
    }

    for snap in snapshots:
        t = _safe_float(snap.get("time"))
        if t is None:
            continue
        time_series.append(t)
        buses = snap.get("buses", {})

        for bus_id in bus_list:
            bus = buses.get(bus_id) if isinstance(buses, dict) else None
            if not isinstance(bus, dict):
                for key in data_by_bus[bus_id]:
                    data_by_bus[bus_id][key].append(None)
                continue

            meta = bus.get("extractor_meta")
            road_info = bus.get("road_info")
            tl_info = bus.get("tl_info")

            if isinstance(meta, dict):
                data_by_bus[bus_id]["tls_default_count"].append(
                    _safe_float(meta.get("tls_default_count"))
                )
                data_by_bus[bus_id]["tls_used_count"].append(
                    _safe_float(meta.get("tls_used_count"))
                )
                data_by_bus[bus_id]["remaining_distance"].append(
                    _safe_float(meta.get("remaining_distance_m"))
                )
                data_by_bus[bus_id]["remaining_distance_source"].append(
                    str(meta.get("remaining_distance_source", "unknown"))
                )
            else:
                data_by_bus[bus_id]["tls_default_count"].append(None)
                data_by_bus[bus_id]["tls_used_count"].append(None)
                data_by_bus[bus_id]["remaining_distance"].append(None)
                data_by_bus[bus_id]["remaining_distance_source"].append("unknown")

            # Count road segments and TLS from actual input
            if isinstance(road_info, list):
                data_by_bus[bus_id]["road_segment_count"].append(len(road_info))
            else:
                data_by_bus[bus_id]["road_segment_count"].append(None)

    # Create figure with 4 panels
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    colors = {'bus_1': '#FF6B6B', 'bus_2': '#4ECDC4', 'bus_3': '#45B7D1'}

    # Panel 1: TLS default count (数据不可得程度)
    ax1 = axes[0]
    for bus_id in bus_list:
        ax1.plot(time_series, data_by_bus[bus_id]["tls_default_count"],
                linewidth=1.5, alpha=0.9, color=colors.get(bus_id, '#96CEB4'),
                label=bus_id)
    ax1.set_ylabel("TLS默认值使用数\n(0=全部可得)", fontsize=10)
    ax1.axhline(y=0, color='green', linestyle='--', alpha=0.5, linewidth=1)
    ax1.legend(loc="upper right", ncol=3, fontsize=9)
    ax1.grid(True, alpha=0.25)
    ax1.set_title("① 信号灯配时数据可用性 (0=正常, >0=部分使用默认值)", fontsize=11, loc='left')

    # Panel 2: TLS used count (前方信号灯数量)
    ax2 = axes[1]
    for bus_id in bus_list:
        ax2.plot(time_series, data_by_bus[bus_id]["tls_used_count"],
                linewidth=1.5, alpha=0.9, color=colors.get(bus_id, '#96CEB4'),
                label=bus_id)
    ax2.set_ylabel("前方信号灯数量", fontsize=10)
    ax2.legend(loc="upper right", ncol=3, fontsize=9)
    ax2.grid(True, alpha=0.25)
    ax2.set_title("② 算法可见的前方信号灯数量 (0=无信号灯数据)", fontsize=11, loc='left')

    # Panel 3: Remaining distance
    ax3 = axes[2]
    for bus_id in bus_list:
        ax3.plot(time_series, data_by_bus[bus_id]["remaining_distance"],
                linewidth=1.5, alpha=0.9, color=colors.get(bus_id, '#96CEB4'),
                label=bus_id)
    ax3.set_ylabel("剩余距离 (m)", fontsize=10)
    ax3.legend(loc="upper right", ncol=3, fontsize=9)
    ax3.grid(True, alpha=0.25)
    ax3.set_title("③ 到规划终点的剩余距离", fontsize=11, loc='left')

    # Panel 4: Remaining distance source (scatter)
    ax4 = axes[3]
    sources = ["drivingDistance", "tls_plus_100", "fixed_300", "unknown"]
    source_to_color = {
        "drivingDistance": "#2ecc71",  # 绿色 - 正常
        "tls_plus_100": "#f1c40f",      # 黄色 - 回退1
        "fixed_300": "#e74c3c",         # 红色 - 回退2
        "unknown": "#7f8c8d",           # 灰色 - 未知
    }
    source_to_y = {s: i for i, s in enumerate(sources)}

    for bus_id in bus_list:
        src_list = data_by_bus[bus_id]["remaining_distance_source"]
        for src in sources:
            xs = [t for t, s in zip(time_series, src_list) if s == src]
            ys = [source_to_y[src] + 0.1 * bus_list.index(bus_id) for _ in xs]
            if xs:
                ax4.scatter(xs, ys, s=8, alpha=0.6,
                           color=source_to_color.get(src, "#7f8c8d"),
                           label=f"{bus_id}-{src}" if bus_id == bus_list[0] else "")

    ax4.set_yticks(list(range(len(sources))))
    ax4.set_yticklabels([
        "✅ drivingDistance\n(正常获取)",
        "⚠️ tls_plus_100\n(回退:最后TLS+100m)",
        "❌ fixed_300\n(回退:固定300m)",
        "❓ unknown\n(数据缺失)"
    ], fontsize=9)
    ax4.set_xlabel("仿真时间 (秒)", fontsize=12)
    ax4.grid(True, alpha=0.25, axis='x')
    ax4.set_title("④ 剩余距离数据来源 (绿色=正常, 黄色/红色=回退)", fontsize=11, loc='left')

    # Add summary text
    summary_lines = []
    for bus_id in bus_list:
        src_list = data_by_bus[bus_id]["remaining_distance_source"]
        total = len([s for s in src_list if s])
        normal = len([s for s in src_list if s == "drivingDistance"])
        fallback = total - normal
        pct = (normal / total * 100) if total > 0 else 0
        summary_lines.append(f"{bus_id}: 正常获取 {pct:.1f}% ({normal}/{total})")

    fig.text(0.02, 0.02, "数据获取统计: " + " | ".join(summary_lines),
             fontsize=9, style='italic', color='gray')

    fig.suptitle("算法输入数据可用性诊断", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 输入可用性诊断图已保存到 {output_path}")


def plot_algo_input_details(snapshots: List[dict], output_path: str) -> None:
    """
    可视化算法输入的详细数据：
    - 每个路段的长度和停车时间
    - 每个信号灯的周期、绿信比、当前相位
    """
    if not snapshots:
        print("[Visualization] algo_io 快照为空，跳过输入详情图")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    bus_ids = set()
    for snap in snapshots:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)

    if not bus_list:
        return

    # Collect time series data
    time_series: List[float] = []
    data_by_bus: Dict[str, Dict[str, List]] = {
        b: {
            "first_road_length": [],
            "first_road_stop": [],
            "first_tls_cycle": [],
            "first_tls_green_ratio": [],
            "first_tls_phase": [],
            "total_road_length": [],
        }
        for b in bus_list
    }

    for snap in snapshots:
        t = _safe_float(snap.get("time"))
        if t is None:
            continue
        time_series.append(t)
        buses = snap.get("buses", {})

        for bus_id in bus_list:
            bus = buses.get(bus_id) if isinstance(buses, dict) else None
            if not isinstance(bus, dict):
                for key in data_by_bus[bus_id]:
                    data_by_bus[bus_id][key].append(None)
                continue

            road_info = bus.get("road_info")
            tl_info = bus.get("tl_info")

            # First road segment
            if isinstance(road_info, list) and len(road_info) > 0:
                first_seg = road_info[0]
                if isinstance(first_seg, (list, tuple)) and len(first_seg) >= 2:
                    data_by_bus[bus_id]["first_road_length"].append(_safe_float(first_seg[0]))
                    data_by_bus[bus_id]["first_road_stop"].append(_safe_float(first_seg[1]))
                else:
                    data_by_bus[bus_id]["first_road_length"].append(None)
                    data_by_bus[bus_id]["first_road_stop"].append(None)

                # Total road length
                total_len = sum(_safe_float(seg[0]) or 0 for seg in road_info if isinstance(seg, (list, tuple)))
                data_by_bus[bus_id]["total_road_length"].append(total_len)
            else:
                data_by_bus[bus_id]["first_road_length"].append(None)
                data_by_bus[bus_id]["first_road_stop"].append(None)
                data_by_bus[bus_id]["total_road_length"].append(None)

            # First TLS
            if isinstance(tl_info, list) and len(tl_info) > 0:
                first_tls = tl_info[0]
                if isinstance(first_tls, (list, tuple)) and len(first_tls) >= 3:
                    data_by_bus[bus_id]["first_tls_cycle"].append(_safe_float(first_tls[0]))
                    data_by_bus[bus_id]["first_tls_green_ratio"].append(_safe_float(first_tls[1]))
                    data_by_bus[bus_id]["first_tls_phase"].append(_safe_float(first_tls[2]))
                else:
                    data_by_bus[bus_id]["first_tls_cycle"].append(None)
                    data_by_bus[bus_id]["first_tls_green_ratio"].append(None)
                    data_by_bus[bus_id]["first_tls_phase"].append(None)
            else:
                data_by_bus[bus_id]["first_tls_cycle"].append(None)
                data_by_bus[bus_id]["first_tls_green_ratio"].append(None)
                data_by_bus[bus_id]["first_tls_phase"].append(None)

    # Create figure with 6 panels
    fig, axes = plt.subplots(3, 2, figsize=(16, 10), sharex=True)
    colors = {'bus_1': '#FF6B6B', 'bus_2': '#4ECDC4', 'bus_3': '#45B7D1'}

    # Panel 1: First road segment length (到第一个信号灯的距离)
    ax = axes[0, 0]
    for bus_id in bus_list:
        ax.plot(time_series, data_by_bus[bus_id]["first_road_length"],
               linewidth=1.2, alpha=0.8, color=colors.get(bus_id, '#96CEB4'), label=bus_id)
    ax.set_ylabel("距离 (m)", fontsize=10)
    ax.set_title("到第一个信号灯的距离", fontsize=11)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 2: Total road length (规划总距离)
    ax = axes[0, 1]
    for bus_id in bus_list:
        ax.plot(time_series, data_by_bus[bus_id]["total_road_length"],
               linewidth=1.2, alpha=0.8, color=colors.get(bus_id, '#96CEB4'), label=bus_id)
    ax.set_ylabel("距离 (m)", fontsize=10)
    ax.set_title("规划路线总长度", fontsize=11)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 3: First TLS cycle (第一个信号灯周期)
    ax = axes[1, 0]
    for bus_id in bus_list:
        ax.plot(time_series, data_by_bus[bus_id]["first_tls_cycle"],
               linewidth=1.2, alpha=0.8, color=colors.get(bus_id, '#96CEB4'), label=bus_id)
    ax.set_ylabel("周期 (s)", fontsize=10)
    ax.set_title("第一个信号灯周期 (72=默认值)", fontsize=11)
    ax.axhline(y=72, color='red', linestyle='--', alpha=0.5, linewidth=1, label='默认值72s')
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 4: First TLS green ratio (第一个信号灯绿信比)
    ax = axes[1, 1]
    for bus_id in bus_list:
        ax.plot(time_series, data_by_bus[bus_id]["first_tls_green_ratio"],
               linewidth=1.2, alpha=0.8, color=colors.get(bus_id, '#96CEB4'), label=bus_id)
    ax.set_ylabel("绿信比", fontsize=10)
    ax.set_title("第一个信号灯绿信比 (0.5=默认值)", fontsize=11)
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, linewidth=1, label='默认值0.5')
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 5: First TLS phase (第一个信号灯当前相位)
    ax = axes[2, 0]
    for bus_id in bus_list:
        ax.plot(time_series, data_by_bus[bus_id]["first_tls_phase"],
               linewidth=1.2, alpha=0.8, color=colors.get(bus_id, '#96CEB4'), label=bus_id)
    ax.set_ylabel("相位 (s)", fontsize=10)
    ax.set_xlabel("仿真时间 (秒)", fontsize=10)
    ax.set_title("第一个信号灯当前相位秒数", fontsize=11)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 6: First road stop time (第一段路的停车时间)
    ax = axes[2, 1]
    for bus_id in bus_list:
        ax.plot(time_series, data_by_bus[bus_id]["first_road_stop"],
               linewidth=1.2, alpha=0.8, color=colors.get(bus_id, '#96CEB4'), label=bus_id)
    ax.set_ylabel("停车时间 (s)", fontsize=10)
    ax.set_xlabel("仿真时间 (秒)", fontsize=10)
    ax.set_title("第一段路的站点停车时间", fontsize=11)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(True, alpha=0.25)

    fig.suptitle("算法输入数据详情 (road_info 和 tl_info 的第一个元素)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 输入详情图已保存到 {output_path}")


def plot_algo_tl_actions(snapshots: List[dict], output_path: str, benefit_window_s: float = 30.0) -> None:
    """基于 algo_io.jsonl 可视化：信号灯控制动作与绿波收益。"""
    if not snapshots:
        print("[Visualization] algo_io 快照为空，跳过信号灯控制动作图")
        return

    actions: List[dict] = []
    pass_events: List[dict] = []
    for snap in snapshots:
        tl_actions = snap.get("tl_actions")
        if isinstance(tl_actions, list):
            for act in tl_actions:
                if isinstance(act, dict):
                    actions.append(act)
        tl_pass = snap.get("tl_pass_events")
        if isinstance(tl_pass, list):
            for ev in tl_pass:
                if isinstance(ev, dict):
                    pass_events.append(ev)

    if not actions:
        print("[Visualization] 未检测到信号灯控制动作（tl_actions为空），跳过控制动作图")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Focus on top-N TLS by action count to keep plot readable
    by_tl: Dict[str, int] = {}
    for act in actions:
        tl_id = str(act.get("tl_id", ""))
        if not tl_id:
            continue
        by_tl[tl_id] = by_tl.get(tl_id, 0) + 1
    top_tls = [k for k, _v in sorted(by_tl.items(), key=lambda x: x[1], reverse=True)[:12]]

    filtered = [a for a in actions if str(a.get("tl_id", "")) in top_tls]
    filtered_pass = [p for p in pass_events if str(p.get("tl_id", "")) in top_tls]

    # Map hierarchical actions to labels/colors.
    action_map = {
        "GREEN_EXTEND": ("GREEN_EXTEND", "#27ae60"),
        "GREEN_CALLBACK": ("GREEN_CALLBACK", "#16a085"),
    }

    fig, axes = plt.subplots(3, 1, figsize=(14, 10.0), sharex=True, gridspec_kw={"height_ratios": [2, 1.3, 1.2]})
    ax1, ax2, ax3 = axes

    # Panel 1: timeline by TLS
    tl_to_y = {tl_id: idx for idx, tl_id in enumerate(top_tls)}
    for action, (label, color) in action_map.items():
        xs = []
        ys = []
        sizes = []
        for act in filtered:
            if str(act.get("action", "")).upper() != action:
                continue
            t = _safe_float(act.get("time"))
            tl_id = str(act.get("tl_id", ""))
            delta = _safe_float(act.get("delta_t"))
            if t is None or tl_id not in tl_to_y:
                continue
            xs.append(t)
            ys.append(tl_to_y[tl_id])
            if delta is None:
                sizes.append(18)
            else:
                sizes.append(max(12, min(80, 14 + 4 * abs(float(delta)))))
        if xs:
            ax1.scatter(xs, ys, s=sizes, alpha=0.85, color=color, label=label)

    ax1.set_yticks(list(range(len(top_tls))))
    ax1.set_yticklabels(top_tls, fontsize=9)
    ax1.set_ylabel("TLS ID（Top）", fontsize=11)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", ncol=2, fontsize=9)

    # Panel 2: action-level benefit (green pass rate within window)
    if not filtered_pass:
        ax2.text(
            0.5,
            0.5,
            "无 tl_pass_events 数据（请重新运行仿真生成）",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            color="#7f8c8d",
        )
        ax2.set_axis_off()
        ax3.text(
            0.5,
            0.5,
            "无 tl_pass_events 数据（无法评估绿波收益）",
            transform=ax3.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            color="#7f8c8d",
        )
        ax3.set_axis_off()
        fig.suptitle("算法IO诊断：信号灯控制动作 + 绿波收益", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Visualization] 信号灯控制动作图已保存到 {output_path}")
        return
    benefit_records: List[dict] = []
    windows_by_tl: Dict[str, List[Tuple[float, float]]] = {k: [] for k in top_tls}
    for act in filtered:
        tl_id = str(act.get("tl_id", ""))
        t0 = _safe_float(act.get("time"))
        if t0 is None or tl_id not in windows_by_tl:
            continue
        windows_by_tl[tl_id].append((float(t0), float(t0) + float(benefit_window_s)))

        # Compute green rate in window
        evs = [
            e for e in filtered_pass
            if str(e.get("tl_id", "")) == tl_id
            and (_safe_float(e.get("time")) is not None)
            and float(t0) < float(e.get("time")) <= float(t0) + float(benefit_window_s)
        ]
        if evs:
            green = sum(1 for e in evs if bool(e.get("was_green")))
            rate = float(green) / float(len(evs))
        else:
            rate = None
        benefit_records.append(
            {
                "time": float(t0),
                "tl_id": tl_id,
                "rate": rate,
                "count": len(evs),
            }
        )

    # Plot benefit scatter
    cmap = plt.get_cmap("RdYlGn")
    for rec in benefit_records:
        t = rec["time"]
        tl_id = rec["tl_id"]
        rate = rec["rate"]
        if tl_id not in tl_to_y:
            continue
        if rate is None:
            ax2.scatter([t], [tl_to_y[tl_id]], s=26, facecolors="none", edgecolors="#7f8c8d", label=None)
        else:
            ax2.scatter([t], [tl_to_y[tl_id]], s=28, c=[rate], cmap=cmap, vmin=0.0, vmax=1.0)

    ax2.set_yticks(list(range(len(top_tls))))
    ax2.set_yticklabels(top_tls, fontsize=9)
    ax2.set_ylabel("TLS ID（Top）", fontsize=11)
    ax2.set_title(f"调整后 {benefit_window_s:.0f}s 内绿灯通过率（越绿越好）", fontsize=11)
    ax2.grid(True, alpha=0.25)

    # Colorbar for benefit
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, orientation="vertical", fraction=0.02, pad=0.01)
    cbar.set_label("Green Pass Rate", fontsize=9)

    # Panel 3: summary bar (overall vs post-action green rate)
    overall_stats: Dict[str, Tuple[int, int]] = {k: (0, 0) for k in top_tls}
    for ev in filtered_pass:
        tl_id = str(ev.get("tl_id", ""))
        if tl_id not in overall_stats:
            continue
        total, green = overall_stats[tl_id]
        total += 1
        if bool(ev.get("was_green")):
            green += 1
        overall_stats[tl_id] = (total, green)

    post_stats: Dict[str, Tuple[int, int]] = {k: (0, 0) for k in top_tls}
    for ev in filtered_pass:
        tl_id = str(ev.get("tl_id", ""))
        if tl_id not in windows_by_tl:
            continue
        t = _safe_float(ev.get("time"))
        if t is None:
            continue
        in_window = any(float(a) < float(t) <= float(b) for a, b in windows_by_tl.get(tl_id, []))
        if not in_window:
            continue
        total, green = post_stats[tl_id]
        total += 1
        if bool(ev.get("was_green")):
            green += 1
        post_stats[tl_id] = (total, green)

    x = list(range(len(top_tls)))
    overall_rate = []
    post_rate = []
    for tl_id in top_tls:
        t_all, g_all = overall_stats.get(tl_id, (0, 0))
        t_post, g_post = post_stats.get(tl_id, (0, 0))
        overall_rate.append(float(g_all) / float(t_all) if t_all > 0 else 0.0)
        post_rate.append(float(g_post) / float(t_post) if t_post > 0 else 0.0)

    width = 0.35
    ax3.bar([i - width / 2 for i in x], overall_rate, width=width, color="#95a5a6", label="总体绿灯率")
    ax3.bar([i + width / 2 for i in x], post_rate, width=width, color="#2ecc71", label="调整后绿灯率")
    ax3.set_ylim(0.0, 1.05)
    ax3.set_xticks(x)
    ax3.set_xticklabels(top_tls, fontsize=9, rotation=0)
    ax3.set_ylabel("绿灯率", fontsize=11)
    ax3.set_title("信号灯调整对绿波的影响（总体 vs 调整后窗口）", fontsize=11)
    ax3.grid(True, axis="y", alpha=0.25)
    ax3.legend(loc="upper right", ncol=2, fontsize=9)

    fig.suptitle("算法IO诊断：信号灯控制动作 + 绿波收益", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 信号灯控制动作图已保存到 {output_path}")


def plot_speed_guidance_effectiveness(snapshots: List[dict], output_path: str) -> None:
    """
    可视化速度引导效果：推荐速度与实际速度的跟随程度。

    生成散点图和统计指标，帮助判断车速引导是否真正生效。
    """
    if not snapshots:
        print("[Visualization] algo_io 快照为空，跳过速度引导效果图")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Collect data points
    bus_ids = set()
    for snap in snapshots:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)

    if not bus_list:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Scatter plot of recommended vs actual speed
    ax1 = axes[0]
    colors = {'bus_1': '#FF6B6B', 'bus_2': '#4ECDC4', 'bus_3': '#45B7D1'}

    all_rec = []
    all_actual = []

    for bus_id in bus_list:
        rec_speeds = []
        actual_speeds = []

        for snap in snapshots:
            buses = snap.get("buses", {})
            bus = buses.get(bus_id) if isinstance(buses, dict) else None
            if not isinstance(bus, dict):
                continue

            # Skip dwell periods
            if bool(bus.get("dwell_active", False)):
                continue

            rec = bus.get("recommendation")
            rec_v = None
            if isinstance(rec, (list, tuple)) and len(rec) >= 1:
                rec_v = _safe_float(rec[0])

            actual_v = _safe_float(bus.get("vehicle_speed"))

            if rec_v is not None and actual_v is not None:
                rec_speeds.append(rec_v * 3.6)
                actual_speeds.append(actual_v * 3.6)
                all_rec.append(rec_v * 3.6)
                all_actual.append(actual_v * 3.6)

        if rec_speeds:
            ax1.scatter(rec_speeds, actual_speeds, alpha=0.3, s=10,
                       color=colors.get(bus_id, '#96CEB4'), label=bus_id)

    # Add diagonal line (perfect following)
    if all_rec:
        min_v = min(min(all_rec), min(all_actual))
        max_v = max(max(all_rec), max(all_actual))
        ax1.plot([min_v, max_v], [min_v, max_v], 'k--', linewidth=2, alpha=0.5, label='理想跟随')

    ax1.set_xlabel('推荐速度 (km/h)', fontsize=12)
    ax1.set_ylabel('实际速度 (km/h)', fontsize=12)
    ax1.set_title('速度引导跟随效果', fontsize=14)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal', adjustable='box')

    # Right: Speed difference histogram
    ax2 = axes[1]
    if all_rec and all_actual:
        differences = [actual - rec for rec, actual in zip(all_rec, all_actual)]
        ax2.hist(differences, bins=30, color='#4ECDC4', edgecolor='white', alpha=0.7)
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='零偏差')

        mean_diff = sum(differences) / len(differences)
        ax2.axvline(x=mean_diff, color='orange', linestyle='-', linewidth=2,
                   label=f'平均偏差: {mean_diff:.2f} km/h')

        # Calculate statistics
        abs_diffs = [abs(d) for d in differences]
        mae = sum(abs_diffs) / len(abs_diffs)

        # Add text box with statistics
        stats_text = f'样本数: {len(differences)}\n平均偏差: {mean_diff:.2f} km/h\n平均绝对偏差: {mae:.2f} km/h'
        ax2.text(0.95, 0.95, stats_text, transform=ax2.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax2.set_xlabel('速度偏差 (实际-推荐) (km/h)', fontsize=12)
    ax2.set_ylabel('频次', fontsize=12)
    ax2.set_title('速度偏差分布', fontsize=14)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 速度引导效果图已保存到 {output_path}")


def plot_algorithm_strategy_timeline(snapshots: List[dict], output_path: str) -> None:
    """
    可视化算法策略时间线：显示每辆车在每个时刻的策略选择。
    """
    if not snapshots:
        print("[Visualization] algo_io 快照为空，跳过策略时间线图")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Hierarchical action mapping
    action_names = {
        "KEEP": "保持信号",
        "GREEN_EXTEND": "绿灯延长",
        "GREEN_CALLBACK": "绿灯回调",
    }
    action_ids = {"KEEP": 0, "GREEN_EXTEND": 1, "GREEN_CALLBACK": 2}
    action_colors = {
        "KEEP": "#bdc3c7",
        "GREEN_EXTEND": "#1abc9c",
        "GREEN_CALLBACK": "#16a085",
    }

    bus_ids = set()
    for snap in snapshots:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)

    if not bus_list:
        return

    fig, axes = plt.subplots(len(bus_list), 1, figsize=(14, 2.5 * len(bus_list)), sharex=True)
    if len(bus_list) == 1:
        axes = [axes]

    for ax, bus_id in zip(axes, bus_list):
        times = []
        strategies = []

        for snap in snapshots:
            t = _safe_float(snap.get("time"))
            if t is None:
                continue
            buses = snap.get("buses", {})
            bus = buses.get(bus_id) if isinstance(buses, dict) else None
            if not isinstance(bus, dict):
                continue

            rec = bus.get("recommendation")
            if isinstance(rec, (list, tuple)) and len(rec) >= 2:
                raw = rec[1]
                action = str(raw).strip().upper() if isinstance(raw, str) else "KEEP"
                if action not in action_ids:
                    action = "KEEP"
                times.append(t)
                strategies.append(action_ids[action])

        if times:
            # Create colored scatter plot
            for strat_id in set(strategies):
                strat_times = [t for t, s in zip(times, strategies) if s == strat_id]
                strat_y = [strat_id for _ in strat_times]
                action = {v: k for k, v in action_ids.items()}.get(strat_id, "KEEP")
                color = action_colors.get(action, "#7f8c8d")
                label = action_names.get(action, action)
                ax.scatter(strat_times, strat_y, s=8, alpha=0.7, color=color, label=label)

        ax.set_ylabel(f"{bus_id}", fontsize=10)
        ax.set_yticks(list(action_ids.values()))
        ax.set_yticklabels([action_names.get(k, k) for k, _v in sorted(action_ids.items(), key=lambda x: x[1])], fontsize=8)
        ax.grid(True, alpha=0.25, axis='x')
        ax.set_ylim(-0.5, max(action_ids.values()) + 0.5)

    axes[-1].set_xlabel("仿真时间 (秒)", fontsize=12)

    # Shared legend
    handles, labels = [], []
    for action, name in action_names.items():
        handles.append(plt.Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=action_colors.get(action, "#7f8c8d"), markersize=8))
        labels.append(name)
    fig.legend(handles, labels, loc='upper right', ncol=3, fontsize=9)

    fig.suptitle("算法策略时间线", fontsize=14)
    plt.tight_layout(rect=[0, 0, 0.98, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 策略时间线图已保存到 {output_path}")


def plot_hierarchical_feasibility(snapshots: List[dict], output_path: str) -> None:
    """
    基于 algo_io.jsonl 可视化：候选可行性 + 绿窗命中 + 执行夹紧提示。

    读取：
      - per-bus: snapshot["buses"][bus_id]["hier_plan"]
        - solver_diag.candidate_counts (L1 候选数量)
        - toa_in_green_adjusted (target_toa 是否落在近似“调整后绿窗”内)
        - exec_mode (NORMAL/SAFETY_CLAMP/ACCEL_CLAMP/...)
    """
    if not snapshots:
        return

    hier_snaps = [s for s in snapshots if str(s.get("algo")) == "hierarchical"]
    if not hier_snaps:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Collect bus ids
    bus_ids = set()
    for snap in hier_snaps:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)
    if not bus_list:
        return

    time_series: List[float] = []
    per_bus_candidates: Dict[str, List[Optional[float]]] = {b: [] for b in bus_list}
    per_bus_in_green: Dict[str, List[Optional[float]]] = {b: [] for b in bus_list}
    per_bus_exec_issue: Dict[str, List[bool]] = {b: [] for b in bus_list}

    for snap in hier_snaps:
        t = _safe_float(snap.get("time"))
        if t is None:
            continue
        time_series.append(t)

        buses = snap.get("buses", {})
        for bus_id in bus_list:
            bus = buses.get(bus_id) if isinstance(buses, dict) else None
            if not isinstance(bus, dict):
                per_bus_candidates[bus_id].append(None)
                per_bus_in_green[bus_id].append(None)
                per_bus_exec_issue[bus_id].append(False)
                continue

            hp = bus.get("hier_plan")
            if not isinstance(hp, dict):
                per_bus_candidates[bus_id].append(None)
                per_bus_in_green[bus_id].append(None)
                per_bus_exec_issue[bus_id].append(False)
                continue

            cand_total: Optional[float] = None
            diag = hp.get("solver_diag")
            if isinstance(diag, dict):
                counts = diag.get("candidate_counts")
                if isinstance(counts, dict):
                    try:
                        cand_total = float(sum(int(v or 0) for v in counts.values()))
                    except Exception:
                        cand_total = None
            per_bus_candidates[bus_id].append(cand_total)

            in_green = hp.get("toa_in_green_adjusted")
            if isinstance(in_green, bool):
                per_bus_in_green[bus_id].append(1.0 if in_green else 0.0)
            else:
                per_bus_in_green[bus_id].append(None)

            exec_mode = str(hp.get("exec_mode", ""))
            per_bus_exec_issue[bus_id].append(bool(exec_mode and exec_mode != "NORMAL"))

    if not time_series:
        return

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    colors = {'bus_1': '#FF6B6B', 'bus_2': '#4ECDC4', 'bus_3': '#45B7D1'}

    # Panel 1: candidate counts
    ax1 = axes[0]
    for bus_id in bus_list:
        ax1.plot(
            time_series,
            per_bus_candidates[bus_id],
            linewidth=1.5,
            alpha=0.9,
            color=colors.get(bus_id, '#96CEB4'),
            label=f"{bus_id} candidates",
        )
        no_times = [t for t, v in zip(time_series, per_bus_candidates[bus_id]) if v is not None and v <= 0.0]
        if no_times:
            ax1.scatter(no_times, [0.0] * len(no_times), s=18, marker="x", color="#c0392b", alpha=0.6, label=f"{bus_id} no_candidate")

    ax1.set_ylabel("L1 候选总数", fontsize=10)
    ax1.set_title("① Hierarchical：L1 候选可行性（=0 表示在当前限速/绿窗下无候选）", fontsize=11, loc="left")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", ncol=3, fontsize=8)

    # Panel 2: ToA-in-green indicator + exec clamp marks
    ax2 = axes[1]
    for bus_id in bus_list:
        ax2.plot(
            time_series,
            per_bus_in_green[bus_id],
            linewidth=1.3,
            alpha=0.9,
            color=colors.get(bus_id, '#96CEB4'),
            label=f"{bus_id} toa_in_green",
        )
        issue_times = [t for t, issue in zip(time_series, per_bus_exec_issue[bus_id]) if issue]
        if issue_times:
            ax2.scatter(issue_times, [1.05] * len(issue_times), s=18, marker="o", color="#8e44ad", alpha=0.7, label=f"{bus_id} exec_clamp")

    ax2.set_xlabel("仿真时间 (秒)", fontsize=11)
    ax2.set_ylabel("TOA 命中绿窗\n(1=是,0=否)", fontsize=10)
    ax2.set_ylim(-0.1, 1.2)
    ax2.set_yticks([0, 1])
    ax2.set_title("② target_toa 是否落在（近似）调整后绿窗内；紫点表示执行层发生夹紧/不可达", fontsize=11, loc="left")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", ncol=3, fontsize=8)

    fig.suptitle("Hierarchical Feasibility Diagnostics", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] Hierarchical 可行性诊断图已保存到 {output_path}")


def plot_spacetime_trajectory(snapshots: List[dict], output_path: str) -> None:
    """Plot time-position trajectories with target ToA markers (hierarchical only)."""
    if not snapshots:
        return

    hier_snaps = [s for s in snapshots if str(s.get("algo")) == "hierarchical"]
    if not hier_snaps:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    bus_ids = set()
    for snap in hier_snaps:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)
    if not bus_list:
        return

    traj: Dict[str, Dict[str, List[float]]] = {b: {"t": [], "s": []} for b in bus_list}
    targets: Dict[str, Dict[str, List[Optional[float]]]] = {b: {"t": [], "s": [], "in_green": []} for b in bus_list}

    for snap in hier_snaps:
        t = _safe_float(snap.get("time"))
        if t is None:
            continue
        buses = snap.get("buses", {})
        if not isinstance(buses, dict):
            continue
        for bus_id in bus_list:
            bus = buses.get(bus_id)
            if not isinstance(bus, dict):
                continue
            s = _safe_float(bus.get("dist_driven"))
            if s is not None:
                traj[bus_id]["t"].append(float(t))
                traj[bus_id]["s"].append(float(s))

            hp = bus.get("hier_plan")
            if not isinstance(hp, dict):
                continue
            toa = _safe_float(hp.get("target_toa"))
            road_info = bus.get("road_info")
            dist_tls = None
            if isinstance(road_info, list) and road_info:
                seg0 = road_info[0]
                if isinstance(seg0, (list, tuple)) and len(seg0) >= 1:
                    dist_tls = _safe_float(seg0[0])
            if s is None or toa is None or dist_tls is None:
                continue
            targets[bus_id]["t"].append(float(toa))
            targets[bus_id]["s"].append(float(s) + float(dist_tls))
            in_green = hp.get("toa_in_green_adjusted")
            targets[bus_id]["in_green"].append(bool(in_green) if isinstance(in_green, bool) else None)

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = {'bus_1': '#FF6B6B', 'bus_2': '#4ECDC4', 'bus_3': '#45B7D1'}

    for bus_id in bus_list:
        if traj[bus_id]["s"]:
            ax.plot(
                traj[bus_id]["s"],
                traj[bus_id]["t"],
                linewidth=1.4,
                alpha=0.9,
                color=colors.get(bus_id, '#96CEB4'),
                label=f"{bus_id} 轨迹",
            )

        t_list = targets[bus_id]["t"]
        s_list = targets[bus_id]["s"]
        g_list = targets[bus_id]["in_green"]
        if t_list and s_list:
            green_x, green_y = [], []
            red_x, red_y = [], []
            gray_x, gray_y = [], []
            for tt, ss, ok in zip(t_list, s_list, g_list):
                if ok is True:
                    green_x.append(ss)
                    green_y.append(tt)
                elif ok is False:
                    red_x.append(ss)
                    red_y.append(tt)
                else:
                    gray_x.append(ss)
                    gray_y.append(tt)

            if green_x:
                ax.scatter(green_x, green_y, s=18, color="#2ecc71", alpha=0.7, marker="o", label="TOA 命中绿窗")
            if red_x:
                ax.scatter(red_x, red_y, s=18, color="#e74c3c", alpha=0.7, marker="x", label="TOA 未命中绿窗")
            if gray_x:
                ax.scatter(gray_x, gray_y, s=16, color="#95a5a6", alpha=0.5, marker=".")

    ax.set_xlabel("累计里程 (m)", fontsize=11)
    ax.set_ylabel("仿真时间 (秒)", fontsize=11)
    ax.set_title("时空轨迹与目标到达时刻 (hierarchical)", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", ncol=3, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 时空轨迹图已保存到 {output_path}")


def plot_headway_error_timeline(
    snapshots: List[dict],
    expected_headway: float,
    output_path: str,
) -> None:
    """Plot headway error timeline based on spacetime headways."""
    if not snapshots:
        return
    hier_snaps = [s for s in snapshots if str(s.get("algo")) == "hierarchical"]
    if not hier_snaps:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    H = float(expected_headway)

    pair_data: Dict[str, Dict[str, List[float]]] = {}

    def _ensure(pair_key: str) -> Dict[str, List[float]]:
        if pair_key not in pair_data:
            pair_data[pair_key] = {"t": [], "err": [], "exec": [], "nocand": [], "miss": []}
        return pair_data[pair_key]

    for snap in hier_snaps:
        t = _safe_float(snap.get("time"))
        if t is None:
            continue
        ordered = snap.get("ordered_buses_tail_to_head")
        if not isinstance(ordered, list) or len(ordered) < 2:
            continue
        buses = snap.get("buses", {})
        gaps = snap.get("spacetime_headways_true")
        if not isinstance(gaps, dict):
            gaps = snap.get("spacetime_headways_projected")
        if not isinstance(gaps, dict):
            gaps = snap.get("global_spacetime_gaps")
        if not isinstance(gaps, dict):
            gaps = {}

        def _flags(bus_id: str) -> tuple[bool, bool, bool]:
            exec_issue = False
            no_cand = False
            miss_green = False
            bus = buses.get(bus_id) if isinstance(buses, dict) else None
            if isinstance(bus, dict):
                hp = bus.get("hier_plan")
                if isinstance(hp, dict):
                    exec_mode = str(hp.get("exec_mode", ""))
                    exec_issue = bool(exec_mode and exec_mode != "NORMAL")
                    miss_green = hp.get("toa_in_green_adjusted") is False
                    diag = hp.get("solver_diag")
                    if isinstance(diag, dict):
                        counts = diag.get("candidate_counts")
                        if isinstance(counts, dict):
                            try:
                                total = sum(int(v or 0) for v in counts.values())
                                no_cand = total <= 0
                            except Exception:
                                pass
            return exec_issue, no_cand, miss_green

        for i in range(len(ordered) - 1):
            rear = str(ordered[i])
            front = str(ordered[i + 1])
            h = _safe_float(gaps.get(rear))
            if h is None:
                continue
            entry = _ensure(f"{rear}→{front}")
            entry["t"].append(float(t))
            entry["err"].append(float(h) - H)
            exec_issue, no_cand, miss_green = _flags(rear)
            entry["exec"].append(1.0 if exec_issue else 0.0)
            entry["nocand"].append(1.0 if no_cand else 0.0)
            entry["miss"].append(1.0 if miss_green else 0.0)

        rear = str(ordered[-1])
        front = str(ordered[0])
        h = _safe_float(gaps.get(rear))
        if h is not None:
            entry = _ensure(f"{rear}→{front}")
            entry["t"].append(float(t))
            entry["err"].append(float(h) - H)
            exec_issue, no_cand, miss_green = _flags(rear)
            entry["exec"].append(1.0 if exec_issue else 0.0)
            entry["nocand"].append(1.0 if no_cand else 0.0)
            entry["miss"].append(1.0 if miss_green else 0.0)

    if not pair_data:
        return

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#f39c12']

    label_exec = True
    label_nocand = True
    label_miss = True
    for idx, (pair_key, series) in enumerate(sorted(pair_data.items())):
        times = series["t"]
        errs = series["err"]
        ax.plot(times, errs, linewidth=1.2, alpha=0.9, color=colors[idx % len(colors)], label=pair_key)

        for t_val, e_val, ex, nc, ms in zip(times, errs, series["exec"], series["nocand"], series["miss"]):
            if ex > 0.5:
                ax.scatter([t_val], [e_val], s=24, marker="x", color="#8e44ad", alpha=0.8,
                           label="exec_clamp" if label_exec else None)
                label_exec = False
            if nc > 0.5:
                ax.scatter([t_val], [e_val], s=22, marker="s", facecolors="none", edgecolors="#2c3e50",
                           label="no_candidate" if label_nocand else None)
                label_nocand = False
            if ms > 0.5:
                ax.scatter([t_val], [e_val], s=22, marker="v", color="#e74c3c", alpha=0.7,
                           label="miss_green" if label_miss else None)
                label_miss = False

    ax.axhline(y=0.0, color="#2c3e50", linestyle="--", linewidth=1.2, alpha=0.7, label="error=0")
    ax.set_xlabel("仿真时间 (秒)", fontsize=11)
    ax.set_ylabel("h(s) - H_target (秒)", fontsize=11)
    ax.set_title("时空车头时距误差时间线", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 头时距误差时间线已保存到 {output_path}")


def plot_headway_error_heatmap(
    snapshots: List[dict],
    expected_headway: float,
    output_path: str,
) -> None:
    """Plot space-time heatmap of headway error based on spacetime headways."""
    if not snapshots:
        return
    hier_snaps = [s for s in snapshots if str(s.get("algo")) == "hierarchical"]
    if not hier_snaps:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    H = float(expected_headway)

    xs: List[float] = []
    ys: List[float] = []
    errs: List[float] = []
    exec_x: List[float] = []
    exec_y: List[float] = []
    no_x: List[float] = []
    no_y: List[float] = []
    miss_x: List[float] = []
    miss_y: List[float] = []

    for snap in hier_snaps:
        t = _safe_float(snap.get("time"))
        if t is None:
            continue
        ordered = snap.get("ordered_buses_tail_to_head")
        if not isinstance(ordered, list) or len(ordered) < 2:
            continue
        buses = snap.get("buses", {})
        gaps = snap.get("spacetime_headways_true")
        if not isinstance(gaps, dict):
            gaps = snap.get("spacetime_headways_projected")
        if not isinstance(gaps, dict):
            gaps = snap.get("global_spacetime_gaps")
        if not isinstance(gaps, dict):
            gaps = {}

        def _mark(bus_id: str, x: float, y: float):
            bus = buses.get(bus_id) if isinstance(buses, dict) else None
            if not isinstance(bus, dict):
                return
            hp = bus.get("hier_plan")
            if not isinstance(hp, dict):
                return
            exec_mode = str(hp.get("exec_mode", ""))
            if exec_mode and exec_mode != "NORMAL":
                exec_x.append(x)
                exec_y.append(y)
            if hp.get("toa_in_green_adjusted") is False:
                miss_x.append(x)
                miss_y.append(y)
            diag = hp.get("solver_diag")
            if isinstance(diag, dict):
                counts = diag.get("candidate_counts")
                if isinstance(counts, dict):
                    try:
                        total = sum(int(v or 0) for v in counts.values())
                        if total <= 0:
                            no_x.append(x)
                            no_y.append(y)
                    except Exception:
                        pass

        for i in range(len(ordered) - 1):
            rear = str(ordered[i])
            h = _safe_float(gaps.get(rear))
            if h is None:
                continue
            bus = buses.get(rear) if isinstance(buses, dict) else None
            if not isinstance(bus, dict):
                continue
            s = _safe_float(bus.get("dist_driven"))
            if s is None:
                continue
            xs.append(float(s))
            ys.append(float(t))
            errs.append(float(h) - H)
            _mark(rear, float(s), float(t))

        rear = str(ordered[-1])
        h = _safe_float(gaps.get(rear))
        if h is not None:
            bus = buses.get(rear) if isinstance(buses, dict) else None
            if isinstance(bus, dict):
                s = _safe_float(bus.get("dist_driven"))
                if s is not None:
                    xs.append(float(s))
                    ys.append(float(t))
                    errs.append(float(h) - H)
                    _mark(rear, float(s), float(t))

    if not xs:
        return

    abs_err = sorted(abs(e) for e in errs)
    idx = int(len(abs_err) * 0.95) - 1
    idx = max(0, min(idx, len(abs_err) - 1))
    vmax = max(1.0, abs_err[idx])

    fig, ax = plt.subplots(figsize=(12, 7))
    sc = ax.scatter(xs, ys, c=errs, cmap="coolwarm", vmin=-vmax, vmax=vmax, s=14, alpha=0.8)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("h(s) - H_target (秒)")

    if exec_x:
        ax.scatter(exec_x, exec_y, s=18, marker="x", color="#8e44ad", alpha=0.8, label="exec_clamp")
    if no_x:
        ax.scatter(no_x, no_y, s=18, marker="s", facecolors="none", edgecolors="#2c3e50", label="no_candidate")
    if miss_x:
        ax.scatter(miss_x, miss_y, s=18, marker="v", color="#e74c3c", alpha=0.7, label="miss_green")

    ax.set_xlabel("累计里程 (m)", fontsize=11)
    ax.set_ylabel("仿真时间 (秒)", fontsize=11)
    ax.set_title("时空车头时距误差热图", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 头时距误差热图已保存到 {output_path}")


def generate_algo_io_plots(
    algo_io_path: str,
    output_dir: str = "results",
    min_speed: float = 2.78,
    max_speed: float = 5.56,
    expected_headway: float = 0.0,
) -> None:
    """
    从 results/algo_io.jsonl 生成算法输入/输出诊断图表。

    生成：
      - algoio_speed_guidance.png: 实际速度 vs 推荐速度 vs 已设置最大速度
      - algoio_input_availability.png: 输入数据可用性诊断
      - algoio_input_details.png: 输入数据详情（路段长度、信号灯配时）
      - algoio_tl_actions.png: 信号灯控制动作（若存在）
      - algoio_effectiveness.png: 速度引导效果评估
      - algoio_strategy_timeline.png: 算法策略时间线
      - algoio_hier_feasibility.png: Hierarchical 可行性/绿窗命中/执行夹紧诊断（若存在）
      - algoio_data_unavailability_trajectory.png: 基于真实位置的“数据回退/缺失”轨迹热区图（若包含 x/y）
      - algoio_spacetime_trajectory.png: 时空轨迹 + target_toa 位置
      - algoio_headway_error_timeline.png: 时空车头时距误差时间线
      - algoio_headway_error_heatmap.png: 时空车头时距误差热图
    """
    snapshots = _load_algo_io_jsonl(algo_io_path)
    if not snapshots:
        print(f"[Visualization] 未找到或无法加载 {algo_io_path}，跳过算法IO诊断图")
        return

    # Default to the directory containing algo_io.jsonl (timestamped run folder).
    if not output_dir or str(output_dir).strip() == "results":
        try:
            output_dir = os.path.dirname(os.path.abspath(str(algo_io_path)))
        except Exception:
            output_dir = "results"

    os.makedirs(output_dir, exist_ok=True)

    def _safe_plot(fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except Exception as e:
            print(f"[Visualization] {getattr(fn, '__name__', 'plot')} skipped: {e}")

    _safe_plot(
        plot_algo_speed_guidance,
        snapshots,
        min_speed=float(min_speed),
        max_speed=float(max_speed),
        output_path=os.path.join(output_dir, "algoio_speed_guidance.png"),
    )
    _safe_plot(
        plot_algo_input_availability,
        snapshots,
        output_path=os.path.join(output_dir, "algoio_input_availability.png"),
    )
    _safe_plot(
        plot_algo_input_details,
        snapshots,
        output_path=os.path.join(output_dir, "algoio_input_details.png"),
    )
    _safe_plot(
        plot_algo_tl_actions,
        snapshots,
        output_path=os.path.join(output_dir, "algoio_tl_actions.png"),
    )
    _safe_plot(
        plot_speed_guidance_effectiveness,
        snapshots,
        output_path=os.path.join(output_dir, "algoio_effectiveness.png"),
    )
    _safe_plot(
        plot_algorithm_strategy_timeline,
        snapshots,
        output_path=os.path.join(output_dir, "algoio_strategy_timeline.png"),
    )
    _safe_plot(
        plot_hierarchical_feasibility,
        snapshots,
        output_path=os.path.join(output_dir, "algoio_hier_feasibility.png"),
    )
    _safe_plot(
        plot_spacetime_trajectory,
        snapshots,
        output_path=os.path.join(output_dir, "algoio_spacetime_trajectory.png"),
    )
    _safe_plot(
        plot_headway_error_timeline,
        snapshots,
        expected_headway=float(expected_headway),
        output_path=os.path.join(output_dir, "algoio_headway_error_timeline.png"),
    )
    _safe_plot(
        plot_headway_error_heatmap,
        snapshots,
        expected_headway=float(expected_headway),
        output_path=os.path.join(output_dir, "algoio_headway_error_heatmap.png"),
    )
    _safe_plot(
        plot_horizon_integrity,
        snapshots,
        total_loop_length=1067.0,
        output_path=os.path.join(output_dir, "algoio_horizon_integrity.png"),
    )
    _safe_plot(
        plot_algo_data_unavailability_trajectory,
        snapshots,
        output_path=os.path.join(output_dir, "algoio_data_unavailability_trajectory.png"),
        net_xml_path=_guess_net_xml_path(output_dir),
    )


def plot_headway_timeline(headway_data: Dict, expected_headway: float, 
                          output_path: str = "results/headway_timeline.png"):
    """
    绘制车头时距时间线
    
    Args:
        headway_data: 按站点分组的时距数据
        expected_headway: 期望时距
        output_path: 输出路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for idx, (station_id, headways) in enumerate(headway_data.items()):
        if not headways:
            continue
            
        x = list(range(1, len(headways) + 1))
        y = [h['headway'] for h in headways]
        
        ax.plot(x, y, 'o-', color=colors[idx % len(colors)], 
                label=f'站点 {station_id}', linewidth=2, markersize=8)
        
    ax.axhline(y=expected_headway, color='green', linestyle='--', 
               linewidth=2, label=f'期望时距 ({expected_headway}s)')
    
    ax.set_xlabel('到达序号', fontsize=12)
    ax.set_ylabel('车头时距 (秒)', fontsize=12)
    ax.set_title('各站点车头时距变化', fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] 车头时距图已保存到 {output_path}")


def plot_realtime_headway(collector, expected_headway: float,
                          output_path: str = "results/realtime_headway.png"):
    """
    绘制实时车头时距时间线

    Args:
        collector: MetricsCollector 实例
        expected_headway: 期望时距 (秒)
        output_path: 输出路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if not collector.realtime_headways:
        print("[Visualization] 无实时车头时距数据，跳过")
        return

    # 按车辆对分组（只绘制相邻对，排除环回 head->tail）
    by_pair: Dict[str, List] = {}
    for hw in collector.realtime_headways:
        pair_key = f"{hw.rear_bus}→{hw.front_bus}"
        if pair_key not in ("bus_2→bus_1", "bus_3→bus_2"):
            continue
        by_pair.setdefault(pair_key, []).append(hw)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

    # Panel 1: 真实时空车头时距(实线) + 投影时距(虚线)
    ax1 = axes[0]
    station_marker_added = False
    for idx, (pair_key, hws) in enumerate(sorted(by_pair.items())):
        times = [hw.time for hw in hws]
        true_gaps = [hw.spacetime_headway if hw.spacetime_headway >= 0 else 9999.0 for hw in hws]
        proj_gaps = [getattr(hw, "projected_headway", -1.0) if getattr(hw, "projected_headway", -1.0) >= 0 else 9999.0 for hw in hws]

        valid_true = [(t, g) for t, g in zip(times, true_gaps) if g < 9999]
        if valid_true:
            t_vals, g_vals = zip(*valid_true)
            ax1.plot(
                t_vals,
                g_vals,
                linewidth=1.2,
                alpha=0.85,
                color=colors[idx % len(colors)],
                label=pair_key,
            )

        # 标注“站点锚点”回退（当轨迹不足时，以站点通过时刻差作为真实 headway）
        station_pts = [
            (float(hw.time), float(hw.spacetime_headway))
            for hw in hws
            if getattr(hw, "headway_source", "") == "station" and float(getattr(hw, "spacetime_headway", -1.0)) >= 0.0
        ]
        if station_pts:
            t_s, g_s = zip(*station_pts)
            ax1.scatter(
                t_s,
                g_s,
                s=18,
                marker="x",
                alpha=0.9,
                color=colors[idx % len(colors)],
                label="station_fallback" if not station_marker_added else None,
            )
            station_marker_added = True

        valid_proj = [(t, g) for t, g in zip(times, proj_gaps) if g < 9999]
        if valid_proj:
            t_vals, g_vals = zip(*valid_proj)
            ax1.plot(
                t_vals,
                g_vals,
                linewidth=1.0,
                alpha=0.45,
                linestyle="--",
                color=colors[idx % len(colors)],
                label=f"{pair_key} (proj)",
            )

    ax1.axhline(y=expected_headway, color='green', linestyle='--',
               linewidth=2, alpha=0.7, label=f'期望时距 ({expected_headway}s)')
    ax1.set_ylabel('车头时距 (秒)', fontsize=11)
    ax1.set_title('实时车头时距 - 真实时空时距(实线) vs 投影时距(虚线)', fontsize=12)
    ax1.legend(loc='upper right', ncol=3, fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, max(300, expected_headway * 3))

    # Panel 2: 空间间隔 (distance_gap)
    ax2 = axes[1]
    for idx, (pair_key, hws) in enumerate(sorted(by_pair.items())):
        times = [hw.time for hw in hws]
        dist_gaps = [hw.distance_gap for hw in hws]
        ax2.plot(times, dist_gaps, linewidth=1.2, alpha=0.8,
                color=colors[idx % len(colors)], label=pair_key)

    ax2.set_xlabel('仿真时间 (秒)', fontsize=11)
    ax2.set_ylabel('空间间隔 (米)', fontsize=11)
    ax2.set_title('实时车头时距 - 空间间隔 (前后车累计行驶距离之差)', fontsize=12)
    ax2.legend(loc='upper right', ncol=3, fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('实时车头时距变化', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] 实时车头时距图已保存到 {output_path}")


def plot_speed_profile(speed_histories: Dict[str, List[tuple]], 
                       output_path: str = "results/speed_profile.png"):
    """
    绘制速度时序图
    
    Args:
        speed_histories: {bus_id: [(time, speed), ...]}
        output_path: 输出路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    colors = {'bus_1': '#FF6B6B', 'bus_2': '#4ECDC4', 'bus_3': '#45B7D1'}
    
    for bus_id, history in speed_histories.items():
        if not history:
            continue
            
        times = [h[0] for h in history]
        speeds = [h[1] * 3.6 for h in history]  # 转换为 km/h
        
        color = colors.get(bus_id, '#96CEB4')
        ax.plot(times, speeds, color=color, label=bus_id, linewidth=1, alpha=0.8)
        
    ax.axhline(y=10, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    ax.axhline(y=20, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    ax.fill_between([0, max(times) if speed_histories else 100], 10, 20, 
                    alpha=0.1, color='green', label='目标速度范围')
    
    ax.set_xlabel('仿真时间 (秒)', fontsize=12)
    ax.set_ylabel('速度 (km/h)', fontsize=12)
    ax.set_title('公交车速度变化曲线', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 50)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] 速度曲线图已保存到 {output_path}")


def plot_stop_distribution(stop_counts: Dict[str, int],
                           output_path: str = "results/stop_distribution.png",
                           title: str = "各公交车停车次数统计"):
    """
    绘制停车次数分布图
    
    Args:
        stop_counts: {bus_id: count}
        output_path: 输出路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    bus_ids = list(stop_counts.keys())
    counts = list(stop_counts.values())
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1'][:len(bus_ids)]
    
    bars = ax.bar(bus_ids, counts, color=colors, edgecolor='white', linewidth=2)
    
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_xlabel('公交车', fontsize=12)
    ax.set_ylabel('停车次数', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] 停车分布图已保存到 {output_path}")


def plot_stop_locations_map(collector: 'MetricsCollector', net_xml_path: Optional[str], 
                            output_path: str = "results/stop_locations_map.png"):
    """
    绘制所有停车事件的地理位置分布 (聚合散点图)
    逻辑：对同一辆车在邻近位置(如20米内)的多次停车进行聚合，显示数字标记。
    
    Args:
        collector: 采集器实例
        net_xml_path: net.xml 路径 (用于背景路网)
        output_path: 输出文件路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. 收集所有停止点
    raw_stops = [] # (x, y, duration, bus_id)
    bus_colors = {'bus_1': '#e74c3c', 'bus_2': '#3498db', 'bus_3': '#9b59b6'} 
    
    for bus_id, state in collector.buses.items():
        if not hasattr(state, "stop_events"):
            continue
        for ev in state.stop_events:
            if "x" in ev and ev["x"] is not None:
                raw_stops.append({
                    "x": ev["x"],
                    "y": ev["y"],
                    "duration": ev.get("duration", 0.0),
                    "bus_id": bus_id
                })
    
    if not raw_stops:
        print("[Visualization] 无停车位置数据，跳过停车地图绘制")
        return

    # 2. 空间聚合 (简单的基于距离的聚类)
    # clusters: {(bus_id, cluster_idx): {x_sum, y_sum, count, max_dur, points}}
    clusters = []
    
    # Simple online clustering
    threshold_sq = 15.0 * 15.0 # 15米判定为同一地点
    
    for p in raw_stops:
        # Try to find an existing cluster for this bus
        found = False
        for c in clusters:
            if c["bus_id"] != p["bus_id"]:
                continue
            dist_sq = (c["x"] - p["x"])**2 + (c["y"] - p["y"])**2
            if dist_sq < threshold_sq:
                # Merge
                c["x"] = (c["x"] * c["count"] + p["x"]) / (c["count"] + 1)
                c["y"] = (c["y"] * c["count"] + p["y"]) / (c["count"] + 1)
                c["count"] += 1
                c["max_dur"] = max(c["max_dur"], p["duration"])
                c["total_dur"] += p["duration"]
                found = True
                break
        
        if not found:
            clusters.append({
                "bus_id": p["bus_id"],
                "x": p["x"],
                "y": p["y"],
                "count": 1,
                "max_dur": p["duration"],
                "total_dur": p["duration"]
            })

    fig, ax = plt.subplots(figsize=(12, 12))
    
    # 3. 绘制背景路网
    if net_xml_path and os.path.exists(net_xml_path):
        shapes = _load_net_polylines(net_xml_path)
        from matplotlib.collections import LineCollection
        lc = LineCollection(shapes, colors='#bdc3c7', linewidths=1.0, alpha=0.5, zorder=1)
        ax.add_collection(lc)
    
    # 4. 绘制聚合点
    sorted_clusters = sorted(clusters, key=lambda c: c["count"]) # small dots behind large ones? No, large counts last.
    
    for c in sorted_clusters:
        bx, by = c["x"], c["y"]
        count = c["count"]
        dur = c["max_dur"]
        color = bus_colors.get(c["bus_id"], "#95a5a6")
        
        # Circle size represents max duration (wait time)
        size = 50 + min(dur, 120) * 2
        
        # Alpha depends on count importance? Or consistent?
        ax.scatter(bx, by, s=size, c=color, alpha=0.7, edgecolors='white', zorder=10)
        
        # Annotation: Count number
        if count > 1:
            ax.text(bx, by, str(count), fontsize=9, color='white', ha='center', va='center', fontweight='bold', zorder=11)
            # Offset text slightly? No, center is fine for circle.
        
    
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=c, label=bid, markersize=10)
        for bid, c in bus_colors.items() if bid in collector.buses
    ]
    ax.legend(handles=legend_elements, loc='upper right', title="车辆 (数字=该处停车次数)")
        
    ax.set_title(f"停车热点分布 (距离<15m聚合)\n圆大小=单次最大停留时长, 数字=累计停车次数", fontsize=14)
    ax.axis('equal')
    ax.grid(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] 聚合停车分布地图已保存到 {output_path}")


def plot_comprehensive_radar(report: Dict, 
                             output_path: str = "results/comprehensive_radar.png"):
    """
    绘制综合评价雷达图
    
    Args:
        report: 评价报告
        output_path: 输出路径
    """
    import numpy as np
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 提取指标并归一化
    headway_deviation = report['headway']['mean_absolute_deviation']
    headway_std = report['headway']['std']
    stop_counts = report.get('intersection_stop_counts') or report.get('unplanned_stop_counts') or report.get('stop_counts', {})
    avg_stop_count = sum(stop_counts.values()) / max(len(stop_counts), 1)

    tl_section = report.get('traffic_light', {})
    # 优先使用“绿波/不停车通过率”，否则回退到旧的“通过瞬间为绿灯比例”
    green_rate = float(tl_section.get('green_wave_rate', tl_section.get('green_rate', 0.0))) * 100
    
    # 归一化到0-100分 (分数越高越好)
    headway_score = max(0, 100 - headway_deviation * 2)  # 偏差越小分数越高
    std_score = max(0, 100 - headway_std * 2)  # 标准差越小分数越高
    stop_score = max(0, 100 - avg_stop_count * 2)  # 停车次数越少分数越高
    green_score = green_rate  # 绿灯通过率直接作为分数
    
    categories = ['时距准确性', '时距稳定性', '平顺性', '绿波效率']
    values = [headway_score, std_score, stop_score, green_score]
    
    # Radar chart (cartesian implementation).
    # NOTE: We avoid Matplotlib polar projection here because some environments (WSL/containers
    # without /dev/shm) may crash inside OpenMP when creating polar axes.
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    values_closed = list(values) + values[:1]
    angles_closed = list(angles) + angles[:1]

    xs = [float(v) * math.cos(float(a)) for v, a in zip(values_closed, angles_closed)]
    ys = [float(v) * math.sin(float(a)) for v, a in zip(values_closed, angles_closed)]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal", adjustable="box")

    # Grid circles
    for r in [20, 40, 60, 80, 100]:
        circ = plt.Circle((0, 0), r, color="#95a5a6", fill=False, alpha=0.18, linewidth=1.0)
        ax.add_patch(circ)
        ax.text(r, 0, f"{r}", fontsize=8, color="#7f8c8d", ha="left", va="bottom")

    # Axes + labels
    for cat, a in zip(categories, angles):
        ax.plot([0, 100 * math.cos(a)], [0, 100 * math.sin(a)], color="#95a5a6", alpha=0.25, linewidth=1.0)
        ax.text(115 * math.cos(a), 115 * math.sin(a), cat, fontsize=11, ha="center", va="center")

    ax.fill(xs, ys, color="#4ECDC4", alpha=0.25)
    ax.plot(xs, ys, "o-", linewidth=2, color="#4ECDC4", markersize=8)

    # Value labels
    for v, a in zip(values, angles):
        ax.text(
            (v + 8) * math.cos(a),
            (v + 8) * math.sin(a),
            f"{v:.1f}",
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
        )

    ax.set_xlim(-125, 125)
    ax.set_ylim(-125, 125)
    ax.axis("off")
    ax.set_title("综合评价雷达图", fontsize=14, pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] 综合评价雷达图已保存到 {output_path}")


def plot_headway_histogram(headways: List[float], expected_headway: float,
                           output_path: str = "results/headway_histogram.png"):
    """
    绘制车头时距分布直方图
    
    Args:
        headways: 所有时距值列表
        expected_headway: 期望时距
        output_path: 输出路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Pre-process data
    simple_mode = False
    all_values = []
    data_by_pair = defaultdict(list)
    detailed_points = []  # (station_id, headway, pair_label)

    if isinstance(headways, list):
        simple_mode = True
        all_values = headways
    elif isinstance(headways, dict):
        # Flatten by_station dict: {station: [{from, to, headway, ...}]}
        for station_id, entries in headways.items():
            for e in entries:
                h = e['headway']
                pair = f"{e['from_bus']}->{e['to_bus']}"
                all_values.append(h)
                data_by_pair[pair].append(h)
                detailed_points.append((station_id, h, pair))
    
    if not all_values:
        print("[Visualization] 没有时距数据，跳过直方图")
        return

    # Sort pairs for consistent coloring
    sorted_pairs = sorted(data_by_pair.keys())
    
    # Plotting
    if simple_mode:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(all_values, bins=15, color='#4ECDC4', edgecolor='white', linewidth=1.5, alpha=0.7)
        ax.axvline(x=expected_headway, color='green', linestyle='--', linewidth=2, label=f'Expected ({expected_headway}s)')
        # Global mean
        mean_val = sum(all_values)/len(all_values)
        ax.axvline(x=mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean ({mean_val:.1f}s)')
        
        ax.set_xlabel('Headway (s)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Headway Distribution (Aggregated)', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        # Complex mode: Subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))
        
        # 1. Stacked Histogram
        hist_data = [data_by_pair[p] for p in sorted_pairs]
        ax1.hist(hist_data, bins=15, stacked=True, label=sorted_pairs, edgecolor='white', alpha=0.8)
        ax1.axvline(x=expected_headway, color='green', linestyle='--', linewidth=2, label=f'Expected ({expected_headway}s)')
        mean_val = sum(all_values)/len(all_values)
        ax1.axvline(x=mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean ({mean_val:.1f}s)')
        
        ax1.set_xlabel('Headway (s)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Headway Distribution by Vehicle Pair')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Scatter Plot by Station
        unique_stations = sorted(list(set(p[0] for p in detailed_points)))
        station_map = {s: i for i, s in enumerate(unique_stations)}
        
        # Color map
        colors = plt.cm.get_cmap('tab10', len(sorted_pairs))
        pair_color_map = {p: colors(i) for i, p in enumerate(sorted_pairs)}

        for station_id, h, pair in detailed_points:
            x_idx = station_map[station_id]
            ax2.scatter(x_idx, h, color=pair_color_map[pair], alpha=0.7, s=50)
        
        # Custom legend for scatter
        from matplotlib.lines import Line2D
        custom_lines = [Line2D([0], [0], marker='o', color='w', markerfacecolor=pair_color_map[p], markersize=10) for p in sorted_pairs]
        ax2.legend(custom_lines, sorted_pairs, loc='upper right')

        ax2.set_xticks(range(len(unique_stations)))
        ax2.set_xticklabels(unique_stations, rotation=45, ha='right')
        ax2.axhline(y=expected_headway, color='green', linestyle='--', alpha=0.5)
        ax2.set_ylabel('Headway (s)')
        ax2.set_title('Headway Detail by Station & Pair')
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] Enhanced headway histogram saved to {output_path}")


def plot_stop_events_timeline(collector, output_path: str = "results/stop_events_timeline.png"):
    """绘制停车事件时间线（时间-车辆轴，标注原因与环境）。"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    events = getattr(collector, "stop_events", None) or []
    if not events:
        print("[Visualization] 无停车事件数据，跳过 stop_events_timeline")
        return

    bus_ids = sorted({str(e.bus_id) for e in events}, key=_bus_sort_key)
    bus_to_y = {bus_id: idx for idx, bus_id in enumerate(bus_ids)}

    reason_styles = {
        "planned_stop": {"color": "#3498db", "marker": "s", "label": "planned_stop"},
        "red_light": {"color": "#e74c3c", "marker": "o", "label": "red_light"},
        "car_following": {"color": "#f39c12", "marker": "^", "label": "car_following"},
        "unknown": {"color": "#7f8c8d", "marker": "x", "label": "unknown"},
    }
    reason_offsets = {
        "planned_stop": -0.18,
        "red_light": 0.0,
        "car_following": 0.18,
        "unknown": 0.36,
    }
    reason_code = {
        "planned_stop": "P",
        "red_light": "R",
        "car_following": "F",
        "unknown": "U",
    }

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1 = axes[0]
    show_labels = len(events) <= 200
    counts_by_reason = defaultdict(int)
    for ev in events:
        y = bus_to_y.get(str(ev.bus_id), 0)
        reason = str(ev.reason)
        if reason not in reason_styles:
            reason = "unknown"
        style = reason_styles[reason]
        color = style["color"]
        marker = style["marker"]
        y = y + float(reason_offsets.get(reason, 0.0))
        size = 30
        if ev.tls_dist is not None:
            size = max(20, min(80, 80 - float(ev.tls_dist) * 0.15))
        ax1.scatter([ev.time], [y], c=color, s=size, marker=marker, alpha=0.85, edgecolors="black", linewidths=0.2)
        counts_by_reason[reason] += 1
        if show_labels:
            label = reason_code.get(reason, "U")
            if reason == "planned_stop" and ev.stop_id:
                label = f"{label}:{ev.stop_id}"
            elif reason == "red_light" and ev.tls_id:
                label = f"{label}:{ev.tls_id}"
            elif reason == "car_following" and ev.front_gap is not None:
                label = f"{label}:{float(ev.front_gap):.1f}m"
            ax1.text(float(ev.time), float(y) + 0.08, label, fontsize=7, color=color, alpha=0.9)

    ax1.set_yticks(list(bus_to_y.values()))
    ax1.set_yticklabels(bus_ids)
    ax1.set_ylabel("公交车")
    ax1.set_title(f"停车事件时间线（总计 {len(events)} 次，颜色/形状=原因）")
    ax1.set_ylim(-0.6, max(0.6, len(bus_ids) - 0.4))
    ax1.grid(True, alpha=0.3)
    legend_handles = []
    for reason, style in reason_styles.items():
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker=style["marker"],
                color="w",
                markerfacecolor=style["color"],
                markeredgecolor="#333333",
                markersize=8,
                label=f"{style['label']} ({counts_by_reason.get(reason, 0)})",
            )
        )
    ax1.legend(handles=legend_handles, loc="upper right", ncol=2, fontsize=9)

    ax2 = axes[1]
    for reason, style in reason_styles.items():
        times = [ev.time for ev in events if str(ev.reason) == reason]
        dists = [ev.tls_dist if ev.tls_dist is not None else -1 for ev in events if str(ev.reason) == reason]
        if times:
            ax2.scatter(times, dists, c=style["color"], s=20, alpha=0.7, label=reason, marker=style["marker"])

    ax2.axhline(y=0, color="#bdc3c7", linestyle="--", linewidth=1)
    ax2.set_xlabel("仿真时间 (秒)")
    ax2.set_ylabel("与最近TLS距离 (m)")
    ax2.set_title("停车时与路口距离分布（-1 表示无TLS信息）")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 停车事件时间线已保存到 {output_path}")


def plot_stop_events_reason(collector, output_path: str = "results/stop_events_reason.png"):
    """绘制停车事件原因统计。"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    stats = collector.get_stop_event_stats()
    by_reason = stats.get("by_reason", {})
    if not by_reason:
        print("[Visualization] 无停车事件原因数据，跳过 stop_events_reason")
        return

    labels = list(by_reason.keys())
    values = [by_reason[k] for k in labels]
    colors = [
        "#3498db" if k == "planned_stop"
        else "#e74c3c" if k == "red_light"
        else "#f39c12" if k == "car_following"
        else "#7f8c8d"
        for k in labels
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values, color=colors, alpha=0.85)
    ax.set_ylabel("次数")
    ax.set_title("停车事件原因统计")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 停车事件原因图已保存到 {output_path}")


def plot_stop_events_histogram(
    collector,
    output_path: str = "results/stop_events_histogram.png",
    bin_size: float = 60.0,
):
    """绘制停车次数时间分箱直方图。"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    events = getattr(collector, "stop_events", None) or []
    if not events:
        print("[Visualization] 无停车事件数据，跳过 stop_events_histogram")
        return

    times = [float(ev.time) for ev in events]
    t_min = min(times)
    t_max = max(times)
    if t_max <= t_min:
        t_max = t_min + float(bin_size)

    start = math.floor(t_min / bin_size) * bin_size
    end = math.ceil(t_max / bin_size) * bin_size
    num_bins = max(1, int(round((end - start) / bin_size)))

    reasons = ["planned_stop", "red_light", "car_following", "unknown"]
    reason_colors = {
        "planned_stop": "#3498db",
        "red_light": "#e74c3c",
        "car_following": "#f39c12",
        "unknown": "#7f8c8d",
    }
    counts = {r: [0] * num_bins for r in reasons}

    for ev in events:
        idx = int((float(ev.time) - start) // bin_size)
        idx = min(max(idx, 0), num_bins - 1)
        reason = str(ev.reason)
        if reason not in counts:
            reason = "unknown"
        counts[reason][idx] += 1

    centers = [start + (i + 0.5) * bin_size for i in range(num_bins)]
    width = bin_size * 0.9

    fig, ax = plt.subplots(figsize=(14, 6))
    bottom = [0] * num_bins
    for reason in reasons:
        vals = counts[reason]
        if any(v > 0 for v in vals):
            ax.bar(centers, vals, width=width, bottom=bottom, color=reason_colors[reason], label=reason, alpha=0.85)
            bottom = [b + v for b, v in zip(bottom, vals)]

    ax.set_xlabel("仿真时间 (秒)")
    ax.set_ylabel("停车次数")
    ax.set_title(f"停车次数时间分箱统计（{int(bin_size)}s / bin）")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] 停车事件直方图已保存到 {output_path}")


def plot_control_tracking(collector, output_path: str = "results/control_tracking.png"):
    """
    绘制控制跟踪图：实际速度 vs 指令速度 vs 路段限速
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    bus_ids = sorted(list(collector.buses.keys()))
    if not bus_ids:
        return

    fig, axes = plt.subplots(len(bus_ids), 1, figsize=(12, 4 * len(bus_ids)), sharex=True)
    if len(bus_ids) == 1:
        axes = [axes]
        
    for ax, bus_id in zip(axes, bus_ids):
        history = collector.get_control_history(bus_id)
        if not history:
            continue
            
        times = [log.time for log in history]
        cmd_speeds = [log.cmd_speed * 3.6 for log in history] # m/s to km/h
        road_limits = [log.road_speed_limit * 3.6 for log in history]
        
        # Use speed history as actual speed trace.
        speed_hist = collector.get_speed_history(bus_id)
        
        stimes = [s[0] for s in speed_hist]
        sspeeds = [s[1] * 3.6 for s in speed_hist]
        
        ax.plot(stimes, sspeeds, label='实际速度', color='#2c3e50', linewidth=1.5)
        ax.plot(times, cmd_speeds, label='指令速度', color='#e67e22', linestyle='--', linewidth=1.5)
        
        # Plot road limit as filled area or line
        # Filter out -1 limits
        valid_limits = [(t, l) for t, l in zip(times, road_limits) if l > 0]
        if valid_limits:
            ltimes, lvals = zip(*valid_limits)
            ax.plot(ltimes, lvals, label='路段限速', color='#c0392b', linestyle=':', alpha=0.6)
            
        ax.set_ylabel(f'{bus_id}\n速度 (km/h)')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        
    axes[-1].set_xlabel('仿真时间 (秒)')
    fig.suptitle('速度控制跟踪 (实际 vs 指令)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] 控制跟踪图已保存到 {output_path}")


def plot_tls_interaction(collector, output_path: str = "results/tls_interaction.png"):
    """
    绘制信号灯交互图：距离路口距离 vs 时间 (颜色表示红绿灯状态)
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    bus_ids = sorted(list(collector.buses.keys()))
    if not bus_ids:
        return

    fig, axes = plt.subplots(len(bus_ids), 1, figsize=(12, 3 * len(bus_ids)), sharex=True)
    if len(bus_ids) == 1:
        axes = [axes]
        
    state_colors = {
        'r': '#e74c3c', # Red
        'y': '#f1c40f', # Yellow
        'g': '#2ecc71', # Green
        'G': '#2ecc71', # Green (priority)
        'u': '#95a5a6'  # Unknown
    }
        
    for ax, bus_id in zip(axes, bus_ids):
        history = collector.get_control_history(bus_id)
        if not history:
            continue
            
        times = []
        dists = []
        colors = []
        
        for log in history:
            if log.dist_to_tls < 0 or log.dist_to_tls > 500: # Filter out far/invalid
                continue
            
            times.append(log.time)
            dists.append(log.dist_to_tls)
            
            # Simple color mapping based on first char of state
            state_char = str(log.tls_state)[0].lower() if log.tls_state else 'u'
            if 'g' in state_char: c = state_colors['g']
            elif 'r' in state_char: c = state_colors['r']
            elif 'y' in state_char: c = state_colors['y']
            else: c = state_colors['u']
            colors.append(c)
            
        if times:
            ax.scatter(times, dists, c=colors, s=10, alpha=0.6)
            
        ax.set_ylabel(f'{bus_id}\n距离路口 (m)')
        ax.invert_yaxis() # Distance decreases as we approach
        ax.grid(True, alpha=0.3)
        
    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=state_colors['g'], label='绿灯'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=state_colors['r'], label='红灯'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=state_colors['y'], label='黄灯')
    ]
    axes[0].legend(handles=legend_elements, loc='upper right')
        
    axes[-1].set_xlabel('仿真时间 (秒)')
    fig.suptitle('信号灯交互 (距离 vs 状态)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] 信号灯交互图已保存到 {output_path}")


def generate_all_plots(collector, output_dir: str = "results"):
    """
    生成所有可视化图表
    
    Args:
        collector: MetricsCollector 实例
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    report = collector.generate_report()
    headway_stats = collector.calculate_headway_stats()
    
    # 1. 车头时距时间线
    plot_headway_timeline(
        headway_stats['by_station'],
        collector.expected_headway,
        os.path.join(output_dir, "headway_timeline.png")
    )
    
    # 2. 速度曲线
    speed_histories = {bus_id: collector.get_speed_history(bus_id) 
                       for bus_id in collector.buses.keys()}
    plot_speed_profile(
        speed_histories,
        os.path.join(output_dir, "speed_profile.png")
    )
    
    # 3. 停车分布（交叉口按 TLS pass 计数）
    plot_stop_distribution(
        collector.get_intersection_stop_counts(),
        os.path.join(output_dir, "stop_distribution.png"),
        title="各公交车交叉口停车次数统计（按TLS pass）"
    )

    # 3.1 停车事件原因 + 时间线
    plot_stop_events_reason(
        collector,
        os.path.join(output_dir, "stop_events_reason.png")
    )
    plot_stop_events_timeline(
        collector,
        os.path.join(output_dir, "stop_events_timeline.png")
    )
    plot_stop_events_histogram(
        collector,
        os.path.join(output_dir, "stop_events_histogram.png")
    )
    
    # 4. 综合雷达图
    plot_comprehensive_radar(
        report,
        os.path.join(output_dir, "comprehensive_radar.png")
    )
    
    # 5. 时距直方图
    plot_headway_histogram(
        headway_stats['by_station'],
        collector.expected_headway,
        os.path.join(output_dir, "headway_histogram.png")
    )

    # 6. 控制跟踪图 (NEW)
    plot_control_tracking(
        collector,
        os.path.join(output_dir, "control_tracking.png")
    )

    # 7. 信号灯交互图 (NEW)
    plot_tls_interaction(
        collector,
        os.path.join(output_dir, "tls_interaction.png")
    )

    # 8. 实时车头时距图 (NEW)
    plot_realtime_headway(
        collector,
        collector.expected_headway,
        os.path.join(output_dir, "realtime_headway.png")
    )

    # 9. 停车位置分布图 (NEW)
    plot_stop_locations_map(
        collector,
        _guess_net_xml_path(output_dir),
        os.path.join(output_dir, "stop_locations_map.png")
    )

    print(f"[Visualization] 所有图表已生成到 {output_dir}/")

def plot_horizon_integrity(snapshots: List[dict], total_loop_length: float = 1067.0, output_path: str = "results/horizon_integrity.png") -> None:
    """
    可视化视距完整性（使用真实累计行驶距离）：
    Refined: Use 'dist_driven' (cumulative odometer) if available, fallback to approximation.
    
    1. 轨迹图 + 视距覆盖范围 (Time-Space Diagram)
       - X轴: 时间
       - Y轴: 累计行驶距离 (Odometer)
       - 绘制车辆的时空轨迹，线条连续上升（不回绕）
       - 阴影: [y, y + effective_horizon]
    
    2. 视距长度 vs 赛道位置 (Horizon vs Loop Position)
       - X轴: 赛道位置 (pos % total_loop_length)
       - Y轴: 有效视距长度
       - 这是一个"叠加图"，可以看出在赛道同一位置不同圈数的表现
    """
    if not snapshots:
        print("[Visualization] algo_io 快照为空，跳过视距完整性图")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    bus_ids = set()
    for snap in snapshots:
        buses = snap.get("buses", {})
        if isinstance(buses, dict):
            bus_ids.update(buses.keys())
    bus_list = sorted([str(b) for b in bus_ids], key=_bus_sort_key)

    if not bus_list:
        return

    colors = {'bus_1': '#e74c3c', 'bus_2': '#3498db', 'bus_3': '#9b59b6'} 
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    
    ax1 = axes[0] # Continuous Trajectory
    ax2 = axes[1] # Folded Loop Position

    for bus_id in bus_list:
        times = []
        positions = [] # Cumulative
        horizons = []
        loop_positions = [] # 0-L
        
        for snap in snapshots:
            t = _safe_float(snap.get("time"))
            if t is None:
                continue
            
            buses = snap.get("buses", {})
            bus = buses.get(bus_id)
            if not isinstance(bus, dict):
                continue
            
            # Priority: dist_driven > (Total - Remaining)
            cumulative_pos = _safe_float(bus.get("dist_driven"))
            
            meta = bus.get("extractor_meta", {})
            rem_dist = _safe_float(meta.get("remaining_distance_m"))
            
            if cumulative_pos is None:
                # Fallback to approximation if dist_driven not logged (e.g. old logs)
                if rem_dist is not None:
                     cumulative_pos = total_loop_length - rem_dist
                else:
                    continue
            
            # Calculate Effective Horizon
            road_info = bus.get("road_info", [])
            effective_horizon = 0.0
            if isinstance(road_info, list):
                for seg in road_info:
                    if isinstance(seg, (list, tuple)) and len(seg) >= 1:
                        length = _safe_float(seg[0])
                        if length is not None:
                            effective_horizon += length
            
            times.append(t)
            positions.append(cumulative_pos)
            horizons.append(effective_horizon)
            
            # Calculate loop position
            # If standard scenario, start is ~0.
            current_loop_pos = cumulative_pos % total_loop_length
            loop_positions.append(current_loop_pos)

        if not times:
            continue

        color = colors.get(bus_id, '#7f8c8d')
        
        # Panel 1: Continuous Trajectory
        ax1.plot(times, positions, label=f"{bus_id} 轨迹", color=color, linewidth=2, zorder=10)
        
        horizon_tops = [p + h for p, h in zip(positions, horizons)]
        ax1.fill_between(times, positions, horizon_tops, color=color, alpha=0.1, label=f"{bus_id} 视距覆盖")
        
        # Panel 2: Folded Loop Position
        ax2.scatter(loop_positions, horizons, s=10, color=color, alpha=0.5, label=bus_id)

    # Styling Panel 1
    ax1.set_title("车辆累计行驶轨迹与视距覆盖 (使用真实位置 traci.vehicle.getDistance)", fontsize=12)
    ax1.set_ylabel("累计行驶距离 (m)", fontsize=10)
    ax1.set_xlabel("仿真时间 (s)", fontsize=10)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)
    
    # Styling Panel 2
    ax2.set_title(f"有效视距 vs 赛道位置 (循环叠加, L={total_loop_length:.0f}m)", fontsize=12)
    ax2.set_ylabel("有效视距长度 (m)", fontsize=10)
    ax2.set_xlabel("赛道位置 (m) [起跑线 -> 终点线]", fontsize=10)
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, total_loop_length)
            



    
    ax2.axhline(y=800, color='red', linestyle='--', alpha=0.5, label='目标视距 (800m)')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualization] 视距完整性图已保存到 {output_path}")


def plot_signal_durations(snapshots: List[dict], output_path: str = "results/signal_durations.png") -> None:
    """
    可视化信号灯各相位实际持续时长 (基于 algo_io.jsonl 重构)

    Logic:
    - 遍历 snapshots 中的 tl_info
    - 追踪每个 TL 的 (cycle, phase_index, phase_elapsed)
    - 当 phase_index 变化或 Loop 回绕时，结算上一相位的 duration
    - 绘制甘特图: Y轴=TL_ID, X轴=Time, 颜色=Green/Red, 长度=Duration
    - 在条形上标注实际秒数
    """
    if not snapshots:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Data structure: {tl_id: [{"start": t, "end": t, "type": "G"/"R", "duration": d}]}
    history = defaultdict(list)
    
    # State tracking: {tl_id: {"last_time": t, "last_phase_elapsed": e, "last_green_ratio": r, "start_time": t}}
    # 注意: tl_info 中没有直接的 phase_index, 只有 (cycle, green_ratio, phase_elapsed).
    # 我们假设: phase_elapsed 归零点是相位切换点。
    # 且根据 green_ratio 判断是绿灯段还是红灯段?
    # 通常 phase_elapsed < green_ratio * cycle => Green, else Red.
    
    active_phases = {} # {tl_id: {start, type, last_elapsed}}

    for snap in snapshots:
        t = snap.get("time", 0.0)
        # 取第一辆车的数据即可，因为路口状态是客观的
        buses = snap.get("buses", {})
        if not buses:
            continue
        
        # 尝试从任意一辆车获取 tl_info
        # 我们需要 tl_id 的对应关系。algo_io 若没有明确 map, 只能靠 extractor_meta.
        # 幸好 run_algorithm_test.py 里 road_info/tl_info 是平铺的. 
        # 但我们需要明确的 TL ID。
        # 查看 snapshot["buses"][bus_id]["extractor_meta"]["tls_meta"]
        
        first_bus = list(buses.values())[0]
        ext_meta = first_bus.get("extractor_meta")
        if not ext_meta:
            continue
            
        tls_meta_list = ext_meta.get("tls_meta", [])
        tl_info_list = first_bus.get("tl_info", [])
        
        # 假设 tls_meta 和 tl_info 是一一对应的 (index aligned)
        # 但需注意 "Infinite Horizon" 可能导致 tl_info 比实际物理 TL 多 (重复出现)。
        # 我们只关心物理 TL 的状态，所以去重 (by tl_id)。
        
        seen_tls = set()
        
        for i, meta in enumerate(tls_meta_list):
            if i >= len(tl_info_list):
                break
            
            tl_id = meta.get("tl_id")
            if not tl_id or tl_id in seen_tls:
                continue
            seen_tls.add(tl_id)
            
            cycle, ratio, elapsed = tl_info_list[i]
            
            # Determine Current Type (Green or Red)
            # Assumption: Phase 0 is Green.
            green_duration = cycle * ratio
            is_green = elapsed < green_duration
            phase_type = "G" if is_green else "R"
            
            if tl_id not in active_phases:
                active_phases[tl_id] = {
                    "start": t,
                    "type": phase_type,
                    "last_elapsed": elapsed,
                    "last_time": t
                }
            else:
                curr = active_phases[tl_id]
                
                # Detect switch:
                # 1. Type change (G->R or R->G)
                # 2. Elapsed drop (Cycle reset, G->G or R->R? Unlikely but possible if steps skipped)
                # 3. Time gap (Simulation restarted? check t - last_t)
                
                type_change = (curr["type"] != phase_type)
                elapsed_reset = (elapsed < curr["last_elapsed"] - 1.0) # significant drop
                
                if type_change or elapsed_reset:
                    # Closing previous phase
                    duration = curr["last_time"] - curr["start"] + 0.1 # approx
                    # Filter very short noise
                    if duration > 0.5:
                        history[tl_id].append({
                            "start": curr["start"],
                            "end": curr["last_time"],
                            "duration": duration,
                            "type": curr["type"]
                        })
                    
                    # Start new phase
                    active_phases[tl_id] = {
                        "start": t,
                        "type": phase_type,
                        "last_elapsed": elapsed,
                        "last_time": t
                    }
                else:
                    # Continue phase
                    curr["last_elapsed"] = elapsed
                    curr["last_time"] = t
                    # Update type if strictly based on current elapsed (e.g. boundary crossing)
                    # But if type changed, we caught it above. 
                    # Here we just update timestamp.

    # Plotting
    tl_ids = sorted(history.keys())
    if not tl_ids:
        print("[Visualization] 未检测到信号状态数据，跳过信号时长图")
        return

    n_tls = len(tl_ids)
    fig, ax = plt.subplots(figsize=(15, 3 * n_tls))
    
    # Y position for each TL
    y_ticks = range(n_tls)
    y_labels = tl_ids
    
    height = 0.6
    
    for y, tid in enumerate(tl_ids):
        segments = history[tid]
        for seg in segments:
            color = '#2ecc71' if seg["type"] == "G" else '#e74c3c'
            ax.barh(y, seg["duration"], left=seg["start"], height=height, color=color, edgecolor='none', align='center')
            
            # Label duration if long enough
            if seg["duration"] > 5.0:
                ax.text(seg["start"] + seg["duration"]/2, y, f"{seg['duration']:.0f}s", 
                        ha='center', va='center', color='white', fontsize=9, fontweight='bold')

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Time (s)")
    ax.set_title("Signal Phase Durations (Reconstructed from Logs)")
    ax.grid(True, axis='x', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"[Visualization] 信号时长统计图已保存到 {output_path}")
