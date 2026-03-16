"""Run the guoqi.net SUMO scenario and export metrics/plots under `results/`."""

from __future__ import annotations

import argparse
import os

# Avoid Intel OpenMP shared-memory failures in some WSL/container environments.
# Must be set before importing numpy (hierarchical_controller uses numpy).
os.environ.setdefault("KMP_SHM_DISABLE", "1")

import random
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, replace
import math
from typing import Dict, List, Optional, Tuple

# --- SUMO / TraCI import ---
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    if tools not in sys.path:
        sys.path.append(tools)
    import traci  # type: ignore
else:
    raise EnvironmentError("请先设置环境变量 'SUMO_HOME'")

from metrics_collector import MetricsCollector, StopEvent
from network_extractor import NetworkExtractor
from hierarchical_controller import HierarchicalController
from hierarchical_controller.models import ControllerConfig as HierControllerConfig
from hierarchical_controller.models import DisturbanceEvent as HierDisturbanceEvent
from hierarchical_controller.models import SignalState as HierSignalState
from hierarchical_controller.models import Snapshot as HierSnapshot
from hierarchical_controller.models import VehicleState as HierVehicleState

NON_CONTROLLABLE_TLS = {"J21"}

@dataclass(frozen=True)
class BusStopDef:
    stop_id: str
    lane_id: str
    start_pos: float
    end_pos: float

    @property
    def center_pos(self) -> float:
        return (self.start_pos + self.end_pos) / 2.0


def _load_bus_stops(add_xml_path: str) -> Dict[str, BusStopDef]:
    if not os.path.exists(add_xml_path):
        raise FileNotFoundError(f"Bus stop file not found: {add_xml_path}")

    tree = ET.parse(add_xml_path)
    root = tree.getroot()

    stops: Dict[str, BusStopDef] = {}
    for bus_stop in root.findall("busStop"):
        stop_id = bus_stop.get("id")
        lane_id = bus_stop.get("lane")
        start_pos = bus_stop.get("startPos")
        end_pos = bus_stop.get("endPos")
        if not stop_id or not lane_id or start_pos is None or end_pos is None:
            continue
        stops[stop_id] = BusStopDef(
            stop_id=stop_id,
            lane_id=lane_id,
            start_pos=float(start_pos),
            end_pos=float(end_pos),
        )
    return stops


def _load_route_edges(route_xml_path: str, route_id: str = "bus_circle_route") -> List[str]:
    if not os.path.exists(route_xml_path):
        raise FileNotFoundError(f"Route file not found: {route_xml_path}")

    tree = ET.parse(route_xml_path)
    root = tree.getroot()

    for route in root.findall("route"):
        if route.get("id") != route_id:
            continue
        edges = route.get("edges", "")
        edge_list = [e for e in edges.split() if e]
        if edge_list:
            return edge_list

    # fallback
    for fallback_id in ("circle_route", "bus_route"):
        for route in root.findall("route"):
            if route.get("id") == fallback_id:
                edges = route.get("edges", "")
                edge_list = [e for e in edges.split() if e]
                if edge_list:
                    return edge_list

    raise ValueError(f"Cannot find route '{route_id}' in {route_xml_path}")


def _load_passenger_scc_edges(net_xml_path: str, *, anchor_edge: str) -> List[str]:
    """Return passenger-drivable edges in the SCC that contains `anchor_edge`."""
    if not os.path.exists(net_xml_path):
        raise FileNotFoundError(f"net.xml not found: {net_xml_path}")

    root = ET.parse(net_xml_path).getroot()

    passenger_edges: set[str] = set()
    for edge in root.findall("edge"):
        if edge.get("function") is not None:
            continue
        eid = edge.get("id")
        if not eid or eid.startswith(":"):
            continue

        lanes = edge.findall("lane")
        if not lanes:
            continue

        ok = False
        for lane in lanes:
            allow = lane.get("allow")
            disallow = lane.get("disallow")
            if allow:
                if "passenger" in allow.split():
                    ok = True
                    break
            else:
                # SUMO semantics: when `allow` is missing, all classes are allowed except those in `disallow`.
                if disallow:
                    if "passenger" not in disallow.split():
                        ok = True
                        break
                else:
                    ok = True
                    break

        if ok:
            passenger_edges.add(eid)

    # Build directed graph on passenger edges (ignore internal ":" edges).
    adj: Dict[str, List[str]] = {e: [] for e in passenger_edges}
    radj: Dict[str, List[str]] = {e: [] for e in passenger_edges}
    for conn in root.findall("connection"):
        frm = conn.get("from")
        to = conn.get("to")
        if not frm or not to:
            continue
        if frm.startswith(":") or to.startswith(":"):
            continue
        if frm in passenger_edges and to in passenger_edges:
            adj[frm].append(to)
            radj[to].append(frm)

    if anchor_edge not in passenger_edges:
        # Fallback: return all passenger edges (still filters out footways etc).
        return sorted(passenger_edges)

    # Kosaraju SCC (iterative to avoid recursion depth).
    seen: set[str] = set()
    order: List[str] = []

    for start in passenger_edges:
        if start in seen:
            continue
        stack: List[Tuple[str, int]] = [(start, 0)]
        while stack:
            node, idx = stack[-1]
            if node not in seen:
                seen.add(node)
            neigh = adj.get(node, [])
            if idx < len(neigh):
                nxt = neigh[idx]
                stack[-1] = (node, idx + 1)
                if nxt not in seen:
                    stack.append((nxt, 0))
            else:
                stack.pop()
                order.append(node)

    comp: Dict[str, int] = {}
    components: List[List[str]] = []
    for start in reversed(order):
        if start in comp:
            continue
        cid = len(components)
        comp[start] = cid
        stack2 = [start]
        group: List[str] = []
        while stack2:
            node = stack2.pop()
            group.append(node)
            for prv in radj.get(node, []):
                if prv not in comp:
                    comp[prv] = cid
                    stack2.append(prv)
        components.append(group)

    cid = comp.get(anchor_edge)
    if cid is None:
        return sorted(passenger_edges)
    return sorted(components[cid])


def _is_routable_edge(edge_id: str) -> bool:
    """Return True if `edge_id` is a normal (non-internal) edge usable for routing."""
    return bool(edge_id) and not edge_id.startswith(":")


def _try_find_route_edges(from_edge: str, to_edge: str, vtype: Optional[str] = None) -> Optional[List[str]]:
    """Return a valid route edge list (or None) using SUMO routing APIs."""
    if not _is_routable_edge(from_edge) or not _is_routable_edge(to_edge):
        return None
    try:
        # Some backends accept `vType=` keyword; keep a fallback for compatibility.
        if vtype is not None:
            try:
                route = traci.simulation.findRoute(from_edge, to_edge, vType=str(vtype))  # type: ignore[arg-type]
            except TypeError:
                route = traci.simulation.findRoute(from_edge, to_edge)  # type: ignore[call-arg]
        else:
            route = traci.simulation.findRoute(from_edge, to_edge)  # type: ignore[call-arg]
    except Exception:
        return None

    try:
        edges = list(route.edges)  # type: ignore[attr-defined]
    except Exception:
        try:
            edges = list(route)  # type: ignore[arg-type]
        except Exception:
            edges = []
    edges = [e for e in edges if _is_routable_edge(str(e))]
    if not edges:
        return None
    edges_s = [str(e) for e in edges]
    # Defensive: ensure route begins at the requested `from_edge`. If not, treat as invalid to avoid
    # accidentally creating a disconnected route when setting it via TraCI.
    if edges_s[0] != str(from_edge):
        return None
    return edges_s


def _build_social_roaming_route(
    *,
    from_edge: str,
    vtype: Optional[str],
    candidate_edges: List[str],
    rng: random.Random,
    bus_route_edges: List[str],
    fallback_edge: str = "E90",
    max_tries: int = 20,
) -> Optional[List[str]]:
    """Build a drivable roaming route for social vehicles (or None)."""
    if not _is_routable_edge(from_edge) or not candidate_edges:
        return None

    for _ in range(max_tries):
        target = str(rng.choice(candidate_edges))
        if target == from_edge:
            continue
        edges = _try_find_route_edges(from_edge, target, vtype=vtype)
        if not edges or len(edges) < 2:
            continue
        return edges

    # Fallback: try to send the vehicle back to the known loop edge, then append the bus corridor loop.
    fallback_to_loop = _try_find_route_edges(from_edge, fallback_edge, vtype=vtype)
    if fallback_to_loop and bus_route_edges:
        # fallback_to_loop already ends with fallback_edge (e.g., E90); bus_route_edges starts at E00.
        return list(fallback_to_loop) + list(bus_route_edges)
    return None


def _sort_buses_tail_to_head(bus_ids: List[str], collector: MetricsCollector, route_length: float) -> Tuple[List[str], Dict[str, float]]:
    """Sort buses tail->head using (loop_count*route_length + distance)."""
    distances: List[Tuple[str, float]] = []
    for bus_id in bus_ids:
        try:
            current_dist = float(traci.vehicle.getDistance(bus_id))
            # loop_count = collector.get_bus_loop_count(bus_id)
            # effective_dist = loop_count * route_length + current_dist
            # FIXED: getDistance is already cumulative (odometer). Do not double count loops.
            effective_dist = current_dist
            distances.append((bus_id, effective_dist))
        except traci.exceptions.TraCIException:
            distances.append((bus_id, -1.0))

    # 按行驶距离从小到大排序（距离小的在后面，是尾车）
    distances.sort(key=lambda x: x[1])
    sorted_ids = [bus_id for bus_id, _ in distances]
    dist_map = {bus_id: dist for bus_id, dist in distances}
    return sorted_ids, dist_map


def _build_subfleet_spacetime_headways(
    bus_ids: List[str],
    bus_distances: Dict[str, float],
    collector: MetricsCollector,
    sim_time: float,
    *,
    fallback_speed: Optional[float] = None,
) -> Dict[str, float]:
    """Build rear->front headways for an ordered subfleet."""
    out: Dict[str, float] = {}
    if len(bus_ids) < 2:
        return out

    for i in range(len(bus_ids) - 1):
        rear_bus = str(bus_ids[i])
        front_bus = str(bus_ids[i + 1])
        rear_dist_raw = bus_distances.get(rear_bus)
        if rear_dist_raw is None:
            continue
        try:
            rear_dist = float(rear_dist_raw)
        except Exception:
            continue
        if rear_dist < 0.0:
            continue

        h_true = -1.0
        try:
            h_calc = collector.calculate_spacetime_headway(
                rear_bus_id=rear_bus,
                front_bus_id=front_bus,
                time=float(sim_time),
                rear_dist=float(rear_dist),
            )
            if h_calc >= 0.0:
                h_true = float(h_calc)
        except Exception:
            h_true = -1.0

        if h_true < 0.0:
            try:
                h_station = float(
                    collector.get_latest_station_headway(
                        rear_bus_id=rear_bus,
                        front_bus_id=front_bus,
                    )
                )
                if h_station >= 0.0:
                    h_true = float(h_station)
            except Exception:
                h_true = -1.0

        if h_true >= 0.0:
            out[rear_bus] = float(h_true)
            continue

        if fallback_speed is None:
            continue

        front_dist_raw = bus_distances.get(front_bus)
        if front_dist_raw is None:
            continue
        try:
            front_dist = float(front_dist_raw)
        except Exception:
            continue
        gap = float(front_dist) - float(rear_dist)
        if gap < 0.0:
            continue
        out[rear_bus] = float(gap) / max(1.0, float(fallback_speed))

    return out


def _build_diagnostic_summary(
    report: Dict[str, object],
    hier_solver_stats: Dict[str, int],
    hier_exec_mode_stats: Dict[str, int],
    quality_counts: Dict[str, int],
    incidents_enabled: bool,
    incident_stats: Dict[str, object],
    tl_control_stats: Dict[str, int],
) -> Tuple[Dict[str, object], List[str]]:
    """构建自动诊断摘要（用于 metrics_report.json）。"""
    plans_total = int(hier_solver_stats.get("plans_total", 0))
    plans_infeasible = int(hier_solver_stats.get("plans_infeasible", 0))
    infeasible_ratio = float(plans_infeasible) / max(1, plans_total)

    exec_total = int(sum(hier_exec_mode_stats.values()))
    exec_modes = {k: int(v) for k, v in hier_exec_mode_stats.items()}
    exec_mode_ratio = {k: float(v) / max(1, exec_total) for k, v in hier_exec_mode_stats.items()}
    normal_count = int(hier_exec_mode_stats.get("NORMAL", 0))
    clamp_ratio = float(exec_total - normal_count) / max(1, exec_total)

    headway = report.get("headway", {}) if isinstance(report, dict) else {}
    realtime = report.get("realtime_headway", {}) if isinstance(report, dict) else {}
    tl_stats = report.get("traffic_light", {}) if isinstance(report, dict) else {}
    stop_event_stats = report.get("stop_event_stats", {}) if isinstance(report, dict) else {}
    intersection_stop_counts = report.get("intersection_stop_counts", {}) if isinstance(report, dict) else {}

    summary = {
        "planning": {
            "plans_total": plans_total,
            "plans_infeasible": plans_infeasible,
            "infeasible_ratio": infeasible_ratio,
        },
        "execution": {
            "exec_modes": exec_modes,
            "exec_mode_ratio": exec_mode_ratio,
            "clamp_ratio": clamp_ratio,
        },
        "headway": {
            "expected": float(report.get("summary", {}).get("expected_headway", 0.0)) if isinstance(report, dict) else 0.0,
            "station_mean": float(headway.get("mean", 0.0)),
            "station_std": float(headway.get("std", 0.0)),
            "realtime_mean": float(realtime.get("time_gap_mean", 0.0)),
            "realtime_std": float(realtime.get("time_gap_std", 0.0)),
        },
        "traffic_light": {
            "total_passes": int(tl_stats.get("total_passes", 0)),
            "pass_on_green_rate": float(tl_stats.get("pass_on_green_rate", tl_stats.get("green_rate", 0.0))),
            "green_wave_rate": float(tl_stats.get("green_wave_rate", 0.0)),
        },
        "stops": {
            "stop_event_total": int(stop_event_stats.get("count", 0)),
            "stop_event_by_reason": dict(stop_event_stats.get("by_reason", {})),
            "intersection_stop_counts": dict(intersection_stop_counts),
        },
        "data_quality": dict(quality_counts),
        "incidents": {
            "enabled": bool(incidents_enabled),
            "events_total": int(incident_stats.get("events_total", 0)) if isinstance(incident_stats, dict) else 0,
            "by_kind": dict(incident_stats.get("by_kind", {})) if isinstance(incident_stats, dict) else {},
        },
        "signal_control": {
            "actions": dict(tl_control_stats),
        },
    }

    notes: List[str] = []
    if plans_total > 0 and infeasible_ratio > 0.2:
        notes.append("规划可行率偏低，L1可行窗或信号模型可能过紧。")
    if exec_total > 0 and clamp_ratio > 0.3:
        notes.append("执行层裁剪较多（安全/加速度约束或前车扰动影响显著）。")
    if int(tl_stats.get("total_passes", 0)) > 0 and float(tl_stats.get("green_wave_rate", 0.0)) < 0.5:
        notes.append("绿波通过率偏低，信号协同/相位模型或调灯幅度需检查。")
    stop_total = int(stop_event_stats.get("count", 0))
    if stop_total > 0:
        by_reason = stop_event_stats.get("by_reason", {})
        if isinstance(by_reason, dict) and by_reason:
            main_reason = max(by_reason.items(), key=lambda x: int(x[1]))[0]
            ratio = float(by_reason.get(main_reason, 0)) / max(1, stop_total)
            if ratio >= 0.5:
                notes.append(f"停车主要原因是 {main_reason}（占比 {ratio:.0%}）。")
    if isinstance(quality_counts, dict):
        issues = [f"{k}:{v}" for k, v in quality_counts.items() if int(v) > 0]
        if issues:
            notes.append(f"数据质量告警：{', '.join(issues[:4])}" + ("..." if len(issues) > 4 else ""))

    return summary, notes


def _start_sumo(
    sumocfg_path: str,
    step_length: float,
    gui: bool,
    seed: Optional[int],
    use_libsumo: bool,
    output_dir: str,
    *,
    ignore_route_errors: bool,
    write_logs: bool,
) -> Optional[subprocess.Popen]:
    if use_libsumo:
        if gui:
            raise ValueError("libsumo 模式不支持 GUI，请使用 --nogui")

        cmd = [
            "sumo",
            "-c",
            sumocfg_path,
            "--step-length",
            str(step_length),
            "--start",
            "--no-step-log",
            "true",
        ]
        if bool(ignore_route_errors):
            cmd += ["--ignore-route-errors", "true"]
        if bool(write_logs):
            cmd += [
                "--log",
                os.path.join(output_dir, "sumo.log"),
                "--error-log",
                os.path.join(output_dir, "sumo_error.log"),
            ]
        if seed is not None:
            cmd += ["--seed", str(seed)]

        # libsumo 在进程内启动，无需 remote-port / init
        try:
            traci.start(cmd)  # type: ignore[attr-defined]
        except TypeError:
            # 兼容某些版本：start() 可能不需要/不接受 argv[0] 的程序名
            traci.start(cmd[1:])  # type: ignore[attr-defined]
        return None

    sumo_port = random.randint(8800, 8900)

    binary = "sumo-gui" if gui else "sumo"
    cmd = [
        binary,
        "-c",
        sumocfg_path,
        "--step-length",
        str(step_length),
        "--remote-port",
        str(sumo_port),
        "--num-clients",
        "1",
        "--start",
        "--no-step-log",
        "true",
    ]
    if bool(ignore_route_errors):
        cmd += ["--ignore-route-errors", "true"]
    if bool(write_logs):
        cmd += [
            "--log",
            os.path.join(output_dir, "sumo.log"),
            "--error-log",
            os.path.join(output_dir, "sumo_error.log"),
        ]
    if seed is not None:
        cmd += ["--seed", str(seed)]

    try:
        process = subprocess.Popen(cmd)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"找不到 SUMO 可执行文件 '{binary}'，请确认已安装 SUMO 且已加入 PATH"
        ) from e

    # 等待 SUMO 初始化后再连接
    time.sleep(2.0)
    traci.init(port=sumo_port)
    return process


def _close_sumo(process: Optional[subprocess.Popen]):
    try:
        # TraCI/libsumo 兼容关闭：尽量调用 close()
        if hasattr(traci, "isConnected"):
            if traci.isConnected():  # type: ignore[attr-defined]
                traci.close()  # type: ignore[attr-defined]
        else:
            traci.close()  # type: ignore[attr-defined]
    except Exception:
        pass

    if process is None:
        return
    try:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Run hierarchical speed guidance on guoqi.net (SUMO).")
    parser.add_argument("--gui", action="store_true", default=None, help="Enable SUMO GUI. (Default: True unless --nogui)")
    parser.add_argument("--nogui", action="store_true", default=False, help="Disable SUMO GUI (headless). override --gui.")
    parser.add_argument("--libsumo", action="store_true", default=False, help="Use libsumo backend (faster, no-gui).")
    parser.add_argument("--traci", action="store_true", default=False, help="Use standard TraCI backend (network socket).")
    parser.add_argument("--step-length", type=float, default=0.1, help="SUMO simulation step length (s).")
    parser.add_argument("--expected-headway", type=float, default=120.0, help="Expected headway (s).")
    parser.add_argument("--min-speed", type=float, default=2.78, help="Min guided speed (m/s). Default: 2.78 m/s = 10 km/h.")
    parser.add_argument("--max-speed", type=float, default=5.56, help="Max guided speed (m/s). Default: 5.56 m/s = 20 km/h.")
    parser.add_argument(
        "--cruise-speed",
        type=float,
        default=15.0 / 3.6,
        help="Desired cruise speed for --control-mode global (m/s). Default: 4.17 m/s = 15 km/h.",
    )
    parser.add_argument("--control-time", type=int, default=10, help="Signal control horizon (s) for the algorithm.")
    parser.add_argument("--stop-duration-bus1", type=float, default=10.0, help="Planned stop dwell time for bus_1 (s).")
    parser.add_argument("--stop-duration-bus2", type=float, default=10.0, help="Planned stop dwell time for bus_2 (s).")
    parser.add_argument("--stop-duration-bus3", type=float, default=10.0, help="Planned stop dwell time for bus_3 (s).")
    parser.add_argument(
        "--control-mode",
        type=str,
        choices=("global", "global_joint", "global_doc"),
        default="global",
        help=(
            "Control mode: global=fleet speed guidance + heuristic TLS micro-adjust, "
            "global_joint=ungrouped joint optimization (fleet-level L2 with per-vehicle signal actions), "
            "global_doc=document-inspired event-aware global signal optimization."
        ),
    )

    # Hierarchical controller knobs
    parser.add_argument("--a-min", type=float, default=-2.5, help="Min acceleration (m/s^2) for hierarchical controller.")
    parser.add_argument("--a-max", type=float, default=1.2, help="Max acceleration (m/s^2) for hierarchical controller.")
    parser.add_argument("--jerk-max", type=float, default=1.0, help="Max jerk (m/s^3) for hierarchical controller.")
    parser.add_argument("--h-min", type=float, default=30.0, help="Minimum safe headway constraint (s) for hierarchical controller.")
    parser.add_argument(
        "--delta-t-max",
        type=float,
        default=15,
        help="Max signal micro-adjust delta_t (s). Default: --control-time.",
    )
    parser.add_argument("--horizon-cycles", type=int, default=3, help="How many future signal cycles to consider.")
    parser.add_argument(
        "--tls-lookahead",
        type=int,
        default=3,
        help="How many upcoming intersections (TLS) to consider for green-window speed planning in global mode.",
    )
    parser.add_argument(
        "--joint-signal-interval",
        type=float,
        default=0.5,
        help="Re-optimize global_joint TLS actions every N seconds (speed control still updates every tick).",
    )
    parser.add_argument(
        "--joint-top-m",
        type=int,
        default=2,
        help="Top-M L1 candidates per vehicle for global_joint TLS optimization.",
    )
    parser.add_argument(
        "--joint-sample-per-window",
        type=int,
        default=2,
        help="Sample count per feasible window for global_joint TLS optimization.",
    )
    parser.add_argument("--top-m", type=int, default=3, help="Top-M candidates per vehicle per action (L1).")
    parser.add_argument("--sample-per-window", type=int, default=5, help="Samples per feasible window (L2 search).")
    parser.add_argument("--switch-penalty", type=float, default=0.5, help="Switching penalty weight (stability).")
    parser.add_argument("--max-extra-dwell", type=float, default=10.0, help="Max additional dwell allowed at stops (s).")
    parser.add_argument("--safety-gap-min", type=float, default=7.0, help="Min physical gap for safety clamp (m).")
    parser.add_argument("--target-loops", type=int, default=10, help="Stop when bus_3 completes N loops.")
    parser.add_argument("--max-sim-time", type=float, default=20000.0, help="Safety cap for simulation time (s).")
    parser.add_argument("--seed", type=int, default=None, help="SUMO random seed.")
    parser.add_argument(
        "--strict-route-errors",
        dest="ignore_route_errors",
        action="store_false",
        default=True,
        help="Do not pass --ignore-route-errors to SUMO (SUMO may abort on invalid route updates).",
    )
    parser.add_argument(
        "--no-sumo-log",
        dest="sumo_log",
        action="store_false",
        default=True,
        help="Disable writing SUMO logs to results/sumo.log and results/sumo_error.log.",
    )
    parser.add_argument("--tl-pass-threshold", type=float, default=5.0, help="TLS pass detection threshold (m).")
    parser.add_argument("--debug-every", type=float, default=0.0, help="Print algorithm IO summary every N seconds (0 to disable).")
    parser.add_argument(
        "--dump-algoio",
        dest="dump_algoio",
        action="store_true",
        default=True,
        help="Dump sampled algorithm inputs/outputs to results/algo_io.jsonl (enabled by default).",
    )
    parser.add_argument(
        "--no-dump-algoio",
        dest="dump_algoio",
        action="store_false",
        help="Disable dumping algorithm inputs/outputs (results/algo_io.jsonl).",
    )
    parser.add_argument("--dump-every", type=float, default=2.0, help="Dump interval for --dump-algoio (s).")
    parser.add_argument("--strict-data", action="store_true", help="Abort simulation on first invalid/unavailable critical data.")
    parser.add_argument("--max-quality-warnings", type=int, default=30, help="Max number of data-quality warnings printed to console.")
    parser.add_argument("--no-tl-control", action="store_true", help="Disable applying traffic-light strategies (only log/compute).")
    parser.add_argument("--no-guide", action="store_true", help="Disable applying bus speed guidance (Baseline mode).")
    parser.add_argument("--tl-control-distance", type=float, default=150.0, help="Apply TLS strategy only when bus is within this distance (m).")
    parser.add_argument("--tl-control-min-interval", type=float, default=2.0, help="Min seconds between control actions on the same TLS.")
    parser.add_argument("--no-incidents", action="store_true", help="Disable random incident behaviors for social vehicles.")
    parser.add_argument("--incident-trigger-distance", type=float, default=80.0, help="Trigger incident on bus leader if within this distance (m).")
    parser.add_argument("--incident-min-interval", type=float, default=60.0, help="Min seconds between targeted incidents per bus.")
    parser.add_argument("--incident-max-interval", type=float, default=120.0, help="Max seconds between targeted incidents per bus.")
    parser.add_argument("--incident-min-duration", type=float, default=5.0, help="Min incident duration (s).")
    parser.add_argument("--incident-max-duration", type=float, default=15.0, help="Max incident duration (s).")
    parser.add_argument("--route-length", type=float, default=3200.0, help="Total route length (m) for ring headway calculation.")
    parser.add_argument("--baseline-speed", type=float, default=None, help="Fixed speed (m/s) for baseline simulation (requires --no-guide).")
    parser.add_argument("--output-dir", type=str, default=None, help="Specific output directory (default: auto-generated timestamp).")
    args = parser.parse_args()
    control_mode = str(args.control_mode)

    # Logic to resolve GUI vs NoGUI
    # If --nogui is set, gui is False.
    # Else if --gui is set, gui is True.
    # Else default to True (as per original behavior).
    if args.nogui:
        args.gui = False
    elif args.gui is None:
        args.gui = True # Default legacy behavior

    # Logic to resolve Backend (TraCI vs Libsumo)
    # Requirement: "in nogui status default use libsumo"
    # If gui is True -> Must use TraCI (libsumo doesn't support GUI)
    # If gui is False:
    #    If --traci is explicitly set -> Use TraCI
    #    If --libsumo is explicitly set -> Use Libsumo
    #    If Neither -> Default to Libsumo (NEW REQUIREMENT)
    
    if args.gui:
        if args.libsumo:
             print("[run_algorithm_test] Warning: GUI requested but --libsumo was set. Switching to TraCI backend.")
        args.libsumo = False
        args.traci = True
    else:
        # Headless mode
        if args.traci:
            args.libsumo = False
        elif args.libsumo:
            args.traci = False
        else:
            # Default to libsumo in nogui
            args.libsumo = True
            args.traci = False
            
    # Update args.nogui for consistency in rest of script
    args.nogui = not args.gui

    project_dir = os.path.dirname(os.path.abspath(__file__))
    scenario_dir = os.path.join(project_dir, "taiheqiao")
    sumocfg_path = os.path.join(scenario_dir, "guoqi.sumocfg")
    net_xml_path = os.path.join(scenario_dir, "guoqi.net.xml")
    route_xml_path = os.path.join(scenario_dir, "guoqi.rou.xml")
    add_xml_path = os.path.join(scenario_dir, "taiheqiao.add.xml")
    
    # Create timestamped results directory for experimental comparison
    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(project_dir, "results", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    print(f"[run_algorithm_test] Saving results to: {output_dir}")

    if not os.path.exists(sumocfg_path):
        raise FileNotFoundError(f"SUMO config not found: {sumocfg_path}")

    # Select SUMO API implementation
    use_libsumo = bool(args.libsumo)
    if use_libsumo:
        # libsumo does not support GUI; force headless
        if not bool(args.nogui):
            print("[run_algorithm_test] --libsumo requires headless mode, forcing --nogui.")
            args.nogui = True
        try:
            import libsumo as _libsumo  # type: ignore

            global traci
            traci = _libsumo
            # ensure NetworkExtractor uses the same API module
            import network_extractor as _network_extractor  # type: ignore

            _network_extractor.traci = traci
            print("[run_algorithm_test] Using libsumo backend.")
        except Exception as e:
            print(f"[run_algorithm_test] libsumo unavailable ({e}); falling back to TraCI.")
            use_libsumo = False

    # Load static scenario data
    bus_stops = _load_bus_stops(add_xml_path)
    bus_route_edges = _load_route_edges(route_xml_path, route_id="bus_circle_route")

    # Prepare algorithm modules
    extractor = NetworkExtractor(
        bus_route_edges=bus_route_edges,
        bus_stops={
            sid: {"lane": s.lane_id, "centerPos": s.center_pos, "startPos": s.start_pos, "endPos": s.end_pos}
            for sid, s in bus_stops.items()
        },
        # NetworkExtractor currently accepts a single stop_duration scalar (used for road_info stop allocation).
        # Use bus_2 as a reasonable "typical" dwell for planning features that require it.
        stop_duration=float(args.stop_duration_bus2),
    )
    delta_t_max = float(args.delta_t_max) if args.delta_t_max is not None else float(args.control_time)
    hierarchical_controller = HierarchicalController()
    # Global-joint signal optimization uses a dedicated controller state to keep its own prev_plan memory.
    joint_signal_controller = HierarchicalController()
    joint_signal_prev_plan = None
    joint_signal_prev_bus_ids: Tuple[str, ...] = tuple()
    # Document-inspired full joint controller (event-aware).
    doc_joint_controller = HierarchicalController()
    doc_joint_prev_plan = None
    doc_joint_prev_bus_ids: Tuple[str, ...] = tuple()
    hierarchical_config = HierControllerConfig(
        v_min=float(args.min_speed),
        v_max=float(args.max_speed),
        v_cruise=float(args.cruise_speed),
        a_min=float(args.a_min),
        a_max=float(args.a_max),
        jerk_max=float(args.jerk_max),
        H_target=float(args.expected_headway),
        h_min=float(args.h_min),
        delta_t_max=float(delta_t_max),
        horizon_cycles=int(args.horizon_cycles),
        top_m=int(args.top_m),
        time_step=float(args.step_length),
        sample_per_window=int(args.sample_per_window),
        switch_penalty=float(args.switch_penalty),
        max_extra_dwell=float(args.max_extra_dwell),
        safety_gap_min=float(args.safety_gap_min),
        route_length=float(args.route_length),  # Passed for ring calculation
    )
    joint_signal_config = replace(
        hierarchical_config,
        top_m=max(1, min(int(args.joint_top_m), int(hierarchical_config.top_m))),
        sample_per_window=max(1, min(int(args.joint_sample_per_window), int(hierarchical_config.sample_per_window))),
        horizon_cycles=max(1, min(2, int(hierarchical_config.horizon_cycles))),
    )
    doc_signal_activation_distance = float(
        max(
            float(args.tl_control_distance),
            float(args.max_speed)
            * max(
                float(args.control_time) + float(delta_t_max),
                0.5 * float(args.expected_headway),
                float(args.h_min),
            ),
        )
    )

    def _tls_control_distance_for_mode(mode: str) -> float:
        if str(mode) == "global_doc":
            return float(doc_signal_activation_distance)
        return float(args.tl_control_distance)

    def _tls_control_min_interval_for_mode(mode: str) -> float:
        if str(mode) == "global_doc":
            return float(max(float(args.step_length), min(float(args.tl_control_min_interval), 0.5)))
        return float(args.tl_control_min_interval)

    effective_tl_control_distance = float(_tls_control_distance_for_mode(control_mode))
    effective_tl_control_min_interval = float(_tls_control_min_interval_for_mode(control_mode))

    # Persist run configuration for reproducibility/debugging.
    try:
        import json

        run_args_path = os.path.join(output_dir, "run_args.json")
        payload = dict(vars(args))
        payload.update(
            {
                "computed": {
                    "delta_t_max": float(delta_t_max),
                    "tl_control_enabled": not bool(args.no_tl_control),
                    "doc_signal_activation_distance": float(doc_signal_activation_distance),
                    "effective_tl_control_distance": float(effective_tl_control_distance),
                    "effective_tl_control_min_interval": float(effective_tl_control_min_interval),
                },
                "paths": {
                    "sumocfg_path": str(sumocfg_path),
                    "net_xml_path": str(net_xml_path),
                    "route_xml_path": str(route_xml_path),
                    "add_xml_path": str(add_xml_path),
                },
            }
        )
        with open(run_args_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    collector = MetricsCollector(expected_headway=args.expected_headway)
    collector.simulation_start_time = 0.0

    # Bus IDs in guoqi.rou.xml
    target_bus_ids = ["bus_1", "bus_2", "bus_3"]
    social_vtype_ids = {"background_car", "circular_car", "incident_car"}

    # State for event detection
    stop_inside_state: Dict[str, Dict[str, bool]] = {}
    last_tls_seen: Dict[str, Optional[Tuple[str, float, str]]] = {bus_id: None for bus_id in target_bus_ids}
    configured_buses: set[str] = set()
    route_extended_on_e90: Dict[str, bool] = {bus_id: False for bus_id in target_bus_ids}
    configured_social: set[str] = set()
    tls_approach_state: Dict[str, Dict[str, object]] = {}
    tls_approach_distance_m: float = 50.0  # 统计“路口前等待”时的检测范围（越大越容易把拥堵计入）
    next_tls_for_bus: Dict[str, Optional[Tuple[str, int, float]]] = {}
    next_tls_list_for_bus: Dict[str, List[Tuple[str, int, float, str]]] = {}
    social_rerouted_on_last_edge: Dict[str, bool] = {}

    # Traffic light control (apply algorithm's light strategies)
    tl_control_enabled: bool = not bool(args.no_tl_control)
    print(f"[run_algorithm_test] TL control enabled: {tl_control_enabled}")
    tl_last_control_time: Dict[str, float] = {}
    tl_control_stats: Dict[str, int] = defaultdict(int)
    tl_accumulated_adjust: Dict[str, float] = defaultdict(float)
    tl_control_phase_index: Dict[str, int] = {}
    joint_signal_last_update: float = -1e9
    joint_signal_cache_by_bus: Dict[str, Dict[str, object]] = {}

    # Debug / dump
    debug_next_time: float = 0.0 if float(args.debug_every) > 0 else 1e18
    dump_next_time: float = 0.0 if bool(args.dump_algoio) else 1e18
    algo_io_dump_path = os.path.join(output_dir, "algo_io.jsonl")
    last_algo_snapshot: Dict[str, object] = {}

    # Data-quality monitor
    quality_counts: Dict[str, int] = defaultdict(int)
    quality_examples: Dict[str, list] = defaultdict(list)
    quality_printed: int = 0

    def record_quality(key: str, *, message: str, data: Optional[dict] = None, severity: str = "warn"):
        nonlocal quality_printed
        quality_counts[key] += 1
        try:
            t_val: Optional[float] = float(sim_time)  # type: ignore[name-defined]
        except Exception:
            t_val = None
        if len(quality_examples[key]) < 5:
            quality_examples[key].append(
                {
                    "time": t_val,
                    "severity": str(severity),
                    "message": message,
                    "data": data or {},
                }
            )
        if quality_printed < int(args.max_quality_warnings):
            quality_printed += 1
            print(f"[run_algorithm_test][DATA][{severity}][{key}] {message}")
        if bool(args.strict_data) and str(severity).lower() == "error":
            raise RuntimeError(f"Data quality error: {key} - {message}")

    def is_finite_number(x: object) -> bool:
        return isinstance(x, (int, float)) and math.isfinite(float(x))

    def _is_green_char(ch: str) -> bool:
        return str(ch) in ("g", "G")

    predicted_green_cache_step: Optional[float] = None
    predicted_green_cache: Dict[Tuple[str, int, int], Tuple[Optional[str], float, List[Tuple[float, float]]]] = {}

    def _predict_green_segments_from_now(
        tl_id: str, tl_index: int, t_now: float
    ) -> Tuple[Optional[str], float, List[Tuple[float, float]]]:
        """Predict future green segments for a specific TLS connection starting at t_now.

        Returns:
            (conn_state_char, remaining_to_next_switch_s, segments_abs)
            - segments_abs are absolute-time intervals [start,end] for which this connection is green,
              computed by walking the current program phases from the current phase onward.
        """
        nonlocal predicted_green_cache_step, predicted_green_cache
        step_key = round(float(t_now), 3)
        if predicted_green_cache_step != step_key:
            predicted_green_cache_step = step_key
            predicted_green_cache = {}
        cycles = max(1, int(getattr(args, "horizon_cycles", 3) or 3))
        cache_key = (str(tl_id), int(tl_index), int(cycles))
        cached = predicted_green_cache.get(cache_key)
        if cached is not None:
            conn_state, remaining, green_segs = cached
            return conn_state, float(remaining), list(green_segs)

        try:
            state = traci.trafficlight.getRedYellowGreenState(str(tl_id))
        except Exception:
            return None, 0.0, []
        conn_state = state[int(tl_index)] if 0 <= int(tl_index) < len(state) else ""

        remaining = 0.0
        try:
            remaining = float(traci.trafficlight.getNextSwitch(str(tl_id))) - float(t_now)
            remaining = max(0.0, float(remaining))
        except Exception:
            remaining = 0.0

        try:
            active_program_id = None
            try:
                active_program_id = str(traci.trafficlight.getProgram(str(tl_id)))
            except Exception:
                active_program_id = None

            programs = traci.trafficlight.getAllProgramLogics(str(tl_id))
            logic = None
            if active_program_id:
                for p in programs or []:
                    if str(getattr(p, "programID", "")) == str(active_program_id):
                        logic = p
                        break
            if logic is None and programs:
                logic = programs[0]

            phases = list(getattr(logic, "phases", []) or [])
            if not phases:
                return conn_state, float(remaining), []

            cur_idx = int(traci.trafficlight.getPhase(str(tl_id)))
        except Exception:
            return conn_state, float(remaining), []

        def _phase_is_green(phase_state: str) -> bool:
            if int(tl_index) < 0 or int(tl_index) >= len(phase_state):
                return False
            return _is_green_char(phase_state[int(tl_index)])

        t = float(t_now)
        segs: List[Tuple[float, float]] = []
        # Walk multiple cycles ahead (prediction horizon); use actual remaining time for the current phase.
        cycles = max(1, int(getattr(args, "horizon_cycles", 3) or 3))
        for k in range(max(1, int(len(phases) * cycles))):
            idx = (cur_idx + k) % len(phases)
            dur = float(remaining) if k == 0 else float(getattr(phases[idx], "duration", 0.0))
            dur = max(0.0, float(dur))
            if dur <= 1e-6:
                continue
            st = str(getattr(phases[idx], "state", ""))
            if _phase_is_green(st):
                segs.append((float(t), float(t + dur)))
            t += dur

        # Merge contiguous segments (numerical tolerance).
        merged: List[Tuple[float, float]] = []
        for a, b in segs:
            if not merged:
                merged.append((float(a), float(b)))
                continue
            pa, pb = merged[-1]
            if float(a) <= float(pb) + 1e-6:
                merged[-1] = (float(pa), float(max(pb, b)))
            else:
                merged.append((float(a), float(b)))

        predicted_green_cache[cache_key] = (conn_state, float(remaining), list(merged))
        return conn_state, float(remaining), merged

    def _decide_tls_micro_adjust_for_bus(
        *,
        bus_id: str,
        tl_id: str,
        tl_index: int,
        tl_dist: float,
        t_now: float,
        rec_speed: float,
        headway_error: float,
        delta_t_max_s: float,
    ) -> Tuple[str, float, Dict[str, object]]:
        """Decide one per-bus *request* for TLS micro adjustment (EXTEND/CALLBACK).

        This is a lightweight, reactive policy used in global mode:
        - Avoid "helping" a bus that is clearly early (headway too small) to reduce bunching.
        - EXTEND when the connection is green now but the bus would arrive after green ends.
        - CALLBACK when the connection is red now and the bus would arrive before next green starts.
        """
        diag: Dict[str, object] = {
            "bus_id": str(bus_id),
            "tl_id": str(tl_id),
            "tl_index": int(tl_index),
            "tl_dist": float(tl_dist),
            "headway_error": float(headway_error),
        }
        if float(delta_t_max_s) <= 1e-6 or float(tl_dist) < 0.0:
            return "KEEP", 0.0, diag

        # Avoid granting priority to an "early" bus (too close to its front bus), which would
        # typically worsen bunching. (Headway error = headway - expected_headway.)
        early_threshold = -2.0  # seconds
        if float(headway_error) < float(early_threshold):
            diag["skip_reason"] = "headway_too_small"
            return "KEEP", 0.0, diag

        v_est = max(0.5, float(rec_speed))
        t_eta = float(t_now) + float(tl_dist) / v_est
        diag["t_eta"] = float(t_eta)
        diag["v_est"] = float(v_est)

        conn_state, remaining, green_segs = _predict_green_segments_from_now(str(tl_id), int(tl_index), float(t_now))
        diag["conn_state"] = str(conn_state or "")
        diag["remaining_to_switch"] = float(remaining)
        if not green_segs:
            diag["skip_reason"] = "no_green_segments"
            return "KEEP", 0.0, diag

        is_green_now = _is_green_char(str(conn_state or ""))
        # Safety margin: request the green change slightly *before* the bus arrival time to reduce
        # last-moment braking (helps green_wave_rate which counts stops in the last 50m).
        guard = 1.0  # seconds

        if is_green_now:
            # Find the current green segment (should start at t_now) and its end.
            green_end = None
            for a, b in green_segs:
                if float(a) <= float(t_now) + 1e-6 <= float(b) + 1e-6:
                    green_end = float(b)
                    break
            if green_end is None:
                green_end = float(t_now) + float(remaining)
            diag["green_end"] = float(green_end)
            dt_need = float(t_eta) - float(green_end) + float(guard)
            if dt_need > 0.1:
                dt = float(min(float(dt_need), float(delta_t_max_s)))
                return "GREEN_EXTEND", float(dt), diag
            diag["skip_reason"] = "eta_in_green"
            return "KEEP", 0.0, diag

        # Red now: find the next green segment start.
        next_start = None
        next_end = None
        for a, b in green_segs:
            if float(a) > float(t_now) + 1e-6:
                next_start = float(a)
                next_end = float(b)
                break
        if next_start is None:
            diag["skip_reason"] = "no_future_green"
            return "KEEP", 0.0, diag
        diag["next_green_start"] = float(next_start)
        diag["next_green_end"] = float(next_end) if next_end is not None else None
        if float(t_eta) >= float(next_start) - 1e-6:
            diag["skip_reason"] = "eta_after_green_start"
            return "KEEP", 0.0, diag

        # Need to advance the schedule so that green starts before we arrive.
        dt_need = float(next_start) - float(t_eta) + float(guard)
        max_cb = max(0.0, float(remaining) - 0.1)
        dt = float(min(float(delta_t_max_s), float(max_cb), float(dt_need)))
        if dt > 0.1:
            return "GREEN_CALLBACK", float(dt), diag
        diag["skip_reason"] = "callback_not_feasible"
        return "KEEP", 0.0, diag

    def _refine_planned_tls_request(
        *,
        bus_id: str,
        tl_id: str,
        tl_index: int,
        tl_dist: float,
        t_now: float,
        target_toa: float,
        headway_error: float,
        planned_action: str,
        planned_delta_t: float,
        delta_t_max_s: float,
    ) -> Tuple[str, float, Dict[str, object]]:
        """Recompute the TLS action against the current phase state using the planned ToA."""
        diag: Dict[str, object] = {
            "bus_id": str(bus_id),
            "tl_id": str(tl_id),
            "tl_index": int(tl_index),
            "tl_dist": float(tl_dist),
            "target_toa": float(target_toa),
            "planned_action": str(planned_action),
            "planned_delta_t": float(planned_delta_t),
        }

        valid_planned = str(planned_action) in ("GREEN_EXTEND", "GREEN_CALLBACK") and float(planned_delta_t) > 0.0
        if float(delta_t_max_s) <= 1e-6 or float(tl_dist) < 0.0 or float(target_toa) <= float(t_now) + 1e-6:
            if valid_planned:
                diag["source"] = "planned_fallback_invalid_refine"
                return str(planned_action), float(min(float(planned_delta_t), float(delta_t_max_s))), diag
            diag["source"] = "keep_invalid_refine"
            return "KEEP", 0.0, diag

        desired_travel = max(0.1, float(target_toa) - float(t_now))
        desired_speed = float(tl_dist) / float(desired_travel) if float(tl_dist) > 1e-6 else 0.5
        desired_speed = max(0.5, min(float(args.max_speed), float(desired_speed)))
        dyn_action, dyn_delta, dyn_diag = _decide_tls_micro_adjust_for_bus(
            bus_id=str(bus_id),
            tl_id=str(tl_id),
            tl_index=int(tl_index),
            tl_dist=float(tl_dist),
            t_now=float(t_now),
            rec_speed=float(desired_speed),
            headway_error=float(headway_error),
            delta_t_max_s=float(delta_t_max_s),
        )
        diag["desired_speed"] = float(desired_speed)
        diag["dynamic_diag"] = dict(dyn_diag)
        if str(dyn_action) in ("GREEN_EXTEND", "GREEN_CALLBACK") and float(dyn_delta) > 0.0:
            diag["source"] = "target_toa_refine"
            return str(dyn_action), float(min(float(dyn_delta), float(delta_t_max_s))), diag

        if valid_planned:
            diag["source"] = "planned_fallback"
            return str(planned_action), float(min(float(planned_delta_t), float(delta_t_max_s))), diag

        diag["source"] = "keep"
        return "KEEP", 0.0, diag

    # Random incident behaviors (simulate sudden slow/brake/stop events)
    incidents_enabled: bool = not bool(args.no_incidents)
    incident_active: Dict[str, Dict[str, object]] = {}
    next_targeted_incident_time: Dict[str, float] = {}
    incident_stats: Dict[str, object] = {
        "events_total": 0,
        "by_kind": defaultdict(int),
        "by_target_vehicle_type": defaultdict(int),
    }

    # Solver-level diagnostics (helps判断“是否频繁降级”)
    hier_solver_stats: Dict[str, int] = defaultdict(int)
    hier_exec_mode_stats: Dict[str, int] = defaultdict(int)

    # Repeated bus-stop service (once per loop)
    stop_duration_by_bus: Dict[str, float] = {
        "bus_1": float(args.stop_duration_bus1),
        "bus_2": float(args.stop_duration_bus2),
        "bus_3": float(args.stop_duration_bus3),
    }
    stop_duration_s: float = float(args.stop_duration_bus2)  # fallback/legacy default
    served_stops_in_loop: Dict[str, set[str]] = {bus_id: set() for bus_id in target_bus_ids}
    stop_wait_until: Dict[str, float] = {}
    stop_waiting_at: Dict[str, str] = {}
    stop_wait_started_at: Dict[str, float] = {}
    algo_stop_override_buses: set[str] = set()
    # Predictive stop dwell planning (one-shot before entering stop) for global-family modes.
    # This emulates real-vehicle "compute once before arriving, then execute fixed dwell" behavior.
    predictive_stop_dwell_enabled: bool = control_mode in ("global", "global_joint", "global_doc")
    stop_dwell_trigger_dist_m: float = 50.0
    stop_dwell_arrival_guard_m: float = 5.0
    stop_dwell_k_hold: float = 0.7
    planned_stop_dwell: Dict[str, Dict[str, object]] = {}

    sumo_process: Optional[subprocess.Popen] = None
    try:
        # Reset algo-io dump file (avoid appending across runs)
        if bool(args.dump_algoio):
            try:
                with open(algo_io_dump_path, "w", encoding="utf-8") as f:
                    f.write("")
            except Exception:
                pass

        sumo_process = _start_sumo(

            sumocfg_path=sumocfg_path,
            step_length=args.step_length,
            gui=not args.nogui,
            seed=args.seed,
            use_libsumo=use_libsumo,
            output_dir=output_dir,
            ignore_route_errors=bool(args.ignore_route_errors),
            write_logs=bool(args.sumo_log),
        )

        # Pre-calculate route length for accurate distance tracking.
        # Prefer edge lengths (robust to lane id naming), fallback to lane.getLength.
        route_length = 0.0
        for edge_id in bus_route_edges:
            length = None
            try:
                length = float(traci.edge.getLength(str(edge_id)))
            except Exception:
                length = None
            if length is None:
                try:
                    length = float(traci.lane.getLength(f"{edge_id}_0"))
                except Exception:
                    length = None
            if isinstance(length, (int, float)) and float(length) > 0:
                route_length += float(length)

        if float(route_length) <= 1.0:
            route_length = float(args.route_length)
        print(f"[run_algorithm_test] Route length: {route_length:.2f}m")

        # Ensure hierarchical controller uses the same loop length (ring gap modeling).
        try:
            hierarchical_config.route_length = float(route_length)
        except Exception:
            pass

        # Build station global distance anchors for headway stats.
        station_positions: Dict[str, float] = {}
        edge_offsets: Dict[str, float] = {}
        offset = 0.0
        for edge_id in bus_route_edges:
            edge_offsets[str(edge_id)] = float(offset)
            length = None
            try:
                length = float(traci.edge.getLength(str(edge_id)))
            except Exception:
                length = None
            if length is None:
                try:
                    length = float(traci.lane.getLength(f"{edge_id}_0"))
                except Exception:
                    length = None
            if isinstance(length, (int, float)) and float(length) > 0:
                offset += float(length)
        for stop_id, stop_def in bus_stops.items():
            edge_id = str(stop_def.lane_id).rsplit("_", 1)[0]
            if edge_id not in edge_offsets:
                continue
            pos = float(edge_offsets[edge_id]) + float(stop_def.center_pos)
            if float(route_length) > 1.0:
                pos = float(pos) % float(route_length)
            station_positions[str(stop_id)] = float(pos)
        if collector.start_edge:
            base = float(edge_offsets.get(str(collector.start_edge), 0.0))
            station_positions.setdefault(str(collector.start_edge), base)
        collector.set_station_positions(station_positions, float(route_length))

        # Social roaming edges: restrict to the passenger-drivable SCC of the bus corridor.
        # This avoids selecting unreachable / non-drivable edges (e.g. footways) which can trigger route errors.
        try:
            anchor_edge = str(bus_route_edges[0]) if bus_route_edges else "E00"
            roaming_edges = _load_passenger_scc_edges(net_xml_path, anchor_edge=anchor_edge)
            print(f"[run_algorithm_test] Social roaming edge set (SCC@{anchor_edge}): {len(roaming_edges)} edges")
        except Exception as e:
            roaming_edges = [e for e in traci.edge.getIDList() if _is_routable_edge(str(e))]
            print(f"[run_algorithm_test] Warning: fallback roaming edge set from TraCI ({e}); edges={len(roaming_edges)}")
        if not roaming_edges:
            print("[run_algorithm_test] Warning: no roaming edges found; social vehicles will use the corridor loop.")
        rng = random.Random(args.seed)

        while True:
            traci.simulationStep()
            sim_time = float(traci.simulation.getTime())

            # Hard stop to avoid infinite runs
            if sim_time >= float(args.max_sim_time):
                print(f"[run_algorithm_test] Reached max simulation time: {sim_time:.1f}s")
                break

            active_ids = set(traci.vehicle.getIDList())
            active_buses = [bus_id for bus_id in target_bus_ids if bus_id in active_ids]

            # Configure + cap speed for social vehicles (once when they appear)
            for veh_id in active_ids:
                if veh_id in target_bus_ids or veh_id in configured_social:
                    continue
                try:
                    if traci.vehicle.getTypeID(veh_id) not in social_vtype_ids:
                        continue
                    traci.vehicle.setMaxSpeed(veh_id, float(args.max_speed))
                except traci.exceptions.TraCIException:
                    continue
                configured_social.add(veh_id)

            # Keep social vehicles roaming: when they are about to finish their route, re-target them
            for veh_id in configured_social:
                if veh_id not in active_ids:
                    continue
                try:
                    edge_id = str(traci.vehicle.getRoadID(veh_id))
                    route = list(traci.vehicle.getRoute(veh_id))
                    route_index = int(traci.vehicle.getRouteIndex(veh_id))
                    vtype = str(traci.vehicle.getTypeID(veh_id))
                except traci.exceptions.TraCIException:
                    continue

                if not _is_routable_edge(edge_id) or not route:
                    continue

                # Reroute only when the vehicle is on the last edge of its current route
                on_last_edge = route_index >= max(0, len(route) - 1)
                if on_last_edge:
                    if not social_rerouted_on_last_edge.get(veh_id, False):
                        reroute_ok = False

                        # Prefer changeTarget() if available: it lets SUMO compute a valid route from the
                        # *actual* vehicle position and avoids route-disconnect errors that can abort SUMO.
                        if hasattr(traci.vehicle, "changeTarget"):
                            for _ in range(20):
                                target = str(rng.choice(roaming_edges)) if roaming_edges else ""
                                if not _is_routable_edge(target) or target == edge_id:
                                    continue
                                try:
                                    traci.vehicle.changeTarget(veh_id, target)  # type: ignore[attr-defined]
                                    reroute_ok = True
                                    break
                                except traci.exceptions.TraCIException:
                                    continue

                        # Fallback: explicitly set a concrete route using findRoute() (connected edges).
                        if not reroute_ok:
                            new_route = _build_social_roaming_route(
                                from_edge=edge_id,
                                vtype=vtype,
                                candidate_edges=roaming_edges,
                                rng=rng,
                                bus_route_edges=bus_route_edges,
                            )
                            if new_route is not None:
                                try:
                                    traci.vehicle.setRoute(veh_id, new_route)
                                    reroute_ok = True
                                except traci.exceptions.TraCIException:
                                    reroute_ok = False

                        # Only mark as "done" when a reroute actually succeeded; otherwise keep trying
                        # in subsequent steps to avoid the vehicle reaching route end and triggering SUMO abort.
                        social_rerouted_on_last_edge[veh_id] = bool(reroute_ok)
                else:
                    social_rerouted_on_last_edge[veh_id] = False

            # No buses yet, keep stepping
            if not active_buses:
                continue

            # Configure buses once
            for bus_id in active_buses:
                if bus_id in configured_buses:
                    continue
                try:
                    traci.vehicle.setLaneChangeMode(bus_id, 0)  # avoid overtaking -> stable tail/head ordering
                    traci.vehicle.setSpeedMode(bus_id, 31)  # keep safety constraints (signals / right-of-way / etc.)
                except traci.exceptions.TraCIException:
                    pass
                configured_buses.add(bus_id)

            # Update metrics + detect events
            lane_id_by_bus: Dict[str, str] = {}
            lane_pos_by_bus: Dict[str, float] = {}
            for bus_id in active_buses:
                prev_stopped = False
                if bus_id in collector.buses:
                    prev_stopped = bool(collector.buses[bus_id].last_was_stopped)
                try:
                    speed = float(traci.vehicle.getSpeed(bus_id))
                    edge_id = str(traci.vehicle.getRoadID(bus_id))
                    lane_pos = float(traci.vehicle.getLanePosition(bus_id))
                    lane_id = str(traci.vehicle.getLaneID(bus_id))
                    try:
                        x, y = traci.vehicle.getPosition(bus_id)
                    except traci.exceptions.TraCIException:
                        x, y = None, None
                except traci.exceptions.TraCIException:
                    continue
                lane_id_by_bus[str(bus_id)] = str(lane_id)
                lane_pos_by_bus[str(bus_id)] = float(lane_pos)

                # Keep buses circulating when entering E90.
                if edge_id == "E90":
                    if not route_extended_on_e90.get(bus_id, False):
                        try:
                            traci.vehicle.setRoute(bus_id, ["E90"] + bus_route_edges)
                        except traci.exceptions.TraCIException:
                            pass
                        route_extended_on_e90[bus_id] = True
                else:
                    route_extended_on_e90[bus_id] = False

                loop_completed = collector.update_bus_state(
                    bus_id=bus_id,
                    time=sim_time,
                    speed=speed,
                    edge_id=edge_id,
                    lane_position=lane_pos,
                    x=x,
                    y=y,
                )
                if loop_completed:
                    # Optional: record loop boundary as a "station" for extra diagnostics
                    collector.record_station_arrival(bus_id, collector.start_edge, sim_time)
                    served_stops_in_loop[bus_id] = set()
                    planned_stop_dwell.pop(str(bus_id), None)

                # Bus stop arrival detection (once per visit)
                per_bus_state = stop_inside_state.setdefault(bus_id, {})
                current_stop_id = None
                for stop_id, stop_def in bus_stops.items():
                    inside = (
                        lane_id == stop_def.lane_id
                        and stop_def.start_pos <= lane_pos <= stop_def.end_pos
                    )
                    was_inside = per_bus_state.get(stop_id, False)
                    if inside and not was_inside:
                        collector.record_station_arrival(bus_id, stop_id, sim_time)
                    per_bus_state[stop_id] = inside
                    if inside and current_stop_id is None:
                        current_stop_id = stop_id

                    # Start repeated dwell control (only once per loop for each stop)
                    if inside and (stop_id not in served_stops_in_loop[bus_id]) and (bus_id not in stop_wait_until):
                        served_stops_in_loop[bus_id].add(stop_id)

                        this_stop_duration = float(stop_duration_by_bus.get(str(bus_id), float(stop_duration_s)))
                        if predictive_stop_dwell_enabled:
                            planned = planned_stop_dwell.get(str(bus_id))
                            if isinstance(planned, dict) and str(planned.get("stop_id") or "") == str(stop_id):
                                try:
                                    dur = float(planned.get("planned_total_dwell_s", this_stop_duration))
                                    if dur > 0.0:
                                        this_stop_duration = float(dur)
                                except Exception:
                                    pass
                                planned_stop_dwell.pop(str(bus_id), None)
                        collector.record_planned_stop(bus_id, this_stop_duration)
                        stop_wait_until[bus_id] = sim_time + this_stop_duration
                        stop_waiting_at[bus_id] = stop_id
                        stop_wait_started_at[bus_id] = sim_time


                # Traffic light pass detection (rough)
                try:
                    tls_data = traci.vehicle.getNextTLS(bus_id)
                except traci.exceptions.TraCIException:
                    tls_data = []

                current_tls = None
                if tls_data:
                    tl_id, tl_index, tl_dist, tl_state = tls_data[0]
                    current_tls = (str(tl_id), float(tl_dist), str(tl_state))
                    next_tls_for_bus[bus_id] = (str(tl_id), int(tl_index), float(tl_dist))
                    lookahead = max(0, int(getattr(args, "tls_lookahead", 0) or 0))
                    tls_list: List[Tuple[str, int, float, str]] = []
                    if lookahead > 0:
                        for item in tls_data[:lookahead]:
                            try:
                                _id, _idx, _dist, _state = item
                                tls_list.append((str(_id), int(_idx), float(_dist), str(_state)))
                            except Exception:
                                continue
                    next_tls_list_for_bus[bus_id] = tls_list
                else:
                    next_tls_for_bus[bus_id] = None
                    next_tls_list_for_bus[bus_id] = []

                prev_tls = last_tls_seen.get(bus_id)
                if prev_tls is not None:
                    prev_id, prev_dist, prev_state = prev_tls
                    passed = (current_tls is None) or (current_tls[0] != prev_id)
                    if passed and prev_dist <= float(args.tl_pass_threshold):
                        was_green = "g" in prev_state.lower()
                        wait_time = 0.0
                        had_stop = False

                        state = tls_approach_state.get(bus_id)
                        if state is not None and state.get("tl_id") == prev_id:
                            if bool(state.get("waiting", False)) and state.get("wait_start") is not None:
                                state["wait_time"] = float(state.get("wait_time", 0.0)) + (sim_time - float(state["wait_start"]))
                                state["waiting"] = False
                                state["wait_start"] = None
                            wait_time = float(state.get("wait_time", 0.0))
                            had_stop = wait_time > 1e-6
                            tls_approach_state.pop(bus_id, None)

                        collector.record_traffic_light_pass(
                            bus_id, prev_id, sim_time, was_green, wait_time=wait_time, had_stop=had_stop
                        )
                        tl_pass_events.append(
                            {
                                "time": float(sim_time),
                                "bus_id": str(bus_id),
                                "tl_id": str(prev_id),
                                "was_green": bool(was_green),
                                "wait_time": float(wait_time),
                                "had_stop": bool(had_stop),
                            }
                        )

                last_tls_seen[bus_id] = current_tls

                # Track waiting near upcoming TLS (must run after pass detection).
                if current_tls is not None and current_tls[1] <= tls_approach_distance_m:
                    tl_id = current_tls[0]
                    state = tls_approach_state.get(bus_id)
                    if state is None or state.get("tl_id") != tl_id:
                        state = {"tl_id": tl_id, "wait_time": 0.0, "waiting": False, "wait_start": None}
                        tls_approach_state[bus_id] = state

                    if speed < collector.stop_threshold:
                        if not bool(state.get("waiting", False)):
                            state["waiting"] = True
                            state["wait_start"] = sim_time
                    else:
                        if bool(state.get("waiting", False)) and state.get("wait_start") is not None:
                            state["wait_time"] = float(state.get("wait_time", 0.0)) + (
                                sim_time - float(state["wait_start"])
                            )
                            state["waiting"] = False
                            state["wait_start"] = None
                else:
                    # Leaving the approach zone: close any ongoing waiting segment to avoid overcounting
                    state = tls_approach_state.get(bus_id)
                    if state is not None and bool(state.get("waiting", False)) and state.get("wait_start") is not None:
                        state["wait_time"] = float(state.get("wait_time", 0.0)) + (
                            sim_time - float(state["wait_start"])
                        )
                        state["waiting"] = False
                        state["wait_start"] = None

                # Stop event logging (once per stop start)
                now_stopped = speed < collector.stop_threshold
                if now_stopped and not prev_stopped:
                    planned_stop_remaining = None
                    if bus_id in stop_wait_until:
                        planned_stop_remaining = max(0.0, float(stop_wait_until[bus_id]) - float(sim_time))

                    planned_active = bool(planned_stop_remaining and planned_stop_remaining > 1e-3)
                    at_stop = bool(current_stop_id) or planned_active

                    tls_id = None
                    tls_state = None
                    tls_dist = None
                    if current_tls is not None:
                        tls_id = str(current_tls[0])
                        tls_dist = float(current_tls[1])
                        tls_state = str(current_tls[2])

                    reason = "unknown"
                    front_gap = None
                    front_rel_speed = None
                    if planned_active or current_stop_id:
                        reason = "planned_stop"
                    elif tls_state and "r" in tls_state.lower():
                        reason = "red_light"
                    else:
                        try:
                            leader = traci.vehicle.getLeader(bus_id, 200.0)
                            if leader:
                                front_gap = float(leader[1])
                                try:
                                    leader_speed = float(traci.vehicle.getSpeed(str(leader[0])))
                                    front_rel_speed = leader_speed - float(speed)
                                except traci.exceptions.TraCIException:
                                    front_rel_speed = None
                        except traci.exceptions.TraCIException:
                            pass
                        if front_gap is not None and front_gap < float(args.safety_gap_min) * 1.2:
                            reason = "car_following"

                    try:
                        global_distance = float(traci.vehicle.getDistance(bus_id))
                    except traci.exceptions.TraCIException:
                        global_distance = None

                    collector.record_stop_event(StopEvent(
                        time=float(sim_time),
                        bus_id=str(bus_id),
                        edge_id=str(edge_id),
                        lane_id=str(lane_id),
                        lane_pos=float(lane_pos),
                        speed=float(speed),
                        reason=str(reason),
                        tls_id=tls_id,
                        tls_state=tls_state,
                        tls_dist=tls_dist,
                        stop_id=str(current_stop_id) if current_stop_id else None,
                        at_stop=bool(at_stop),
                        planned_stop_remaining=planned_stop_remaining,
                        front_gap=front_gap,
                        front_rel_speed=front_rel_speed,
                        loop_count=int(collector.get_bus_loop_count(bus_id)),
                        global_distance=global_distance,
                    ))

            # --- Incident behaviors: update active incidents ---
            if incidents_enabled and incident_active:
                for veh_id in list(incident_active.keys()):
                    if veh_id not in active_ids:
                        incident_active.pop(veh_id, None)
                        continue
                    end_time = float(incident_active[veh_id].get("end_time", 0.0))
                    kind = str(incident_active[veh_id].get("kind", ""))
                    target_speed = float(incident_active[veh_id].get("target_speed", args.max_speed))
                    if sim_time >= end_time:
                        try:
                            traci.vehicle.setSpeed(veh_id, -1)
                            traci.vehicle.setMaxSpeed(veh_id, float(args.max_speed))
                        except traci.exceptions.TraCIException:
                            pass
                        incident_active.pop(veh_id, None)
                        continue

                    # keep enforcing during the event
                    try:
                        if kind in ("brake", "stop"):
                            traci.vehicle.setSpeed(veh_id, 0.0)
                        elif kind == "slow":
                            traci.vehicle.setMaxSpeed(veh_id, float(target_speed))
                    except traci.exceptions.TraCIException:
                        pass

            # --- Incident behaviors: targeted triggers on bus leaders (single-lane perturbations) ---
            if incidents_enabled:
                for bus_id in active_buses:
                    if bus_id not in next_targeted_incident_time:
                        next_targeted_incident_time[bus_id] = sim_time + random.uniform(
                            float(args.incident_min_interval), float(args.incident_max_interval)
                        )
                    if sim_time < next_targeted_incident_time[bus_id]:
                        continue

                    # schedule next attempt first (even if this attempt fails)
                    next_targeted_incident_time[bus_id] = sim_time + random.uniform(
                        float(args.incident_min_interval), float(args.incident_max_interval)
                    )

                    # find a leader that can actually affect this bus
                    try:
                        leader = traci.vehicle.getLeader(bus_id, float(args.incident_trigger_distance))
                    except traci.exceptions.TraCIException:
                        leader = None

                    if not leader:
                        continue
                    leader_id = str(leader[0])
                    if not leader_id or leader_id in target_bus_ids or leader_id in incident_active:
                        continue

                    try:
                        leader_type = traci.vehicle.getTypeID(leader_id)
                    except traci.exceptions.TraCIException:
                        continue
                    if leader_type not in social_vtype_ids:
                        continue

                    duration = random.uniform(float(args.incident_min_duration), float(args.incident_max_duration))
                    kind = random.choices(
                        population=["slow", "brake", "stop"],
                        weights=[0.55, 0.25, 0.20],
                        k=1,
                    )[0]
                    target_speed = float(args.max_speed)
                    if kind == "slow":
                        target_speed = random.uniform(1.0, 2.5)  # 3.6~9 km/h

                    # start event
                    incident_active[leader_id] = {
                        "kind": kind,
                        "start_time": float(sim_time),
                        "end_time": sim_time + duration,
                        "target_speed": target_speed,
                        "affected_bus_id": str(bus_id),
                    }
                    incident_stats["events_total"] = int(incident_stats["events_total"]) + 1
                    incident_stats["by_kind"][kind] += 1
                    incident_stats["by_target_vehicle_type"][leader_type] += 1
                    try:
                        # immediate effect
                        if kind == "slow":
                            traci.vehicle.setMaxSpeed(leader_id, float(target_speed))
                        else:
                            # soft brake if supported, else hard setSpeed
                            if hasattr(traci.vehicle, "slowDown"):
                                traci.vehicle.slowDown(leader_id, 0.0, min(3.0, duration))
                            traci.vehicle.setSpeed(leader_id, 0.0)
                    except traci.exceptions.TraCIException:
                        pass

            # End condition: bus_3 completes N loops
            if collector.get_bus_loop_count("bus_3") >= int(args.target_loops):
                print(f"[run_algorithm_test] bus_3 reached {args.target_loops} loops @ {sim_time:.1f}s")
                break

            # Algorithm step: compute + apply max speed for all active buses
            tl_pass_events: List[Dict[str, object]] = []
            ordered_buses, bus_distances = _sort_buses_tail_to_head(active_buses, collector, route_length)
            road_info_list, speed_list, tl_info_list, tl_id_list = extractor.get_algorithm_input(ordered_buses)

            # Update global trajectory history (for spacetime headways).
            global_spacetime_gaps: Dict[str, float] = {}
            realtime_spacetime_gaps: Dict[str, float] = {}
            realtime_headway_source: Dict[str, str] = {}
            for bus_id, dist in bus_distances.items():
                if dist is None or float(dist) < 0:
                    continue
                collector.update_trajectory(str(bus_id), float(dist), float(sim_time))

            # Compute spacetime headways for adjacent pairs (tail->head).
            for i in range(len(ordered_buses) - 1):
                rear_bus = ordered_buses[i]
                front_bus = ordered_buses[i + 1]
                rear_dist = bus_distances.get(rear_bus, -1)
                if rear_dist is None or float(rear_dist) < 0:
                    continue
                h_s = collector.calculate_spacetime_headway(
                    rear_bus_id=str(rear_bus),
                    front_bus_id=str(front_bus),
                    time=float(sim_time),
                    rear_dist=float(rear_dist),
                )
                # 真实“时空车头时距”：前车通过后车当前位置（rear_dist）的时间与当前时刻的差
                # H = T_now - T_front_pass(rear_dist)
                h_true = -1.0
                h_station = -1.0
                source = "missing"
                if h_s >= 0.0:
                    h_true = float(h_s)
                    source = "spacetime"
                else:
                    h_station = float(
                        collector.get_latest_station_headway(
                            rear_bus_id=str(rear_bus),
                            front_bus_id=str(front_bus),
                        )
                    )
                    if h_station >= 0.0:
                        h_true = float(h_station)
                        source = "station"
                if h_true >= 0.0:
                    realtime_spacetime_gaps[str(rear_bus)] = float(h_true)
                    realtime_headway_source[str(rear_bus)] = str(source)

                # 控制用“投影头时距”（不是轨迹预测，只是把空间间隔按一个名义速度换算成秒）：
                # H_proj = gap_dist / v_nom。这里 v_nom 取 args.max_speed。
                v_nom = float(args.max_speed)  # 20km/h ~ 5.56m/s
                if rear_dist >= 0 and bus_distances.get(front_bus) is not None:
                    front_dist = bus_distances[front_bus]
                    gap = float(front_dist) - float(rear_dist)
                    h_proj = gap / max(1.0, v_nom)
                    global_spacetime_gaps[str(rear_bus)] = float(h_proj)
                elif h_true >= 0.0:
                    # 回退：没有 gap 则用真实时距（仅用于可观测/防空值）
                    global_spacetime_gaps[str(rear_bus)] = float(h_true)

            # Record realtime headways (distance gap between consecutive buses)
            # ordered_buses: index 0 = tail (rear), index -1 = head (front)
            # 1. Standard pairs: Tail->Mid, Mid->Head
            for i in range(len(ordered_buses) - 1):
                rear_bus = ordered_buses[i]
                front_bus = ordered_buses[i + 1]
                rear_dist = bus_distances.get(rear_bus, -1)
                front_dist = bus_distances.get(front_bus, -1)
                if rear_dist >= 0 and front_dist >= 0:
                    distance_gap = front_dist - rear_dist
                    rear_speed = speed_list[i] if i < len(speed_list) else 0.1
                    collector.record_realtime_headway(
                        time=sim_time,
                        front_bus=front_bus,
                        rear_bus=rear_bus,
                        distance_gap=distance_gap,
                        rear_bus_speed=rear_speed,
                        spacetime_headway=realtime_spacetime_gaps.get(str(rear_bus), -1.0),
                        projected_headway=global_spacetime_gaps.get(str(rear_bus), -1.0),
                        headway_source=realtime_headway_source.get(str(rear_bus), ""),
                    )
            hier_per_bus_plan: Dict[str, Dict[str, object]] = {}
            hier_signal_plan_by_tl: Dict[str, Dict[str, object]] = {}
            hier_extra_dwell_by_bus: Dict[str, float] = {}

            # Build snapshots and compute plans (fleet-level only).
            # - global: fleet speed guidance + heuristic TLS micro-adjust
            # - global_joint: ungrouped joint optimization with L2 signal actions
            # - global_doc: document-inspired event-aware joint optimization
            recommendations: Dict[str, Tuple[float, object, float]] = {}
            global_headways_map_ctrl: Dict[str, float] = dict(global_spacetime_gaps)  # projected (gap/v_nom)
            global_headways_map_true: Dict[str, float] = dict(realtime_spacetime_gaps)  # true spacetime/station headway
            global_headways_map: Dict[str, float] = dict(global_headways_map_ctrl)
            global_headways_map.update(global_headways_map_true)

            # Predictive stop dwell planning: compute ONCE while approaching the next stop, then latch.
            if predictive_stop_dwell_enabled:
                max_extra = max(0.0, float(args.max_extra_dwell))
                H_target = float(args.expected_headway)
                for idx, bus_id in enumerate(ordered_buses):
                    bus_id = str(bus_id)
                    if bus_id in stop_wait_until:
                        continue
                    lane_id = lane_id_by_bus.get(bus_id)
                    lane_pos = lane_pos_by_bus.get(bus_id)
                    if lane_id is None or lane_pos is None:
                        continue

                    served = served_stops_in_loop.get(bus_id, set())
                    # Find the nearest upcoming stop on the current lane.
                    next_stop_id = None
                    next_stop_dist = None
                    for stop_id, stop_def in bus_stops.items():
                        if stop_id in served:
                            continue
                        if str(stop_def.lane_id) != str(lane_id):
                            continue
                        dist_to_stop = float(stop_def.start_pos) - float(lane_pos)
                        if dist_to_stop <= 0.0:
                            continue
                        if next_stop_dist is None or float(dist_to_stop) < float(next_stop_dist):
                            next_stop_dist = float(dist_to_stop)
                            next_stop_id = str(stop_id)

                    if next_stop_id is None or next_stop_dist is None:
                        continue
                    if not (float(stop_dwell_arrival_guard_m) < float(next_stop_dist) < float(stop_dwell_trigger_dist_m)):
                        continue

                    prev = planned_stop_dwell.get(bus_id)
                    if isinstance(prev, dict) and str(prev.get("stop_id") or "") == str(next_stop_id):
                        continue

                    # Headway to rear bus (i-1 -> i). Tail bus has no rear.
                    h_rear = None
                    if idx > 0:
                        rear_bus = str(ordered_buses[idx - 1])
                        try:
                            raw = global_headways_map.get(rear_bus)
                            if raw is not None and float(raw) >= 0.0:
                                h_rear = float(raw)
                        except Exception:
                            h_rear = None

                    err = float(h_rear) - float(H_target) if h_rear is not None else 0.0
                    extra = float(stop_dwell_k_hold) * max(0.0, float(err))
                    extra = float(min(float(max_extra), float(extra)))
                    base = float(stop_duration_by_bus.get(str(bus_id), float(stop_duration_s)))
                    planned_total = float(base) + float(extra)

                    planned_stop_dwell[bus_id] = {
                        "stop_id": str(next_stop_id),
                        "planned_total_dwell_s": float(planned_total),
                        "planned_extra_hold_s": float(extra),
                        "base_dwell_s": float(base),
                        "trigger_time": float(sim_time),
                        "trigger_dist_m": float(next_stop_dist),
                        "h_rear_s": float(h_rear) if h_rear is not None else None,
                        "err_rear_s": float(err),
                        "params": {
                            "trigger_dist_m": float(stop_dwell_trigger_dist_m),
                            "arrival_guard_m": float(stop_dwell_arrival_guard_m),
                            "k_hold": float(stop_dwell_k_hold),
                            "max_extra_hold_s": float(max_extra),
                        },
                    }

            planned_base_dwell_by_bus: Dict[str, float] = {}
            if predictive_stop_dwell_enabled:
                for bus_id, info in planned_stop_dwell.items():
                    if bus_id in stop_wait_until:
                        continue
                    if not isinstance(info, dict):
                        continue
                    try:
                        base_val = float(info.get("base_dwell_s", 0.0) or 0.0)
                    except Exception:
                        base_val = 0.0
                    if base_val > 0.0:
                        planned_base_dwell_by_bus[str(bus_id)] = float(base_val)

            if control_mode in ("global", "global_joint", "global_doc"):
                # Control horizon distance (meters) used only to translate speed setpoints into ToA for L0.
                dist_horizon = float(max(30.0, float(args.max_speed) * float(args.control_time)))
                doc_control_horizon = float(
                    max(
                        float(dist_horizon),
                        float(args.max_speed) * float(args.h_min),
                    )
                )

                vehicles_global: List[HierVehicleState] = []
                for i, bus_id in enumerate(ordered_buses):
                    at_stop = bus_id in stop_wait_until
                    dwell_elapsed = 0.0
                    if at_stop:
                        dwell_elapsed = float(sim_time) - float(stop_wait_started_at.get(bus_id, sim_time))
                        dwell_elapsed = max(0.0, dwell_elapsed)
                    planned_base_dwell = 0.0
                    if predictive_stop_dwell_enabled and not at_stop:
                        planned_base_dwell = float(planned_base_dwell_by_bus.get(str(bus_id), 0.0))

                    accel_val = None
                    try:
                        if hasattr(traci.vehicle, "getAcceleration"):
                            accel_val = float(traci.vehicle.getAcceleration(bus_id))
                    except traci.exceptions.TraCIException:
                        accel_val = None

                    front_gap = None
                    front_rel_speed = None
                    try:
                        leader = traci.vehicle.getLeader(bus_id, 200.0)
                        if leader:
                            leader_id = str(leader[0])
                            front_gap = max(0.0, float(leader[1]))
                            try:
                                leader_speed = float(traci.vehicle.getSpeed(leader_id))
                                self_speed = float(traci.vehicle.getSpeed(bus_id))
                                front_rel_speed = leader_speed - self_speed
                            except traci.exceptions.TraCIException:
                                front_rel_speed = None
                    except traci.exceptions.TraCIException:
                        pass

                    # Upcoming TLS perception (for fleet-global green-window-aware planning).
                    next_tl_id = None
                    next_tl_index = None
                    next_tl_dist = None
                    next_tl_conn_state = None
                    next_tl_remaining = None
                    next_tl_green_segments_abs = None
                    upcoming_tls: List[Dict[str, object]] = []
                    tls_list = next_tls_list_for_bus.get(bus_id) or []
                    for tl_id, tl_index, tl_dist, _tl_state in tls_list:
                        try:
                            conn_state, remaining, green_segs = _predict_green_segments_from_now(
                                str(tl_id), int(tl_index), float(sim_time)
                            )
                            upcoming_tls.append(
                                {
                                    "tl_id": str(tl_id),
                                    "tl_index": int(tl_index),
                                    "tl_dist": float(tl_dist),
                                    "conn_state": str(conn_state) if conn_state is not None else None,
                                    "remaining": float(remaining),
                                    "green_segments_abs": list(green_segs) if green_segs else [],
                                }
                            )
                        except Exception:
                            continue

                    if upcoming_tls:
                        try:
                            first = upcoming_tls[0]
                            next_tl_id = str(first.get("tl_id")) if first.get("tl_id") is not None else None
                            next_tl_index = int(first.get("tl_index")) if first.get("tl_index") is not None else None
                            next_tl_dist = float(first.get("tl_dist")) if first.get("tl_dist") is not None else None
                            next_tl_conn_state = (
                                str(first.get("conn_state")) if first.get("conn_state") is not None else None
                            )
                            next_tl_remaining = float(first.get("remaining") or 0.0)
                            segs = first.get("green_segments_abs") or []
                            next_tl_green_segments_abs = list(segs) if isinstance(segs, list) and segs else None
                        except Exception:
                            pass

                    planning_dist = float(dist_horizon)

                    vehicles_global.append(
                        HierVehicleState(
                            veh_id=str(bus_id),
                            order_index=int(i),  # global tail->head order
                            dist_to_stopline=float(planning_dist),
                            speed=float(speed_list[i]) if i < len(speed_list) else 0.1,
                            accel=accel_val,
                            at_stop=bool(at_stop),
                            dwell_elapsed=float(dwell_elapsed),
                            front_gap=front_gap,
                            front_rel_speed=front_rel_speed,
                            global_distance=float(bus_distances.get(bus_id, 0.0)),
                            pending_stop_duration=(
                                max(0.0, float(stop_wait_until.get(bus_id, sim_time)) - float(sim_time))
                                if at_stop
                                else float(planned_base_dwell)
                            ),
                            next_tl_id=next_tl_id,
                            next_tl_index=next_tl_index,
                            next_tl_dist=next_tl_dist,
                            next_tl_conn_state=next_tl_conn_state,
                            next_tl_remaining=next_tl_remaining,
                            next_tl_green_segments_abs=next_tl_green_segments_abs,
                            upcoming_tls=upcoming_tls if upcoming_tls else None,
                            control_ref_dist=(
                                float(doc_control_horizon) if control_mode == "global_doc" else float(planning_dist)
                            ),
                            signal_ref_dist=float(next_tl_dist) if next_tl_dist is not None else None,
                        )
                    )

                # Disturbance events for document-inspired joint mode.
                # We project active incidents onto the affected bus's near-future corridor.
                disturbance_events: List[HierDisturbanceEvent] = []
                if control_mode == "global_doc" and incidents_enabled and incident_active:
                    for incident_meta in incident_active.values():
                        if not isinstance(incident_meta, dict):
                            continue
                        affected_bus = str(incident_meta.get("affected_bus_id") or "")
                        if not affected_bus:
                            continue
                        center_dist = bus_distances.get(affected_bus)
                        if center_dist is None:
                            continue
                        try:
                            center = float(center_dist)
                        except Exception:
                            continue
                        if center < 0.0:
                            continue

                        kind = str(incident_meta.get("kind") or "")
                        try:
                            end_time = float(incident_meta.get("end_time", 0.0) or 0.0)
                        except Exception:
                            end_time = 0.0
                        remain_s = max(0.0, float(end_time) - float(sim_time))
                        if remain_s <= 0.0:
                            continue

                        if kind == "slow":
                            try:
                                target_speed = float(incident_meta.get("target_speed", args.max_speed) or args.max_speed)
                            except Exception:
                                target_speed = float(args.max_speed)
                            severity = max(0.1, min(float(args.max_speed), float(target_speed)))
                            event_type = "SPEED_LIMIT"
                            span_back = 8.0
                            span_front = 70.0
                        else:
                            severity = max(float(args.step_length), min(15.0, float(remain_s)))
                            event_type = "DELAY"
                            span_back = 8.0
                            span_front = 45.0

                        try:
                            start_time_evt = float(incident_meta.get("start_time", sim_time) or sim_time)
                        except Exception:
                            start_time_evt = float(sim_time)
                        event_tl_id = None
                        try:
                            tls_meta_evt = next_tls_for_bus.get(str(affected_bus))
                            if tls_meta_evt and len(tls_meta_evt) >= 1:
                                event_tl_id = str(tls_meta_evt[0])
                        except Exception:
                            event_tl_id = None

                        disturbance_events.append(
                            HierDisturbanceEvent(
                                event_type=str(event_type),
                                location_start=max(0.0, float(center) - float(span_back)),
                                location_end=float(center) + float(span_front),
                                severity=float(severity),
                                active=True,
                                start_time=float(start_time_evt),
                                end_time=float(end_time),
                                intersection_id=str(event_tl_id) if event_tl_id else None,
                                confidence=1.0,
                            )
                        )

                # Dummy always-green signal (required by Snapshot.validate, not used by fleet-global planner).
                cycle_dummy = 1_000_000.0
                global_signal = HierSignalState(
                    cycle=float(cycle_dummy),
                    green_start_abs=float(sim_time),
                    green_end_abs=float(sim_time) + float(cycle_dummy),
                    phase_note=(
                        "fleet_global_joint"
                        if control_mode == "global_joint"
                        else ("fleet_global_doc" if control_mode == "global_doc" else "fleet_global")
                    ),
                    confidence=1.0,
                )

                joint_plan = None
                doc_joint_plan = None
                doc_joint_cache_by_bus: Dict[str, Dict[str, object]] = {}
                try:
                    fleet_snapshot = HierSnapshot(
                        t_now=float(sim_time),
                        intersection_id="FLEET",
                        vehicles=vehicles_global,
                        signal=global_signal,
                        config=hierarchical_config,
                        global_spacetime_gaps=global_headways_map_true,
                    )

                    if control_mode == "global_doc":
                        try:
                            doc_meta_by_bus: Dict[str, Dict[str, object]] = {}
                            doc_bus_ids = tuple(str(v.veh_id) for v in vehicles_global)
                            if doc_bus_ids != doc_joint_prev_bus_ids:
                                doc_joint_prev_plan = None
                            doc_joint_prev_bus_ids = tuple(doc_bus_ids)

                            doc_signal_vehicles: List[HierVehicleState] = []
                            for new_idx, v in enumerate(vehicles_global):
                                bus_key = str(v.veh_id)
                                tl_id_v = str(getattr(v, "next_tl_id", "") or "")
                                try:
                                    next_dist = float(getattr(v, "next_tl_dist", 0.0) or 0.0)
                                except Exception:
                                    next_dist = 0.0
                                h_raw = global_headways_map_true.get(bus_key)
                                h_err = float(h_raw) - float(args.expected_headway) if h_raw is not None else 0.0
                                signal_active = bool(
                                    tl_control_enabled
                                    and tl_id_v
                                    and next_dist > 1e-6
                                    and next_dist <= float(effective_tl_control_distance)
                                    and not bool(getattr(v, "at_stop", False))
                                )
                                doc_meta_by_bus[bus_key] = {
                                    "tl_id": str(tl_id_v),
                                    "tl_dist": float(next_dist),
                                    "headway_error": float(h_err),
                                    "signal_active": bool(signal_active),
                                }
                                if signal_active:
                                    doc_signal_vehicles.append(
                                        replace(
                                            v,
                                            order_index=int(new_idx),
                                            dist_to_stopline=float(next_dist),
                                            control_ref_dist=float(next_dist),
                                            signal_ref_dist=float(next_dist),
                                            signal_locked_keep=False,
                                        )
                                    )
                                else:
                                    doc_signal_vehicles.append(
                                        replace(
                                            v,
                                            order_index=int(new_idx),
                                            dist_to_stopline=float(dist_horizon),
                                            next_tl_id="__NO_TLS_GROUP",
                                            next_tl_index=None,
                                            next_tl_dist=None,
                                            next_tl_conn_state=None,
                                            next_tl_remaining=None,
                                            next_tl_green_segments_abs=None,
                                            upcoming_tls=None,
                                            control_ref_dist=float(dist_horizon),
                                            signal_ref_dist=float(dist_horizon),
                                            signal_locked_keep=True,
                                        )
                                    )

                            doc_snapshot = HierSnapshot(
                                t_now=float(sim_time),
                                intersection_id="FLEET_DOC_JOINT",
                                vehicles=doc_signal_vehicles,
                                signal=global_signal,
                                config=hierarchical_config,
                                global_spacetime_gaps=global_headways_map_true,
                                events=disturbance_events,
                            )
                            doc_joint_plan = doc_joint_controller.step_doc(
                                doc_snapshot, prev_plan=doc_joint_prev_plan
                            )
                            hier_solver_stats["plans_total"] += 1
                            if bool(getattr(doc_joint_plan, "infeasible_flag", False)):
                                hier_solver_stats["plans_infeasible"] += 1
                                doc_keep_vehicles = [
                                    replace(vv, signal_locked_keep=True) for vv in doc_signal_vehicles
                                ]
                                doc_keep_snapshot = replace(doc_snapshot, vehicles=doc_keep_vehicles)
                                doc_keep_plan = doc_joint_controller.step_doc(
                                    doc_keep_snapshot, prev_plan=doc_joint_prev_plan
                                )
                                hier_solver_stats["plans_total"] += 1
                                if bool(getattr(doc_keep_plan, "infeasible_flag", False)):
                                    hier_solver_stats["plans_infeasible"] += 1
                                full_penalty = float(getattr(doc_joint_plan, "objective_breakdown", {}).get("penalty", 0.0) or 0.0)
                                keep_penalty = float(getattr(doc_keep_plan, "objective_breakdown", {}).get("penalty", 0.0) or 0.0)
                                if (not bool(getattr(doc_keep_plan, "infeasible_flag", False))) or (float(keep_penalty) < float(full_penalty)):
                                    doc_joint_plan = doc_keep_plan
                                    if isinstance(getattr(doc_joint_plan, "debug", None), dict):
                                        doc_joint_plan.debug["doc_keep_only_fallback"] = {
                                            "used": True,
                                            "full_penalty": float(full_penalty),
                                            "keep_penalty": float(keep_penalty),
                                        }
                            doc_joint_prev_plan = doc_joint_plan
                            plan = doc_joint_plan

                            if tl_control_enabled:
                                raw = None
                                if isinstance(getattr(doc_joint_plan, "debug", None), dict):
                                    raw = doc_joint_plan.debug.get("per_vehicle_signal")  # type: ignore[union-attr]
                                raw_req = None
                                if isinstance(getattr(doc_joint_plan, "debug", None), dict):
                                    raw_req = doc_joint_plan.debug.get("per_vehicle_signal_request")  # type: ignore[union-attr]
                                if not isinstance(raw, dict):
                                    g_action = str(getattr(doc_joint_plan.signal_action, "action", "KEEP"))
                                    try:
                                        g_delta = float(getattr(doc_joint_plan.signal_action, "delta_t", 0.0) or 0.0)
                                    except Exception:
                                        g_delta = 0.0
                                    raw = {
                                        str(v.veh_id): {"action": str(g_action), "delta_t": float(g_delta)}
                                        for v in doc_signal_vehicles
                                    }

                                new_doc_cache: Dict[str, Dict[str, object]] = {}
                                if isinstance(raw, dict):
                                    for bus_key, sig in raw.items():
                                        if not isinstance(sig, dict):
                                            continue
                                        meta = doc_meta_by_bus.get(str(bus_key))
                                        if not isinstance(meta, dict):
                                            continue
                                        if not bool(meta.get("signal_active", False)):
                                            continue
                                        action = str(sig.get("action", "KEEP"))
                                        try:
                                            delta = float(sig.get("delta_t", 0.0) or 0.0)
                                        except Exception:
                                            delta = 0.0
                                        if action not in ("GREEN_EXTEND", "GREEN_CALLBACK") or delta <= 0.0:
                                            continue
                                        tl_id = str(meta.get("tl_id", "") or "")
                                        if not tl_id:
                                            continue
                                        new_doc_cache[str(bus_key)] = {
                                            "action": str(action),
                                            "delta_t": float(delta),
                                            "source": "doc_global_l2",
                                            "tl_id": str(tl_id),
                                        }
                                if isinstance(raw_req, dict):
                                    for bus_key, req in raw_req.items():
                                        if not isinstance(req, dict):
                                            continue
                                        meta = doc_meta_by_bus.get(str(bus_key))
                                        if not isinstance(meta, dict):
                                            continue
                                        if not bool(meta.get("signal_active", False)):
                                            continue
                                        action = str(req.get("action", "KEEP"))
                                        try:
                                            delta = float(req.get("delta_t", 0.0) or 0.0)
                                        except Exception:
                                            delta = 0.0
                                        if action not in ("GREEN_EXTEND", "GREEN_CALLBACK") or delta <= 0.0:
                                            continue
                                        tl_id = str(req.get("tl_id", meta.get("tl_id", "")) or "")
                                        if not tl_id:
                                            continue
                                        prev = new_doc_cache.get(str(bus_key))
                                        prev_delta = 0.0
                                        if isinstance(prev, dict):
                                            try:
                                                prev_delta = float(prev.get("delta_t", 0.0) or 0.0)
                                            except Exception:
                                                prev_delta = 0.0
                                        if (not isinstance(prev, dict)) or float(delta) > float(prev_delta):
                                            new_doc_cache[str(bus_key)] = {
                                                "action": str(action),
                                                "delta_t": float(delta),
                                                "source": "doc_global_request",
                                                "tl_id": str(tl_id),
                                                "priority_score": float(req.get("priority_score", 0.0) or 0.0),
                                            }
                                doc_joint_cache_by_bus = new_doc_cache
                        except Exception as e_doc_joint:
                            record_quality(
                                "global_doc_joint_failed",
                                message=f"FLEET_DOC_JOINT failed: {e_doc_joint}",
                                data={"bus_ids": ordered_buses, "events": len(disturbance_events)},
                                severity="warn",
                            )
                            fallback_prev_plan = doc_joint_prev_plan
                            doc_joint_cache_by_bus = {}
                            doc_joint_plan = fallback_prev_plan
                            plan = fallback_prev_plan
                            if plan is not None:
                                record_quality(
                                    "global_doc_exception_hold_prev",
                                    message="FLEET_DOC_JOINT failed; reused previous global_doc plan instead of falling back to fleet-global.",
                                    data={"bus_ids": ordered_buses},
                                    severity="info",
                                )
                            else:
                                record_quality(
                                    "global_doc_exception_no_prev_plan",
                                    message="FLEET_DOC_JOINT failed and no previous global_doc plan was available; no fleet-global fallback was used.",
                                    data={"bus_ids": ordered_buses},
                                    severity="warn",
                                )
                    else:
                        # Non-document modes keep fleet-global as the primary speed controller.
                        plan = hierarchical_controller.step_fleet(fleet_snapshot)
                        hier_solver_stats["plans_total"] += 1
                        if bool(getattr(plan, "infeasible_flag", False)):
                            hier_solver_stats["plans_infeasible"] += 1

                    # In global_joint mode, solve TLS actions jointly at a lower frequency
                    # to keep runtime bounded while preserving per-tick speed control quality.
                    if control_mode == "global_joint":
                        if not tl_control_enabled:
                            joint_signal_cache_by_bus = {}
                        else:
                            refresh_joint = bool(
                                (sim_time - float(joint_signal_last_update))
                                >= max(0.1, float(args.joint_signal_interval))
                            )
                            if refresh_joint:
                                joint_signal_last_update = float(sim_time)
                                joint_candidates: List[Tuple[HierVehicleState, str, float, float]] = []
                                for v in vehicles_global:
                                    tl_id_v = str(getattr(v, "next_tl_id", "") or "")
                                    if not tl_id_v:
                                        continue
                                    try:
                                        next_dist = float(getattr(v, "next_tl_dist", 0.0) or 0.0)
                                    except Exception:
                                        next_dist = 0.0
                                    if next_dist <= 1e-6 or next_dist > float(effective_tl_control_distance):
                                        continue
                                    if bool(getattr(v, "at_stop", False)):
                                        continue
                                    h_raw = global_headways_map_true.get(str(v.veh_id))
                                    h_err = float(h_raw) - float(args.expected_headway) if h_raw is not None else 0.0
                                    joint_candidates.append((v, str(tl_id_v), float(next_dist), float(h_err)))

                                if not joint_candidates:
                                    joint_signal_cache_by_bus = {}
                                    joint_signal_prev_plan = None
                                    joint_signal_prev_bus_ids = tuple()
                                else:
                                    joint_candidates.sort(key=lambda x: int(x[0].order_index))
                                    joint_bus_ids = tuple(str(v.veh_id) for v, _tl_id, _dist, _h_err in joint_candidates)
                                    if joint_bus_ids != joint_signal_prev_bus_ids:
                                        joint_signal_prev_plan = None
                                    joint_signal_prev_bus_ids = tuple(joint_bus_ids)

                                    joint_vehicles: List[HierVehicleState] = []
                                    joint_meta_by_bus: Dict[str, Dict[str, object]] = {}
                                    for new_idx, (v, tl_id_v, next_dist, h_err) in enumerate(joint_candidates):
                                        bus_key = str(v.veh_id)
                                        joint_meta_by_bus[bus_key] = {
                                            "tl_id": str(tl_id_v),
                                            "tl_dist": float(next_dist),
                                            "headway_error": float(h_err),
                                        }
                                        joint_vehicles.append(
                                            replace(
                                                v,
                                                order_index=int(new_idx),
                                                dist_to_stopline=float(next_dist),
                                            )
                                        )

                                    joint_signal = HierSignalState(
                                        cycle=float(cycle_dummy),
                                        green_start_abs=float(sim_time),
                                        green_end_abs=float(sim_time) + float(cycle_dummy),
                                        phase_note="fleet_global_joint_signal",
                                        confidence=1.0,
                                    )
                                    try:
                                        joint_spacetime = _build_subfleet_spacetime_headways(
                                            list(joint_bus_ids),
                                            bus_distances,
                                            collector,
                                            float(sim_time),
                                            fallback_speed=float(args.max_speed),
                                        )
                                        joint_snapshot = HierSnapshot(
                                            t_now=float(sim_time),
                                            intersection_id="FLEET_JOINT_SIGNAL",
                                            vehicles=joint_vehicles,
                                            signal=joint_signal,
                                            config=joint_signal_config,
                                            global_spacetime_gaps=joint_spacetime if joint_spacetime else None,
                                        )
                                        joint_plan = joint_signal_controller.step_joint(
                                            joint_snapshot, prev_plan=joint_signal_prev_plan
                                        )
                                        joint_signal_prev_plan = joint_plan

                                        by_tl_choice: Dict[str, Dict[str, object]] = {}
                                        if isinstance(getattr(joint_plan, "debug", None), dict):
                                            raw = joint_plan.debug.get("per_vehicle_signal")  # type: ignore[union-attr]
                                            if isinstance(raw, dict):
                                                for bus_key, sig in raw.items():
                                                    if not isinstance(sig, dict):
                                                        continue
                                                    meta = joint_meta_by_bus.get(str(bus_key))
                                                    if not isinstance(meta, dict):
                                                        continue
                                                    action = str(sig.get("action", "KEEP"))
                                                    try:
                                                        delta = float(sig.get("delta_t", 0.0) or 0.0)
                                                    except Exception:
                                                        delta = 0.0
                                                    if action not in ("GREEN_EXTEND", "GREEN_CALLBACK") or delta <= 0.0:
                                                        continue
                                                    h_err = float(meta.get("headway_error", 0.0) or 0.0)
                                                    # Only prioritize buses that are behind schedule (positive headway error).
                                                    if h_err <= 0.0:
                                                        continue
                                                    tl_id = str(meta.get("tl_id", "") or "")
                                                    if not tl_id:
                                                        continue
                                                    tl_dist = float(meta.get("tl_dist", 1e9) or 1e9)
                                                    score = (float(h_err), -float(tl_dist), -float(delta))
                                                    prev = by_tl_choice.get(tl_id)
                                                    prev_score = prev.get("score") if isinstance(prev, dict) else None
                                                    if prev_score is None or tuple(score) > tuple(prev_score):
                                                        by_tl_choice[tl_id] = {
                                                            "score": tuple(score),
                                                            "bus_id": str(bus_key),
                                                            "action": str(action),
                                                            "delta_t": float(delta),
                                                        }

                                        new_joint_cache: Dict[str, Dict[str, object]] = {}
                                        for tl_id, picked in by_tl_choice.items():
                                            bus_key = str(picked.get("bus_id"))
                                            new_joint_cache[bus_key] = {
                                                "action": str(picked.get("action")),
                                                "delta_t": float(picked.get("delta_t", 0.0) or 0.0),
                                                "source": "joint_l2",
                                                "tl_id": str(tl_id),
                                            }
                                        joint_signal_cache_by_bus = new_joint_cache
                                    except Exception as e_joint:
                                        record_quality(
                                            "joint_signal_failed",
                                            message=f"FLEET_JOINT_SIGNAL failed: {e_joint}",
                                            data={"bus_ids": ordered_buses},
                                            severity="warn",
                                        )
                                        joint_plan = None
                except Exception as e:
                    record_quality(
                        "hier_controller_failed",
                        message=f"FLEET ({control_mode}): hierarchical controller failed: {e}",
                        data={"bus_ids": ordered_buses, "control_mode": control_mode},
                        severity="warn",
                    )
                    plan = None

                if plan is not None:
                    fleet_plan_key = "FLEET"
                    fleet_plan_intersection = str(getattr(plan, "intersection_id", "FLEET") or "FLEET")
                    hier_signal_plan_by_tl[str(fleet_plan_key)] = {
                        "action": str(plan.signal_action.action),
                        "delta_t": float(plan.signal_action.delta_t),
                        "cost": float(plan.signal_action.cost),
                        "infeasible_flag": bool(plan.infeasible_flag),
                        "predicted_headways": list(plan.predicted_headways),
                        "objective_breakdown": dict(plan.objective_breakdown),
                        "debug": plan.debug,
                        "signal_model": {
                            "cycle": float(global_signal.cycle),
                            "green_start_abs": float(global_signal.green_start_abs),
                            "green_end_abs": float(global_signal.green_end_abs),
                            "phase_note": getattr(global_signal, "phase_note", None),
                        },
                    }

                    if control_mode == "global_joint" and joint_plan is not None:
                        hier_signal_plan_by_tl["FLEET_JOINT_SIGNAL"] = {
                            "action": str(joint_plan.signal_action.action),
                            "delta_t": float(joint_plan.signal_action.delta_t),
                            "cost": float(joint_plan.signal_action.cost),
                            "infeasible_flag": bool(joint_plan.infeasible_flag),
                            "predicted_headways": list(joint_plan.predicted_headways),
                            "objective_breakdown": dict(joint_plan.objective_breakdown),
                            "debug": joint_plan.debug,
                            "signal_model": {
                                "mode": "joint_signal",
                                "cached_bus_actions": len(joint_signal_cache_by_bus),
                                "joint_signal_interval": float(args.joint_signal_interval),
                            },
                        }
                    if control_mode == "global_doc" and doc_joint_plan is not None:
                        doc_debug = dict(getattr(doc_joint_plan, "debug", None) or {})
                        doc_global_debug = {}
                        raw_doc_global = doc_debug.get("doc_global_signal")
                        if isinstance(raw_doc_global, dict):
                            doc_global_debug = dict(raw_doc_global)
                        tls_vector = {}
                        raw_tls_vector = doc_global_debug.get("tls_vector")
                        if isinstance(raw_tls_vector, dict):
                            tls_vector = dict(raw_tls_vector)
                        report_action = str(doc_joint_plan.signal_action.action)
                        report_delta = float(doc_joint_plan.signal_action.delta_t)
                        if str(doc_global_debug.get("mode", "")) == "per_tls_vector" and len(tls_vector) > 1:
                            report_action = "VECTOR"
                            report_delta = 0.0
                        hier_signal_plan_by_tl["FLEET_DOC_JOINT"] = {
                            "action": str(report_action),
                            "delta_t": float(report_delta),
                            "cost": float(doc_joint_plan.signal_action.cost),
                            "infeasible_flag": bool(doc_joint_plan.infeasible_flag),
                            "predicted_headways": list(doc_joint_plan.predicted_headways),
                            "objective_breakdown": dict(doc_joint_plan.objective_breakdown),
                            "debug": doc_joint_plan.debug,
                            "signal_model": {
                                "mode": str(doc_global_debug.get("mode", "doc_global_signal")),
                                "event_count": int(len(disturbance_events)),
                                "cached_bus_actions": int(len(doc_joint_cache_by_bus)),
                                "tls_count": int(len(tls_vector)),
                            },
                        }

                    for vp in plan.per_vehicle:
                        hier_per_bus_plan[str(vp.veh_id)] = {
                            "target_toa": float(vp.target_toa),
                            "target_speed": float(vp.target_speed),
                            "target_accel": float(vp.target_accel),
                            "extra_dwell_cmd": float(vp.extra_dwell_cmd),
                            "exec_speed_cmd": float(vp.exec_speed_cmd),
                            "exec_mode": str(vp.exec_mode),
                            "intersection_id": str(fleet_plan_intersection),
                            "toa_in_green_adjusted": None,
                            "solver_diag": plan.debug,
                        }
                        hier_extra_dwell_by_bus[str(vp.veh_id)] = float(vp.extra_dwell_cmd)
                        hier_exec_mode_stats[str(vp.exec_mode)] += 1
                        if control_mode == "global_joint":
                            sig = joint_signal_cache_by_bus.get(str(vp.veh_id), {})
                            action_joint = str(sig.get("action", "KEEP"))
                            try:
                                delta_joint = float(sig.get("delta_t", 0.0) or 0.0)
                            except Exception:
                                delta_joint = 0.0
                            if action_joint not in ("GREEN_EXTEND", "GREEN_CALLBACK") or float(delta_joint) <= 0.0:
                                action_joint = "KEEP"
                                delta_joint = 0.0
                            recommendations[str(vp.veh_id)] = (
                                float(vp.exec_speed_cmd),
                                str(action_joint),
                                float(delta_joint),
                            )
                            if action_joint != "KEEP":
                                hier_per_bus_plan[str(vp.veh_id)]["signal_request"] = {
                                    "action": str(action_joint),
                                    "delta_t": float(delta_joint),
                                    "source": "joint_l2",
                                }
                        elif control_mode == "global_doc":
                            sig = doc_joint_cache_by_bus.get(str(vp.veh_id), {})
                            action_doc = str(sig.get("action", "KEEP"))
                            try:
                                delta_doc = float(sig.get("delta_t", 0.0) or 0.0)
                            except Exception:
                                delta_doc = 0.0
                            if action_doc not in ("GREEN_EXTEND", "GREEN_CALLBACK") or float(delta_doc) <= 0.0:
                                action_doc = "KEEP"
                                delta_doc = 0.0
                            recommendations[str(vp.veh_id)] = (
                                float(vp.exec_speed_cmd),
                                str(action_doc),
                                float(delta_doc),
                            )
                            if action_doc != "KEEP":
                                hier_per_bus_plan[str(vp.veh_id)]["signal_request"] = {
                                    "action": str(action_doc),
                                    "delta_t": float(delta_doc),
                                    "source": "doc_global_l2",
                                }
                        else:
                            recommendations[str(vp.veh_id)] = (float(vp.exec_speed_cmd), "KEEP", 0.0)

                    # Global-mode enhancement: request per-intersection phase micro-adjustment (EXTEND/CALLBACK)
                    # to help "late" buses (headway too large) avoid red stops and recover headway.
                    if tl_control_enabled and control_mode == "global":
                        l2_signal_requests: Dict[str, Dict[str, object]] = {}
                        try:
                            if isinstance(getattr(plan, "debug", None), dict):
                                raw = plan.debug.get("per_vehicle_signal_request")  # type: ignore[union-attr]
                                if isinstance(raw, dict):
                                    # {bus_id: {tl_id, action, delta_t, ...}}
                                    l2_signal_requests = {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
                        except Exception:
                            l2_signal_requests = {}

                        buses_by_tl_global: Dict[str, List[Tuple[str, int, float]]] = defaultdict(list)
                        for bus_id in ordered_buses:
                            tls_meta = next_tls_for_bus.get(bus_id)
                            if not tls_meta:
                                continue
                            tl_id, tl_index, tl_dist = tls_meta
                            if float(tl_dist) > float(effective_tl_control_distance):
                                continue
                            # Planned bus-stop dwell has priority; avoid requesting TSP while the bus is in service.
                            if bus_id in stop_wait_until:
                                continue
                            buses_by_tl_global[str(tl_id)].append((str(bus_id), int(tl_index), float(tl_dist)))

                        for tl_id, items in buses_by_tl_global.items():
                            if str(tl_id) in NON_CONTROLLABLE_TLS:
                                continue
                            if not items:
                                continue
                            idx_set = {int(x[1]) for x in items}
                            if len(idx_set) != 1:
                                record_quality(
                                    "global_tl_index_inconsistent",
                                    message=f"TLS {tl_id}: multiple tl_index observed in global mode: {sorted(idx_set)}; skip TL micro-adjust",
                                    data={"tl_id": tl_id, "bus_ids": [x[0] for x in items], "tl_indices": sorted(idx_set)},
                                    severity="warn",
                                )
                                continue
                            tl_index = int(next(iter(idx_set)))

                            scored: List[Tuple[float, float, float, float, str]] = []
                            for b, _idx, dist in items:
                                h_val = global_headways_map_true.get(str(b))
                                err = float(h_val) - float(args.expected_headway) if h_val is not None else 0.0
                                # Prefer buses that have an explicit L2 request first (green-window infeasible by speed),
                                # then the most behind bus, tie-break by closer distance.
                                req = l2_signal_requests.get(str(b), {})
                                has_req = bool(
                                    isinstance(req, dict)
                                    and str(req.get("tl_id", "")) == str(tl_id)
                                    and str(req.get("action", "")) in ("GREEN_EXTEND", "GREEN_CALLBACK")
                                    and float(req.get("delta_t", 0.0) or 0.0) > 0.0
                                )
                                req_score = 0.0
                                try:
                                    req_score = float(req.get("priority_score", 0.0) or 0.0) if has_req else 0.0
                                except Exception:
                                    req_score = 0.0
                                scored.append((1.0 if has_req else 0.0, float(req_score), float(err), float(dist), str(b)))
                            scored.sort(key=lambda x: (-float(x[0]), -float(x[1]), -float(x[2]), float(x[3])))

                            chosen = None
                            chosen_diag: Optional[Dict[str, object]] = None
                            for has_req, req_score, err, dist, b in scored:
                                # Use L2-computed request when available (green-window constraints).
                                req = l2_signal_requests.get(str(b), {})
                                if (
                                    float(has_req) > 0.0
                                    and isinstance(req, dict)
                                    and str(req.get("tl_id", "")) == str(tl_id)
                                ):
                                    action = str(req.get("action", "KEEP"))
                                    dt = float(req.get("delta_t", 0.0) or 0.0)
                                    if str(action) in ("GREEN_EXTEND", "GREEN_CALLBACK") and float(dt) > 0.0:
                                        chosen = (str(b), str(action), float(dt), float(err), float(dist))
                                        chosen_diag = {"source": "l2", "request": dict(req)}
                                        break

                                # Fallback: reactive request based on ETA and current TLS schedule.
                                rec_speed = float(recommendations.get(str(b), (args.max_speed, "KEEP", 0.0))[0])
                                action, dt, diag = _decide_tls_micro_adjust_for_bus(
                                    bus_id=str(b),
                                    tl_id=str(tl_id),
                                    tl_index=int(tl_index),
                                    tl_dist=float(dist),
                                    t_now=float(sim_time),
                                    rec_speed=float(rec_speed),
                                    headway_error=float(err),
                                    delta_t_max_s=float(delta_t_max),
                                )
                                if str(action) in ("GREEN_EXTEND", "GREEN_CALLBACK") and float(dt) > 0.0:
                                    chosen = (str(b), str(action), float(dt), float(err), float(dist))
                                    chosen_diag = {"source": "fallback", **dict(diag)}
                                    break

                            if chosen is None:
                                continue

                            chosen_bus, tl_action, tl_delta, h_err, tl_dist = chosen
                            # Attach request to the chosen bus only; TL executor will apply one action per TLS.
                            cur_speed = float(recommendations.get(chosen_bus, (args.max_speed, "KEEP", 0.0))[0])
                            recommendations[chosen_bus] = (float(cur_speed), str(tl_action), float(tl_delta))

                            if chosen_bus in hier_per_bus_plan and isinstance(hier_per_bus_plan.get(chosen_bus), dict):
                                hier_per_bus_plan[chosen_bus]["signal_request"] = {
                                    "tl_id": str(tl_id),
                                    "action": str(tl_action),
                                    "delta_t": float(tl_delta),
                                    "headway_error": float(h_err),
                                    "tl_dist": float(tl_dist),
                                    "diag": chosen_diag,
                                }

                            # For observability in algo_io dump.
                            hier_signal_plan_by_tl[str(tl_id)] = {
                                "action": str(tl_action),
                                "delta_t": float(tl_delta),
                                "cost": float(abs(float(tl_delta))),
                                "infeasible_flag": False,
                                "predicted_headways": list(plan.predicted_headways),
                                "objective_breakdown": dict(plan.objective_breakdown),
                                "debug": {
                                    "chosen_bus": str(chosen_bus),
                                    "headway_error": float(h_err),
                                    "tl_dist": float(tl_dist),
                                    "request_diag": chosen_diag,
                                },
                                "signal_model": {"mode": "global_tls_micro"},
                            }

            else:
                raise RuntimeError(f"Unsupported control_mode: {control_mode!r}")

            # Ensure every bus has a recommendation (fallback: keep speed within limit)
            for bus_id in ordered_buses:
                if bus_id in recommendations:
                    continue
                idx = ordered_buses.index(bus_id)
                cur_v = float(speed_list[idx]) if idx < len(speed_list) else float(args.min_speed)
                recommendations[bus_id] = (
                    float(max(float(args.min_speed), min(float(args.max_speed), cur_v))),
                    "KEEP",
                    0.0,
                )

            # Validate IO shape (algorithm expects len(road) == len(tls) + 1)
            for bus_id, road_info, tl_info in zip(ordered_buses, road_info_list, tl_info_list):
                meta = extractor.get_last_bus_meta(bus_id) if hasattr(extractor, "get_last_bus_meta") else None
                if meta is None:
                    record_quality(
                        "extractor_meta_missing",
                        message=f"{bus_id}: extractor meta missing",
                        data={"bus_id": bus_id},
                        severity="warn",
                    )
                else:
                    if str(meta.get("remaining_distance_source", "")) != "drivingDistance":
                        record_quality(
                            "remaining_distance_fallback",
                            message=f"{bus_id}: remaining distance uses fallback: {meta.get('remaining_distance_source')}",
                            data={"bus_id": bus_id, "meta": meta},
                            severity="warn",
                        )
                    if int(meta.get("tls_default_count", 0)) > 0:
                        record_quality(
                            "tls_default_used",
                            message=f"{bus_id}: tls default used count={meta.get('tls_default_count')}",
                            data={"bus_id": bus_id, "meta": meta},
                            severity="warn",
                        )
                    for tls_meta in meta.get("tls_meta", []) if isinstance(meta.get("tls_meta"), list) else []:
                        if not isinstance(tls_meta, dict):
                            continue
                        if tls_meta.get("green_segments") is not None and int(tls_meta.get("green_segments", 0)) > 1:
                            record_quality(
                                "tls_non_contiguous_green",
                                message=f"{bus_id}: TLS {tls_meta.get('tl_id')} has non-contiguous green segments={tls_meta.get('green_segments')}",
                                data={"bus_id": bus_id, "tls_meta": tls_meta},
                                severity="warn",
                            )
                        if tls_meta.get("has_green") is False:
                            record_quality(
                                "tls_no_green_for_connection",
                                message=f"{bus_id}: TLS {tls_meta.get('tl_id')} has no green for this connection",
                                data={"bus_id": bus_id, "tls_meta": tls_meta},
                                severity="warn",
                            )

                if len(road_info) != len(tl_info) + 1:
                    record_quality(
                        "algo_input_shape_mismatch",
                        message=f"{bus_id}: len(road)={len(road_info)} len(tls)={len(tl_info)}",
                        data={"bus_id": bus_id, "road_info": road_info, "tl_info": tl_info},
                        severity="error",
                    )

                for seg_idx, seg in enumerate(road_info):
                    if not (isinstance(seg, (list, tuple)) and len(seg) == 2):
                        record_quality(
                            "road_segment_invalid",
                            message=f"{bus_id}: road segment format invalid @idx={seg_idx}",
                            data={"bus_id": bus_id, "segment": seg},
                            severity="error",
                        )
                        continue
                    seg_len, seg_stop = seg
                    if not is_finite_number(seg_len) or float(seg_len) < 0:
                        record_quality(
                            "road_length_invalid",
                            message=f"{bus_id}: segment_length invalid @idx={seg_idx}: {seg_len}",
                            data={"bus_id": bus_id, "segment": seg},
                            severity="error",
                        )
                    if not is_finite_number(seg_stop) or float(seg_stop) < 0:
                        record_quality(
                            "stop_time_invalid",
                            message=f"{bus_id}: stop_time invalid @idx={seg_idx}: {seg_stop}",
                            data={"bus_id": bus_id, "segment": seg},
                            severity="error",
                        )

                for tl_idx, tl in enumerate(tl_info):
                    if not (isinstance(tl, (list, tuple)) and len(tl) in (3, 4)):
                        record_quality(
                            "tls_state_invalid",
                            message=f"{bus_id}: tls state format invalid @idx={tl_idx}, got len={len(tl)} expected 3 or 4",
                            data={"bus_id": bus_id, "tls_state": tl},
                            severity="error",
                        )
                        continue
                    if len(tl) == 4:
                        cycle_s, green_ratio, phase_s, _conf = tl
                    else:
                        cycle_s, green_ratio, phase_s = tl
                    if not is_finite_number(cycle_s) or float(cycle_s) <= 0:
                        record_quality(
                            "tls_cycle_invalid",
                            message=f"{bus_id}: cycle_s invalid @idx={tl_idx}: {cycle_s}",
                            data={"bus_id": bus_id, "tls_state": tl},
                            severity="error",
                        )
                        continue
                    if not is_finite_number(green_ratio) or not (0.0 <= float(green_ratio) <= 1.0):
                        record_quality(
                            "tls_green_ratio_invalid",
                            message=f"{bus_id}: green_ratio invalid @idx={tl_idx}: {green_ratio}",
                            data={"bus_id": bus_id, "tls_state": tl},
                            severity="error",
                        )
                    if not is_finite_number(phase_s) or not (0.0 <= float(phase_s) <= float(cycle_s) + 1e-6):
                        record_quality(
                            "tls_phase_invalid",
                            message=f"{bus_id}: phase_s invalid @idx={tl_idx}: {phase_s} (cycle={cycle_s})",
                            data={"bus_id": bus_id, "tls_state": tl},
                            severity="error",
                        )

            # Validate recommendations
            valid_actions = {"KEEP", "GREEN_EXTEND", "GREEN_CALLBACK"}
            for bus_id in ordered_buses:
                rec = recommendations.get(bus_id)
                if rec is None or not isinstance(rec, (list, tuple)) or len(rec) != 3:
                    record_quality(
                        "recommendation_missing",
                        message=f"{bus_id}: recommendation missing/invalid: {rec}",
                        data={"bus_id": bus_id, "recommendation": rec},
                        severity="error",
                    )
                    continue
                rec_speed, tl_action, tl_delta = rec
                if not is_finite_number(rec_speed):
                    record_quality(
                        "recommended_speed_nonfinite",
                        message=f"{bus_id}: recommended speed non-finite: {rec_speed}",
                        data={"bus_id": bus_id, "recommendation": rec},
                        severity="error",
                    )
                else:
                    if float(rec_speed) < -1e-6 or float(rec_speed) > float(args.max_speed) + 1e-6:
                        record_quality(
                            "recommended_speed_out_of_range",
                            message=f"{bus_id}: recommended speed {rec_speed} out of [0.0,{args.max_speed}]",
                            data={"bus_id": bus_id, "recommendation": rec},
                            severity="error",
                        )
                if str(tl_action) not in valid_actions:
                    record_quality(
                        "tl_action_invalid",
                        message=f"{bus_id}: tl_action invalid: {tl_action}",
                        data={"bus_id": bus_id, "recommendation": rec},
                        severity="error",
                    )
                if not isinstance(tl_delta, (int, float)) or float(tl_delta) < 0:
                    record_quality(
                        "tl_delta_invalid",
                        message=f"{bus_id}: delta_t invalid: {tl_delta}",
                        data={"bus_id": bus_id, "recommendation": rec},
                        severity="error",
                    )
                elif float(tl_delta) > float(delta_t_max) + 1e-6:
                    record_quality(
                        "tl_delta_exceeds_max",
                        message=f"{bus_id}: delta_t {tl_delta} > delta_t_max {delta_t_max}",
                        data={"bus_id": bus_id, "recommendation": rec},
                        severity="warn",
                    )

            # Snapshot for algo-io dump (x/y only when needed).
            need_geom_fields = bool(args.dump_algoio) and sim_time >= dump_next_time
            if float(args.debug_every) > 0 and sim_time >= debug_next_time:
                need_geom_fields = True
            snapshot_buses: Dict[str, Dict[str, object]] = {}
            for i, bus_id in enumerate(ordered_buses):
                dist_driven = None
                if bus_id in active_ids:
                    try:
                        dist_driven = float(traci.vehicle.getDistance(bus_id))
                    except traci.exceptions.TraCIException:
                        dist_driven = None

                b: Dict[str, object] = {
                    "next_tls": next_tls_for_bus.get(bus_id),
                    "extractor_meta": extractor.get_last_bus_meta(bus_id) if hasattr(extractor, "get_last_bus_meta") else None,
                    "road_info": road_info_list[i] if i < len(road_info_list) else None,
                    "tl_info": tl_info_list[i] if i < len(tl_info_list) else None,
                    "current_speed": speed_list[i] if i < len(speed_list) else None,
                    "dist_driven": dist_driven,
                    "loop_count": int(collector.get_bus_loop_count(bus_id)),
                    "recommendation": recommendations.get(bus_id),
                    "hier_plan": hier_per_bus_plan.get(bus_id),
                }
                if bus_id in active_ids:
                    # Use already-sampled speed from extractor input (avoid extra TraCI call).
                    b["vehicle_speed"] = float(speed_list[i]) if i < len(speed_list) else None
                    if need_geom_fields:
                        try:
                            b["vehicle_max_speed_before"] = float(traci.vehicle.getMaxSpeed(bus_id))
                        except traci.exceptions.TraCIException:
                            b["vehicle_max_speed_before"] = None
                        try:
                            b["edge_id"] = str(traci.vehicle.getRoadID(bus_id))
                        except traci.exceptions.TraCIException:
                            b["edge_id"] = None
                        try:
                            b["lane_id"] = str(traci.vehicle.getLaneID(bus_id))
                        except traci.exceptions.TraCIException:
                            b["lane_id"] = None
                        try:
                            b["lane_pos"] = float(traci.vehicle.getLanePosition(bus_id))
                        except traci.exceptions.TraCIException:
                            b["lane_pos"] = None
                        try:
                            x, y = traci.vehicle.getPosition(bus_id)
                            b["x"] = float(x)
                            b["y"] = float(y)
                        except traci.exceptions.TraCIException:
                            b["x"] = None
                            b["y"] = None
                        try:
                            b["route_index"] = int(traci.vehicle.getRouteIndex(bus_id))
                        except traci.exceptions.TraCIException:
                            b["route_index"] = None
                    else:
                        b["vehicle_max_speed_before"] = None
                        b["edge_id"] = None
                        b["lane_id"] = None
                        b["lane_pos"] = None
                        b["x"] = None
                        b["y"] = None
                        b["route_index"] = None
                else:
                    b["vehicle_speed"] = None
                    b["vehicle_max_speed_before"] = None
                    b["edge_id"] = None
                    b["lane_id"] = None
                    b["lane_pos"] = None
                    b["x"] = None
                    b["y"] = None
                    b["route_index"] = None

                snapshot_buses[str(bus_id)] = b

            snapshot: Dict[str, object] = {
                "time": sim_time,
                "algo": "hierarchical",
                "ordered_buses_tail_to_head": ordered_buses,
                "route_length": float(route_length),
                # For debugging: expose both the true and projected headway maps.
                "spacetime_headways_true": dict(global_headways_map_true) if global_headways_map_true else None,
                "spacetime_headways_projected": dict(global_headways_map_ctrl) if global_headways_map_ctrl else None,
                # Backward-compatible alias: treat global_spacetime_gaps as the true spacetime headways.
                "global_spacetime_gaps": dict(global_headways_map_true) if global_headways_map_true else None,
                "hier_signal_plan_by_tl": hier_signal_plan_by_tl,
                "buses": snapshot_buses,
                "tl_pass_events": tl_pass_events,
            }

            # Apply traffic light control (one TLS => one action per tick)
            tl_actions: List[Dict[str, object]] = []
            if tl_control_enabled:
                # hierarchical: recommendations carry (speed, action, delta_t)
                tl_candidates: Dict[str, Tuple[float, str, float, str, int]] = {}
                for bus_id in ordered_buses:
                    tls_meta = next_tls_for_bus.get(bus_id)
                    if not tls_meta:
                        continue
                    tl_id, tl_index, tl_dist = tls_meta
                    if float(tl_dist) > float(effective_tl_control_distance):
                        continue
                    _rec_speed, tl_action, tl_delta = recommendations.get(bus_id, (args.max_speed, "KEEP", 0.0))
                    if float(tl_delta or 0.0) <= 0.0:
                        continue
                    if str(tl_action) not in ("GREEN_EXTEND", "GREEN_CALLBACK"):
                        continue
                    if (tl_id not in tl_candidates) or (float(tl_dist) < tl_candidates[tl_id][0]):
                        tl_candidates[tl_id] = (float(tl_dist), str(tl_action), float(tl_delta), str(bus_id), int(tl_index))

                for tl_id, (_dist, tl_action, tl_delta, chosen_bus_id, tl_index) in tl_candidates.items():
                    if str(tl_id) in NON_CONTROLLABLE_TLS:
                        continue
                    last_t = tl_last_control_time.get(tl_id, -1e9)
                    if sim_time - float(last_t) < float(effective_tl_control_min_interval):
                        continue

                    # Applicability check: apply extend/callback to the *current* phase only when the connection matches.
                    try:
                        state = traci.trafficlight.getRedYellowGreenState(tl_id)
                        conn_state = state[tl_index] if 0 <= int(tl_index) < len(state) else ""
                        is_green_now = conn_state in ("g", "G")
                    except traci.exceptions.TraCIException:
                        record_quality(
                            "tl_state_unavailable",
                            message=f"TLS {tl_id}: getRedYellowGreenState failed",
                            data={"tl_id": tl_id, "bus_id": chosen_bus_id},
                            severity="warn",
                        )
                        continue

                    try:
                        remaining = float(traci.trafficlight.getNextSwitch(tl_id)) - sim_time
                        remaining = max(0.0, remaining)
                    except traci.exceptions.TraCIException:
                        record_quality(
                            "tl_next_switch_unavailable",
                            message=f"TLS {tl_id}: getNextSwitch failed",
                            data={"tl_id": tl_id, "action": tl_action, "delta_t": tl_delta},
                            severity="warn",
                        )
                        continue

                    # Reset accumulated adjustment if phase has changed since last check
                    try:
                        current_phase_idx = traci.trafficlight.getPhase(tl_id)
                        prev_phase_idx = tl_control_phase_index.get(tl_id, -1)
                        if current_phase_idx != prev_phase_idx:
                            tl_accumulated_adjust[tl_id] = 0.0
                            tl_control_phase_index[tl_id] = int(current_phase_idx)
                    except Exception:
                        pass

                    apply_ok = True
                    if tl_action == "GREEN_EXTEND":
                        apply_ok = bool(is_green_now)
                        raw_adjust = float(tl_delta)
                    else:  # GREEN_CALLBACK
                        apply_ok = not bool(is_green_now)
                        raw_adjust = -float(tl_delta)

                    if not apply_ok:
                        continue

                    current_accum = tl_accumulated_adjust[tl_id]
                    limit = float(delta_t_max)
                    candidate_total = current_accum + raw_adjust
                    clamped_total = max(-limit, min(limit, candidate_total))
                    actual_adjust = clamped_total - current_accum

                    if abs(actual_adjust) < 0.1:
                        continue

                    new_duration = max(0.1, remaining + actual_adjust)
                    tl_accumulated_adjust[tl_id] += actual_adjust

                    new_duration = float(max(0.1, min(new_duration, 120.0)))
                    try:
                        traci.trafficlight.setPhaseDuration(tl_id, new_duration)
                        new_remaining = None
                        try:
                            new_remaining = float(traci.trafficlight.getNextSwitch(tl_id)) - sim_time
                        except traci.exceptions.TraCIException:
                            new_remaining = None
                        tl_actions.append(
                            {
                                "time": float(sim_time),
                                "tl_id": str(tl_id),
                                "bus_id": str(chosen_bus_id),
                                "bus_dist": float(_dist),
                                "action": str(tl_action),
                                "delta_t": float(tl_delta),
                                "conn_state": str(conn_state),
                                "remaining_before": float(remaining),
                                "new_duration": float(new_duration),
                                "remaining_after": float(new_remaining) if new_remaining is not None else None,
                            }
                        )
                        tl_last_control_time[tl_id] = sim_time
                        tl_control_stats[str(tl_action)] += 1
                    except traci.exceptions.TraCIException:
                        record_quality(
                            "tl_phase_duration_set_failed",
                            message=f"TLS {tl_id}: setPhaseDuration failed",
                            data={"tl_id": tl_id, "new_duration": new_duration, "action": tl_action, "delta_t": tl_delta},
                            severity="warn",
                        )
                        continue

            for bus_id in ordered_buses:
                # Bus stop dwell has priority over algorithm speed guidance
                wait_until = stop_wait_until.get(bus_id)
                if wait_until is not None:
                    # In global predictive-dwell mode, dwell time is computed once before entering the stop
                    # and must not be updated incrementally while dwelling.
                    if not predictive_stop_dwell_enabled:
                        # Allow extending dwell while the bus is already in stop control (legacy behavior).
                        extra = float(hier_extra_dwell_by_bus.get(bus_id, 0.0))
                        if extra > 0.0:
                            stop_wait_until[bus_id] = max(float(stop_wait_until[bus_id]), float(sim_time) + float(extra))
                            wait_until = stop_wait_until.get(bus_id)

                    # record dwell in snapshot
                    try:
                        bus_snap = snapshot.get("buses", {}).get(bus_id)  # type: ignore[assignment]
                        if isinstance(bus_snap, dict):
                            bus_snap["dwell_active"] = True
                            bus_snap["dwell_until"] = float(wait_until)
                            bus_snap["dwell_elapsed"] = float(sim_time) - float(stop_wait_started_at.get(bus_id, sim_time))
                    except Exception:
                        pass
                    if sim_time < wait_until:
                        try:
                            traci.vehicle.setSpeed(bus_id, 0.0)
                        except traci.exceptions.TraCIException:
                            pass
                        # still record current max speed for diagnostics
                        try:
                            applied = float(traci.vehicle.getMaxSpeed(bus_id))
                            bus_snap = snapshot.get("buses", {}).get(bus_id)  # type: ignore[assignment]
                            if isinstance(bus_snap, dict):
                                bus_snap["applied_max_speed"] = applied
                                bus_snap["set_max_speed_attempted"] = False
                        except Exception:
                            pass
                        continue
                    # finished dwell
                    try:
                        traci.vehicle.setSpeed(bus_id, -1)
                    except traci.exceptions.TraCIException:
                        pass
                    stop_wait_until.pop(bus_id, None)
                    stop_waiting_at.pop(bus_id, None)
                    stop_wait_started_at.pop(bus_id, None)

                rec_speed, _tl_strategy, _tl_adjust = recommendations.get(
                    bus_id, (args.max_speed, "KEEP", 0.0)
                )
                try:
                    rec_speed_cmd = float(rec_speed)
                except Exception:
                    rec_speed_cmd = float(args.max_speed)
                if not math.isfinite(rec_speed_cmd):
                    rec_speed_cmd = float(args.max_speed)
                rec_speed_cmd = max(0.0, min(float(args.max_speed), float(rec_speed_cmd)))

                # --- Added for visualization ---
                try:
                    current_lane = traci.vehicle.getLaneID(bus_id)
                    road_limit = traci.lane.getMaxSpeed(current_lane)
                except traci.exceptions.TraCIException:
                    road_limit = -1.0

                tls_info = last_tls_seen.get(bus_id)
                dist_tls = tls_info[1] if tls_info else -1.0
                state_tls = tls_info[2] if tls_info else "unknown"

                collector.record_control_decision(
                    bus_id=bus_id,
                    time=sim_time,
                    cmd_speed=float(rec_speed),
                    dist_to_tls=dist_tls,
                    tls_state=state_tls,
                    road_speed_limit=road_limit
                )
                # -------------------------------

                try:
                    if not args.no_guide:
                        traci_speed_floor = 0.1
                        lane_cap = float(road_limit) if isinstance(road_limit, (int, float)) and float(road_limit) > 0.0 else float(args.max_speed)
                        max_speed_cmd = min(float(args.max_speed), float(lane_cap))
                        max_speed_cmd = max(float(traci_speed_floor), float(max_speed_cmd))

                        if float(rec_speed_cmd) <= 1e-3:
                            traci.vehicle.setSpeed(bus_id, 0.0)
                            algo_stop_override_buses.add(str(bus_id))
                            traci.vehicle.setMaxSpeed(bus_id, float(traci_speed_floor))
                        else:
                            if str(bus_id) in algo_stop_override_buses:
                                try:
                                    traci.vehicle.setSpeed(bus_id, -1)
                                except traci.exceptions.TraCIException:
                                    pass
                                algo_stop_override_buses.discard(str(bus_id))
                            traci.vehicle.setMaxSpeed(
                                bus_id,
                                float(min(float(max_speed_cmd), max(float(traci_speed_floor), float(rec_speed_cmd)))),
                            )
                        # record applied max speed for visualization
                        try:
                            applied = float(traci.vehicle.getMaxSpeed(bus_id))
                        except traci.exceptions.TraCIException:
                            applied = None  # type: ignore[assignment]
                        try:
                            bus_snap = snapshot.get("buses", {}).get(bus_id)  # type: ignore[assignment]
                            if isinstance(bus_snap, dict):
                                bus_snap["applied_max_speed"] = float(applied) if applied is not None else None
                                bus_snap["set_max_speed_attempted"] = True
                        except Exception:
                            pass
                    else:
                        # Baseline mode: record effectively applied speed (likely infinite or road limit)
                        if args.baseline_speed is not None:
                            try:
                                tgt_v = float(args.baseline_speed)
                                traci.vehicle.setSpeed(bus_id, tgt_v)
                                traci.vehicle.setMaxSpeed(bus_id, tgt_v)
                            except traci.exceptions.TraCIException:
                                pass

                        try:
                            bus_snap = snapshot.get("buses", {}).get(bus_id)
                            if isinstance(bus_snap, dict):
                                bus_snap["applied_max_speed"] = float(traci.vehicle.getMaxSpeed(bus_id))
                                bus_snap["set_max_speed_attempted"] = False
                        except Exception:
                            pass
                    # quick sanity check (sampled)
                    if sim_time % 1.0 < float(args.step_length) + 1e-9:
                        try:
                            applied = float(traci.vehicle.getMaxSpeed(bus_id))
                            if abs(applied - float(rec_speed_cmd)) > 0.6 and float(rec_speed_cmd) > 1e-3:
                                record_quality(
                                    "bus_max_speed_not_applied",
                                    message=f"{bus_id}: setMaxSpeed={rec_speed_cmd:.2f} but getMaxSpeed={applied:.2f}",
                                    data={"bus_id": bus_id, "rec_speed": rec_speed_cmd, "applied": applied},
                                    severity="warn",
                                )
                        except traci.exceptions.TraCIException:
                            pass
                except traci.exceptions.TraCIException:
                    record_quality(
                        "bus_set_max_speed_failed",
                        message=f"{bus_id}: setMaxSpeed failed",
                        data={"bus_id": bus_id, "rec_speed": rec_speed_cmd},
                        severity="error",
                    )
                    continue

            snapshot["tl_actions"] = tl_actions
            snapshot["quality_counts"] = dict(quality_counts)
            last_algo_snapshot = snapshot

            if sim_time >= debug_next_time:
                debug_next_time = sim_time + float(args.debug_every)
                print("[run_algorithm_test][DEBUG] algo snapshot:", last_algo_snapshot)

            if bool(args.dump_algoio) and sim_time >= dump_next_time:
                dump_next_time = sim_time + float(args.dump_every)
                try:
                    with open(algo_io_dump_path, "a", encoding="utf-8") as f:
                        import json

                        f.write(json.dumps(last_algo_snapshot, ensure_ascii=False) + "\n")
                except Exception:
                    pass

        collector.simulation_end_time = float(traci.simulation.getTime())

    except KeyboardInterrupt:
        print("[run_algorithm_test] Interrupted by user.")
    except Exception as e:
        # SUMO may abort on invalid route updates / configuration errors, which closes the TraCI connection.
        # Provide quick pointers to SUMO logs to diagnose the root cause.
        print(f"[run_algorithm_test] Error: {e}")
        try:
            # Best-effort: show SUMO process exit code (TraCI mode only)
            if sumo_process is not None:
                rc = sumo_process.poll()
                if rc is not None:
                    print(f"[run_algorithm_test] SUMO process exited with code: {rc}")
        except Exception:
            pass

        try:
            if bool(getattr(args, "sumo_log", False)):
                err_log = os.path.join(output_dir, "sumo_error.log")
                if os.path.exists(err_log):
                    try:
                        with open(err_log, "r", encoding="utf-8", errors="ignore") as f:
                            lines = f.readlines()[-60:]
                        if lines:
                            print("[run_algorithm_test] --- Tail of results/sumo_error.log ---")
                            for line in lines:
                                print(line.rstrip("\n"))
                            print("[run_algorithm_test] --- End of results/sumo_error.log ---")
                    except Exception:
                        pass
        except Exception:
            pass

        traceback.print_exc()
        try:
             with open(os.path.join(output_dir, "python_error.log"), "w", encoding="utf-8") as f:
                 f.write(traceback.format_exc())
        except Exception:
             pass
    finally:
        try:
            os.makedirs(output_dir, exist_ok=True)
            report_path = os.path.join(output_dir, "metrics_report.json")
            report = collector.generate_report()
            diagnostic_summary, diagnostic_notes = _build_diagnostic_summary(
                report=report,
                hier_solver_stats=hier_solver_stats,
                hier_exec_mode_stats=hier_exec_mode_stats,
                quality_counts=quality_counts,
                incidents_enabled=incidents_enabled,
                incident_stats=incident_stats,
                tl_control_stats=tl_control_stats,
            )
            try:
                import json

                diag_path = os.path.join(output_dir, "diagnostic_summary.json")
                with open(diag_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "diagnostic_summary": diagnostic_summary,
                            "diagnostic_notes": diagnostic_notes,
                        },
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )
                print(f"[run_algorithm_test] Saved diagnostics to {diag_path}")
            except Exception:
                pass
            collector.export_to_json(report_path)
            collector.print_summary()
            
            # Print Realtime Headway Stats
            try:
                rt_stats = collector.get_realtime_headway_stats()
                print("\n[run_algorithm_test] --- Realtime Headway Statistics ---")
                print(f"Total Samples: {rt_stats.get('count', 0)}")
                print(f"Mean Time Gap: {rt_stats.get('time_gap_mean', 0):.2f} s")
                print(f"Std Dev Time Gap: {rt_stats.get('time_gap_std', 0):.2f} s")
                print(f"Mean Distance Gap: {rt_stats.get('distance_gap_mean', 0):.2f} m")
                print(f"Std Dev Distance Gap: {rt_stats.get('distance_gap_std', 0):.2f} m")
                print("By Pair:")
                for pair, p_stat in rt_stats.get("by_pair", {}).items():
                     print(
                         f"  {pair}: Mean={p_stat.get('time_gap_mean', 0):.2f}s, "
                         f"Std={p_stat.get('time_gap_std', 0):.2f}s, "
                         f"Count={p_stat.get('count', 0)}"
                     )
                print("--------------------------------------------------\n")
            except Exception:
                pass

            # Save extra diagnostics (algorithm IO + control/event stats)
            try:
                import json

                extra_path = os.path.join(output_dir, "algo_debug_snapshot.json")
                extra = {
                    "last_algo_snapshot": last_algo_snapshot,
                    "data_quality": {
                        "counts": dict(quality_counts),
                        "examples": dict(quality_examples),
                        "extractor_stats": extractor.get_stats() if hasattr(extractor, "get_stats") else {},
                    },
                    "solver_stats": {
                        "hierarchical": dict(hier_solver_stats),
                        "hier_exec_modes": dict(hier_exec_mode_stats),
                    },
                    "tl_control_enabled": tl_control_enabled,
                    "tl_control_stats": dict(tl_control_stats),
                    "incidents_enabled": incidents_enabled,
                    "incident_stats": {
                        "events_total": int(incident_stats.get("events_total", 0)),
                        "by_kind": dict(incident_stats.get("by_kind", {})),
                        "by_target_vehicle_type": dict(incident_stats.get("by_target_vehicle_type", {})),
                    },
                }
                with open(extra_path, "w", encoding="utf-8") as f:
                    json.dump(extra, f, indent=2, ensure_ascii=False)
                print(f"[run_algorithm_test] Saved diagnostics to {extra_path}")
            except Exception:
                pass

            try:
                from visualization import generate_all_plots, generate_algo_io_plots

                generate_all_plots(collector, output_dir=output_dir)
                generate_algo_io_plots(
                    algo_io_dump_path,
                    output_dir=output_dir,
                    min_speed=float(args.min_speed),
                    max_speed=float(args.max_speed),
                    expected_headway=float(args.expected_headway),
                )
            except Exception as viz_e:
                print(f"[run_algorithm_test] Visualization skipped: {viz_e}")
        finally:
            _close_sumo(sumo_process)


if __name__ == "__main__":
    main()

