"""
路网数据提取模块
从 SUMO TraCI 提取算法所需的路网信息
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
    import traci
else:
    raise EnvironmentError("请设置环境变量 'SUMO_HOME'")


class NetworkExtractor:
    """
    路网信息提取器
    提取公交车前方的路段长度、站点信息和信号灯状态
    """
    
    def __init__(self, bus_route_edges: list, bus_stops: dict, stop_duration: float = 20.0):
        """
        初始化提取器
        
        Args:
            bus_route_edges: 公交路线的边列表，如 ['E01', 'E10', ...]
            bus_stops: 公交站点信息 {stop_id: {'lane': lane_id, 'centerPos': pos}}
            stop_duration: 站点停车时间(秒)
        """
        self.bus_route_edges = bus_route_edges
        self.bus_stops = bus_stops
        self.stop_duration = stop_duration
        
        # 缓存路段长度
        self._edge_lengths = {}
        # 采集数据质量统计（用于诊断“数据不可得/不合理”）
        self._stats = defaultdict(int)
        # 最近一次为每辆车提取的元信息（便于仿真脚本做在线诊断）
        self._last_bus_meta: dict[str, dict] = {}
        self._last_tls_quality: dict[tuple[str, int], dict] = {}
        # 按仿真步清空的轻量缓存，减少重复 TraCI 调用。
        self._step_key: float | None = None
        self._active_tls_logic_cache: dict[str, object] = {}
        self._tls_cycle_info_cache: dict[tuple[str, int], list | None] = {}
        self._green_segments_cache: dict[tuple[str, int, float], tuple[float, list[tuple[float, float]]] | None] = {}
        self._driving_distance_cache: dict[tuple[str, str, float], float | None] = {}
        self._route_end_cache: dict[str, str] = {}

    def get_stats(self) -> dict:
        """返回提取器的数据质量统计。"""
        return dict(self._stats)

    def get_last_bus_meta(self, bus_id: str) -> dict | None:
        """返回最近一次为 bus_id 计算的元信息（若不存在则为 None）。"""
        return self._last_bus_meta.get(bus_id)

    def begin_step(self, sim_time: float | None = None) -> None:
        """Reset per-step caches when simulation time advances."""
        step_key = None if sim_time is None else round(float(sim_time), 3)
        if step_key == self._step_key:
            return
        self._step_key = step_key
        self._active_tls_logic_cache.clear()
        self._tls_cycle_info_cache.clear()
        self._green_segments_cache.clear()
        self._driving_distance_cache.clear()
        self._route_end_cache.clear()

    def _get_route_end_edge(self, bus_id: str) -> str:
        """获取车辆当前路线的末端 edge（优先用车辆自身 route）。"""
        cached = self._route_end_cache.get(str(bus_id))
        if cached is not None:
            return str(cached)
        try:
            route = traci.vehicle.getRoute(bus_id)
            if route:
                result = str(route[-1])
                self._route_end_cache[str(bus_id)] = result
                return result
        except traci.exceptions.TraCIException:
            pass
        result = str(self.bus_route_edges[-1]) if self.bus_route_edges else ""
        self._route_end_cache[str(bus_id)] = result
        return result

    def _get_driving_distance(self, bus_id: str, edge_id: str, pos: float, log_error: bool = True) -> float | None:
        """
        返回从车辆当前位置到 (edge_id, pos) 的行驶距离（沿当前路线），不可达返回 None。
        """
        cache_key = (str(bus_id), str(edge_id), round(float(pos), 2))
        if cache_key in self._driving_distance_cache:
            return self._driving_distance_cache[cache_key]
        try:
            if not hasattr(traci.vehicle, "getDrivingDistance"):
                if log_error:
                    self._stats["driving_distance_api_missing"] += 1
                self._driving_distance_cache[cache_key] = None
                return None
            dist = traci.vehicle.getDrivingDistance(bus_id, edge_id, float(pos), 0)
            dist = float(dist)
            # 距离为负通常表示不可达（例如位于车辆后方），对于站点查询等场景是正常的
            if dist < 0:
                if log_error:
                    self._stats["driving_distance_negative"] += 1
                self._driving_distance_cache[cache_key] = None
                return None
            self._driving_distance_cache[cache_key] = dist
            return dist
        except traci.exceptions.TraCIException:
            if log_error:
                self._stats["driving_distance_traci_error"] += 1
            self._driving_distance_cache[cache_key] = None
            return None
        
    def _get_edge_length(self, edge_id: str) -> float:
        """获取边的长度（带缓存）"""
        if edge_id not in self._edge_lengths:
            try:
                # 获取边的第一条车道长度作为边长度
                lane_id = f"{edge_id}_0"
                self._edge_lengths[edge_id] = traci.lane.getLength(lane_id)
            except traci.exceptions.TraCIException:
                self._edge_lengths[edge_id] = 100.0  # 默认值
        return self._edge_lengths[edge_id]
    
    def _get_stop_on_edge(self, edge_id: str) -> float:
        """获取某条边上的站点停车时间（旧逻辑：整条边只要有站点就计入）。"""
        for _stop_id, stop_info in self.bus_stops.items():
            lane = stop_info.get("lane", "")
            if lane.startswith(edge_id):
                return float(self.stop_duration)
        return 0.0

    def _get_stop_distances(self, bus_id: str, remaining_distance: float) -> list[float]:
        """
        获取剩余路线内各站点相对当前位置的距离（米），用于把 stop_duration 分配到路段段上。
        """
        distances: list[float] = []
        for _stop_id, stop_info in self.bus_stops.items():
            lane = str(stop_info.get("lane", ""))
            if not lane:
                continue
            edge_id = lane.split("_")[0]
            pos = stop_info.get("centerPos")
            if pos is None:
                continue

            dist = self._get_driving_distance(bus_id, edge_id, float(pos), log_error=False)
            if dist is None:
                continue
            if 0.0 <= dist <= float(remaining_distance):
                distances.append(float(dist))
        distances.sort()
        return distances

    def _get_active_tls_logic(self, tl_id: str):
        """Return the active TLS logic when possible, otherwise the first available logic."""
        tl_key = str(tl_id)
        if tl_key in self._active_tls_logic_cache:
            return self._active_tls_logic_cache[tl_key]
        programs = traci.trafficlight.getAllProgramLogics(str(tl_id))
        if not programs:
            self._active_tls_logic_cache[tl_key] = None
            return None

        active_program_id = None
        try:
            active_program_id = str(traci.trafficlight.getProgram(str(tl_id)))
        except traci.exceptions.TraCIException:
            active_program_id = None

        if active_program_id:
            for logic in programs:
                if str(getattr(logic, "programID", "")) == active_program_id:
                    self._active_tls_logic_cache[tl_key] = logic
                    return logic
        self._active_tls_logic_cache[tl_key] = programs[0]
        return programs[0]

    def _estimate_phase_progress(
        self,
        tl_id: str,
        phases,
        current_phase_index: int,
    ) -> tuple[float, float, float]:
        """Estimate current phase elapsed/remaining time without getSpentDuration()."""
        phase_idx = max(0, min(int(current_phase_index), len(phases) - 1))
        phase_duration = max(0.0, float(getattr(phases[phase_idx], "duration", 0.0) or 0.0))
        sim_time = 0.0
        try:
            sim_time = float(traci.simulation.getTime())
        except traci.exceptions.TraCIException:
            sim_time = 0.0

        remaining = 0.0
        try:
            remaining = max(0.0, float(traci.trafficlight.getNextSwitch(str(tl_id))) - float(sim_time))
        except traci.exceptions.TraCIException:
            self._stats["tls_next_switch_traci_error"] += 1
            remaining = 0.0

        if phase_duration <= 1e-6:
            self._stats["tls_phase_duration_invalid"] += 1
            return 0.0, float(remaining), 0.0

        if remaining <= phase_duration + 1e-6:
            elapsed = max(0.0, min(float(phase_duration), float(phase_duration) - float(remaining)))
            return float(elapsed), float(remaining), 1.0

        # Actuated or externally adjusted phases can expose a remaining time longer than
        # the nominal phase duration. Keep a conservative low-confidence estimate instead
        # of dropping to a hard default.
        self._stats["tls_phase_progress_estimated"] += 1
        clamped_remaining = min(float(remaining), float(phase_duration))
        elapsed = max(0.0, float(phase_duration) - float(clamped_remaining))
        return float(elapsed), float(remaining), 0.5
    
    def get_remaining_route(self, bus_id: str) -> list:
        """
        获取公交车剩余路线的路段信息（与规则算法假设对齐）：
        - road_info 的每一段对应“到下一个信号灯（或终点）的距离”
        - traffic_light_state 的每一项对应“下一个信号灯”的状态
        满足：len(road_info) == len(traffic_light_state) + 1
        """
        road_info, _tl_info, _ = self.get_remaining_route_info(bus_id)
        return road_info

    def get_road_info(self, bus_id: str) -> list:
        """兼容接口：等价于 get_remaining_route()"""
        return self.get_remaining_route(bus_id)

    def _get_traffic_light_cycle_info(self, tl_id: str, tl_index: int) -> list | None:
        """
        获取单个信号灯的周期信息
        Returns: [周期, 绿信比, 当前相位秒数, 置信度] 或 None
        """
        cache_key = (str(tl_id), int(tl_index))
        if cache_key in self._tls_cycle_info_cache:
            cached = self._tls_cycle_info_cache[cache_key]
            return list(cached) if cached is not None else None

        try:
            logic = self._get_active_tls_logic(str(tl_id))
            if logic is None:
                self._tls_cycle_info_cache[cache_key] = None
                return None
            phases = getattr(logic, "phases", None)
            if not phases:
                self._stats["tls_no_phases"] += 1
                self._tls_cycle_info_cache[cache_key] = None
                return None

            cycle_time = float(sum(p.duration for p in phases))
            if cycle_time <= 0:
                self._stats["tls_cycle_invalid"] += 1
                self._tls_cycle_info_cache[cache_key] = None
                return None

            # 仅统计“车辆将要通过的连接(tl_index)”上的绿灯比例，避免把其他方向的绿算进去
            def _is_green(state: str) -> bool:
                if tl_index < 0 or tl_index >= len(state):
                    return False
                return state[tl_index] in ("g", "G")

            if any(tl_index < 0 or tl_index >= len(p.state) for p in phases):
                self._stats["tls_index_oob_in_phase_state"] += 1

            # 检测该连接是否存在“非连续绿灯段”，否则算法的“先绿后红”近似会偏差较大
            green_flags = [bool(_is_green(p.state)) for p in phases]
            segments = 0
            prev = False
            for g in green_flags:
                if g and not prev:
                    segments += 1
                prev = g
            if segments == 0:
                self._stats["tls_no_green_for_connection"] += 1
            elif segments > 1:
                self._stats["tls_non_contiguous_green"] += 1

            green_time = float(sum(p.duration for p in phases if _is_green(p.state)))
            green_ratio = green_time / cycle_time
            self._last_tls_quality[(str(tl_id), int(tl_index))] = {
                "green_segments": int(segments),
                "has_green": bool(segments > 0),
                "green_ratio": float(green_ratio),
                "cycle_time": float(cycle_time),
            }

            current_phase_index = int(traci.trafficlight.getPhase(str(tl_id)))
            current_phase_index = max(0, min(current_phase_index, len(phases) - 1))
            phase_elapsed, _remaining, phase_confidence = self._estimate_phase_progress(
                str(tl_id),
                phases,
                current_phase_index,
            )

            phase_start = float(sum(phases[i].duration for i in range(current_phase_index)))
            current_phase_in_cycle = (phase_start + float(phase_elapsed)) % cycle_time

            # 将“周期 0 时刻”旋转到该连接的绿灯起始点，使算法的“先绿后红”假设更贴近真实相位
            offset_to_green_start = 0.0
            acc = 0.0
            found_green = False
            for p in phases:
                if _is_green(p.state):
                    offset_to_green_start = acc
                    found_green = True
                    break
                acc += float(p.duration)
            if not found_green:
                offset_to_green_start = 0.0

            rotated_phase_in_cycle = (current_phase_in_cycle - offset_to_green_start) % cycle_time

            self._last_tls_quality[(str(tl_id), int(tl_index))]["phase_progress_confidence"] = float(phase_confidence)
            result = [cycle_time, float(green_ratio), float(rotated_phase_in_cycle), float(phase_confidence)]
            self._tls_cycle_info_cache[cache_key] = list(result)
            return result

        except traci.exceptions.TraCIException:
            self._stats["tls_cycle_traci_error"] += 1
            self._tls_cycle_info_cache[cache_key] = None
            return None

    def get_green_segments_abs(self, tl_id: str, tl_index: int, t_now: float) -> tuple[float, list[tuple[float, float]]] | None:
        """
        返回指定 TLS 连接（tl_index）在“当前周期”内的绿灯时间段（绝对时间）。

        说明：
        - 该接口不会改变现有 get_algorithm_input 的 tl_info 数据结构；
          仅供 hierarchical controller 使用更精细的绿窗（解决“非连续绿段”近似误差）。
        - segments 以 program[0] 的 phases 作为周期定义（cycle start = phase 0）。

        Returns:
            (cycle_time, segments_abs) 或 None
            - cycle_time: 周期秒数
            - segments_abs: [(start_abs,end_abs), ...] 可能包含已过去的段（同一周期内），由上层过滤。
        """
        cache_key = (str(tl_id), int(tl_index), round(float(t_now), 3))
        if cache_key in self._green_segments_cache:
            cached = self._green_segments_cache[cache_key]
            if cached is None:
                return None
            cycle_time, segments_abs = cached
            return float(cycle_time), list(segments_abs)
        try:
            logic = self._get_active_tls_logic(str(tl_id))
            if logic is None:
                self._stats["tls_segments_no_program"] += 1
                self._green_segments_cache[cache_key] = None
                return None
            phases = getattr(logic, "phases", None)
            if not phases:
                self._stats["tls_segments_no_phases"] += 1
                self._green_segments_cache[cache_key] = None
                return None

            cycle_time = float(sum(float(p.duration) for p in phases))
            if cycle_time <= 1e-6:
                self._stats["tls_segments_cycle_invalid"] += 1
                self._green_segments_cache[cache_key] = None
                return None

            def _is_green(state: str) -> bool:
                if int(tl_index) < 0 or int(tl_index) >= len(state):
                    return False
                return state[int(tl_index)] in ("g", "G")

            # Compute green segments in cycle time.
            segments_cycle: list[tuple[float, float]] = []
            acc = 0.0
            seg_start = None
            for p in phases:
                dur = float(p.duration)
                g = _is_green(str(p.state))
                if g and seg_start is None:
                    seg_start = acc
                if (not g) and seg_start is not None:
                    segments_cycle.append((float(seg_start), float(acc)))
                    seg_start = None
                acc += dur
            if seg_start is not None:
                segments_cycle.append((float(seg_start), float(acc)))

            if not segments_cycle:
                self._stats["tls_segments_no_green"] += 1
                self._green_segments_cache[cache_key] = None
                return None

            # Current time in cycle (phase 0 aligned).
            phase_idx = int(traci.trafficlight.getPhase(str(tl_id)))
            phase_idx = max(0, min(phase_idx, len(phases) - 1))
            spent, _remaining, _phase_confidence = self._estimate_phase_progress(str(tl_id), phases, phase_idx)
            phase_start = float(sum(float(phases[i].duration) for i in range(phase_idx)))
            t_in_cycle = (phase_start + spent) % cycle_time

            cycle_start_abs = float(t_now) - float(t_in_cycle)
            segments_abs = [(cycle_start_abs + a, cycle_start_abs + b) for a, b in segments_cycle if b > a + 1e-9]
            result = (float(cycle_time), segments_abs)
            self._green_segments_cache[cache_key] = result
            return float(cycle_time), list(segments_abs)
        except Exception:
            self._stats["tls_segments_traci_error"] += 1
            self._green_segments_cache[cache_key] = None
            return None
    
    def get_traffic_light_info(self, bus_id: str) -> list:
        """
        获取公交车前方信号灯的状态信息
        
        Args:
            bus_id: 公交车ID
            
        Returns:
            list: [[周期, 绿信比, 当前相位秒数], ...] 按距离排序
        """
        try:
            tls_data = traci.vehicle.getNextTLS(bus_id)
        except traci.exceptions.TraCIException:
            return []
        
        tl_info_list = []

        for tl_id, tl_index, _distance, _state in tls_data:
            info = self._get_traffic_light_cycle_info(str(tl_id), int(tl_index))
            if info is not None:
                tl_info_list.append(info)

        return tl_info_list

    def get_traffic_light_info_by_id(self, tl_id: str) -> list | None:
        """兼容接口：按 tl_id 返回 [周期, 绿信比, 当前相位秒数, 置信度]"""
        # 无 tl_index 时无法准确计算该连接的绿灯比例，这里保留旧接口但返回 None

        return None

    def get_remaining_route_info(self, bus_id: str) -> tuple[list, list, list]:
        """
        兼容接口：返回 (road_segments, tl_states, tl_ids)
        - road_segments: [[路段长度, 停车时间], ...]
        - tl_states: [[周期, 绿信比, 相位, 置信度], ...]
        - tl_ids: [tl_id, ...] 对应每个信号灯的ID

        """
        try:
            tls_data = traci.vehicle.getNextTLS(bus_id)
        except traci.exceptions.TraCIException:
            self._stats["next_tls_traci_error"] += 1
            tls_data = []
        if not tls_data:
            self._stats["next_tls_empty"] += 1

        end_edge = self._get_route_end_edge(bus_id)
        end_pos = max(0.0, self._get_edge_length(end_edge) - 0.1) if end_edge else 0.0

        remaining_distance = None
        remaining_distance_source = "drivingDistance"
        if end_edge:
            remaining_distance = self._get_driving_distance(bus_id, end_edge, end_pos)
        if remaining_distance is None:
            # fallback：用最后一个 TLS 的距离 + 100m 作为“规划终点”，保证 ETA 口径一致
            if tls_data:
                self._stats["remaining_distance_fallback_tls_plus_100"] += 1
                remaining_distance = float(tls_data[-1][2]) + 100.0
                remaining_distance_source = "tls_plus_100"
            else:
                self._stats["remaining_distance_fallback_fixed_300"] += 1
                remaining_distance = 300.0
                remaining_distance_source = "fixed_300"

        # 过滤到“规划终点”以内的信号灯，并构造距离段
        tls_filtered = []
        for tl_id, tl_index, dist, state in tls_data:
            dist = float(dist)
            if 0.0 <= dist <= float(remaining_distance):
                tls_filtered.append((str(tl_id), int(tl_index), dist, str(state)))

        # Extend TLS lookahead across the loop boundary (scenario fallback).
        # Removed hardcoded standard_tls which was specific to one scenario.
        # Ideally, we should use static route analysis to find next TLS across loop.
        pass

        tls_filtered.sort(key=lambda x: x[2])
        tls_distances = [t[2] for t in tls_filtered]

        # road_segments: 与 tls 一一对应的“到下一个 TLS 的距离”，最后追加“TLS 后到终点的距离”
        road_lengths: list[float] = []
        prev = 0.0
        for dist in tls_distances:
            road_lengths.append(max(0.0, float(dist) - prev))
            prev = float(dist)
        
        horizon_end = float(remaining_distance)
        if tls_filtered and tls_filtered[-1][2] > horizon_end:
            horizon_end = float(tls_filtered[-1][2]) + 100.0

        road_lengths.append(max(0.0, float(horizon_end) - prev))

        # 分配站点停车时间到对应段（仅当前 loop 范围内的站点）。
        stop_times = [0.0 for _ in road_lengths]
        stop_distances = self._get_stop_distances(bus_id, float(remaining_distance))
        if stop_distances:
            boundaries = []
            acc = 0.0
            for length in road_lengths:
                acc += float(length)
                boundaries.append(acc)

            for d in stop_distances:
                for idx, bound in enumerate(boundaries):
                    if d <= bound + 1e-6:
                        stop_times[idx] += float(self.stop_duration)
                        break

        road_info = [[float(length), float(stop)] for length, stop in zip(road_lengths, stop_times)]

        tl_info: list[list[float]] = []
        tl_ids: list[str] = []
        tls_meta: list[dict] = []
        for tl_id, tl_index, _dist, _state in tls_filtered:
            tl_ids.append(str(tl_id))
            info = self._get_traffic_light_cycle_info(tl_id, tl_index)
            if info is None:
                self._stats["tls_info_default_used"] += 1
                tl_info.append([72.0, 0.5, 0.0, 0.0])

                tls_meta.append(
                    {
                        "tl_id": str(tl_id),
                        "tl_index": int(tl_index),
                        "used_default": True,
                        **self._last_tls_quality.get((str(tl_id), int(tl_index)), {}),
                    }
                )
            else:
                tl_info.append(info)
                tls_meta.append(
                    {
                        "tl_id": str(tl_id),
                        "tl_index": int(tl_index),
                        "used_default": False,
                        **self._last_tls_quality.get((str(tl_id), int(tl_index)), {}),
                    }
                )

        self._last_bus_meta[bus_id] = {
            "end_edge": str(end_edge),
            "remaining_distance_m": float(remaining_distance),
            "remaining_distance_source": str(remaining_distance_source),
            "tls_raw_count": int(len(tls_data)),
            "tls_used_count": int(len(tls_filtered)),
            "tls_default_count": int(sum(1 for x in tls_meta if x.get("used_default"))),
            "tls_meta": tls_meta,
        }

        # 保证数量一致：len(road_info) == len(tl_info) + 1
        return road_info, tl_info, tl_ids
    
    def get_algorithm_input(self, bus_ids: list) -> tuple:
        """
        为算法准备输入数据
        
        Args:
            bus_ids: 公交车ID列表，按发车顺序（索引0为尾车）
            
        Returns:
            tuple: (road_info_list, speed_list, tl_info_list, tl_id_list)
                - road_info_list: [[[路段长度, 停车时间], ...], ...]
                - speed_list: [速度, ...]
                - tl_info_list: [[[周期, 绿信比, 相位], ...], ...]
                - tl_id_list: [[tl_id, ...], ...]
        """
        road_info_list = []
        speed_list = []
        tl_info_list = []
        tl_id_list = []
        try:
            self.begin_step(float(traci.simulation.getTime()))
        except traci.exceptions.TraCIException:
            self.begin_step(None)
        
        for bus_id in bus_ids:
            try:
                # 路段/信号灯信息（确保 len(road_info) == len(tl_info)+1）
                road_info, tl_info, tl_ids = self.get_remaining_route_info(bus_id)
                if not road_info:
                    road_info = [[300.0, 0.0]]
                    tl_info = []
                    tl_ids = []
                road_info_list.append(road_info)
                
                # 当前速度
                speed = traci.vehicle.getSpeed(bus_id)
                speed_list.append(float(speed) if float(speed) > 0.1 else 0.1)

                tl_info_list.append(tl_info)
                tl_id_list.append(tl_ids)
                
            except traci.exceptions.TraCIException:
                # 车辆可能不在仿真中
                road_info_list.append([[300.0, 0.0]])
                speed_list.append(0.1)
                tl_info_list.append([])
                tl_id_list.append([])

        
        return road_info_list, speed_list, tl_info_list, tl_id_list
