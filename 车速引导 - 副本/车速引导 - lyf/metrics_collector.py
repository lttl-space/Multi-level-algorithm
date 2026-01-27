"""
评价指标采集模块
用于采集和计算公交车速引导算法的各项评价指标
"""

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from collections import defaultdict
import bisect
import bisect


@dataclass
class ControlLog:
    """控制决策日志"""
    time: float
    cmd_speed: float
    dist_to_tls: float
    tls_state: str
    road_speed_limit: float


@dataclass
class RealtimeHeadway:
    """实时车头时距记录"""
    time: float
    front_bus: str
    rear_bus: str
    distance_gap: float  # 空间间隔 (米)
    time_gap: float      # 时间间隔 (秒)，优先使用时空车头时距
    spacetime_headway: float = -1.0  # 时空车头时距 (秒)
    projected_headway: float = -1.0  # 投影时距 (秒)，例如 gap/v_nom（用于对比或控制代理）
    headway_source: str = ""  # "spacetime" / "station" / ""


@dataclass
class StopEvent:
    """停车事件记录"""
    time: float
    bus_id: str
    edge_id: str
    lane_id: str
    lane_pos: float
    speed: float
    reason: str
    tls_id: Optional[str] = None
    tls_state: Optional[str] = None
    tls_dist: Optional[float] = None
    stop_id: Optional[str] = None
    at_stop: bool = False
    planned_stop_remaining: Optional[float] = None
    front_gap: Optional[float] = None
    front_rel_speed: Optional[float] = None
    loop_count: int = 0
    global_distance: Optional[float] = None


@dataclass
class BusState:
    """公交车状态"""
    bus_id: str
    position: float = 0.0
    speed: float = 0.0
    edge_id: str = ""
    lane_position: float = 0.0
    is_stopped: bool = False
    stop_count: int = 0
    last_was_stopped: bool = False
    loop_count: int = 0
    last_edge: str = ""
    
    # 时间记录
    departure_time: float = 0.0
    arrival_times: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    
    # 速度记录
    speed_history: List[tuple] = field(default_factory=list)
    
    # 停车记录 {start_time, x, y, duration, edge_id}
    stop_events: List[dict] = field(default_factory=list)  # (time, speed)
    
    # 控制决策记录
    control_history: List[ControlLog] = field(default_factory=list)

    # 等待时间
    # 注意：这里记录的是“总停车累计时间”，包含站点停车/路口排队等，并不等同于“红灯等待时间”。
    wait_time_at_lights: float = 0.0
    current_wait_start: Optional[float] = None

    # 计划停车（站点服务）统计：由仿真脚本显式上报，用于与“非计划停车”区分
    planned_stop_count: int = 0
    planned_stop_time: float = 0.0


class MetricsCollector:
    """评价指标采集器"""
    
    def __init__(self, expected_headway: float = 90.0, stop_threshold: float = 0.1):
        """
        初始化采集器
        
        Args:
            expected_headway: 期望车头时距(秒)
            stop_threshold: 停车判定阈值(m/s)，低于此速度视为停车
        """
        self.expected_headway = expected_headway
        self.stop_threshold = stop_threshold
        
        # 公交车状态
        self.buses: Dict[str, BusState] = {}
        
        # 全局记录
        self.simulation_start_time: float = 0.0
        self.simulation_end_time: float = 0.0
        
        # 站点到达记录 {station_id: [(bus_id, arrival_time), ...]}
        self.station_arrivals: Dict[str, List[tuple]] = defaultdict(list)
        
        # 信号灯通过记录：支持 (bus_id,time,was_green[,wait_time,had_stop]) 两种格式。
        self.traffic_light_passes: Dict[str, List[tuple]] = defaultdict(list)

        # 实时车头时距记录 [(time, front_bus, rear_bus, distance_gap, time_gap), ...]
        self.realtime_headways: List[RealtimeHeadway] = []

        # 停车事件记录
        self.stop_events: List[StopEvent] = []

        # 起点边（用于检测循环）
        self.start_edge = "E00"
        
        # 独立维护的全网轨迹历史 {bus_id: [(dist, time), ...]}
        self.trajectory_history: Dict[str, List[tuple]] = defaultdict(list)

        # 站点的全局距离锚点 {station_id: global_distance} + 路线长度
        self.station_positions: Dict[str, float] = {}
        self.route_length: float = 0.0
        # 站点通过记录（按全局距离穿越计算）{station_id: [(bus_id, time, dist), ...]}
        self.station_passes: Dict[str, List[tuple]] = defaultdict(list)
        # 站点 headway 的最近值缓存 {rear->front: headway}
        self.latest_station_headways: Dict[str, float] = {}
        # 每辆车最近一次观测到的全局距离/时间
        self.last_seen: Dict[str, tuple] = {}

    def set_station_positions(self, station_positions: Dict[str, float], route_length: float):
        """设置站点全局距离锚点，用于时空 headway 计算。"""
        self.station_positions = {k: float(v) for k, v in station_positions.items()}
        self.route_length = float(route_length)
        if self.start_edge and self.start_edge not in self.station_positions:
            self.station_positions[self.start_edge] = 0.0
        
    def register_bus(self, bus_id: str, departure_time: float):
        """注册公交车"""
        self.buses[bus_id] = BusState(
            bus_id=bus_id,
            departure_time=departure_time
        )
        
    def update_bus_state(self, bus_id: str, time: float, speed: float, 
                         edge_id: str, lane_position: float, 
                         x: Optional[float] = None, y: Optional[float] = None):
        """
        更新公交车状态
        
        Returns:
            bool: 是否检测到新的一圈完成
        """
        if bus_id not in self.buses:
            self.register_bus(bus_id, time)
            
        bus = self.buses[bus_id]
        
        # 检测循环完成（从其他边回到起点边）
        loop_completed = False
        if edge_id == self.start_edge and bus.last_edge != self.start_edge and bus.last_edge != "":
            bus.loop_count += 1
            loop_completed = True
            print(f"[MetricsCollector] {bus_id} 完成第 {bus.loop_count} 圈")
        
        # 全局轨迹历史通过 update_trajectory() 由主循环显式更新。

        
        # 更新边记录
        bus.last_edge = edge_id
        
        # 记录速度历史
        bus.speed_history.append((time, speed))
        
        # 检测停车
        is_stopped = speed < self.stop_threshold
        if is_stopped and not bus.last_was_stopped:
            # 刚刚停下来
            bus.stop_count += 1
            bus.current_wait_start = time
            
            # Record stop event start
            if x is not None and y is not None:
                bus.stop_events.append({
                    "start_time": time,
                    "x": x,
                    "y": y,
                    "duration": 0.0,
                    "edge_id": edge_id
                })
        elif not is_stopped and bus.last_was_stopped:
            # 刚刚启动
            if bus.current_wait_start is not None:
                duration = time - bus.current_wait_start
                bus.wait_time_at_lights += duration
                bus.current_wait_start = None
                
                # Update last stop event duration
                if bus.stop_events:
                    bus.stop_events[-1]["duration"] = duration
                
        bus.last_was_stopped = is_stopped
        bus.is_stopped = is_stopped
        bus.speed = speed
        bus.edge_id = edge_id
        bus.lane_position = lane_position
        
        return loop_completed
        
    def record_station_arrival(self, bus_id: str, station_id: str, time: float):
        """记录到站时间"""
        self.station_arrivals[station_id].append((bus_id, time))
        if bus_id in self.buses:
            self.buses[bus_id].arrival_times[station_id].append(time)
        print(f"[MetricsCollector] {bus_id} 到达站点 {station_id} @ {time:.1f}s")
            
    def record_traffic_light_pass(
        self,
        bus_id: str,
        tl_id: str,
        time: float,
        was_green: bool,
        wait_time: float = 0.0,
        had_stop: Optional[bool] = None,
    ):
        """
        记录信号灯通过

        Args:
            was_green: 通过停止线瞬间是否为绿灯
            wait_time: 通过前在停止线附近累计的停车等待时间（秒）
            had_stop: 通过前是否发生过停车（默认由 wait_time 推断）
        """
        if had_stop is None:
            had_stop = float(wait_time) > 1e-6
        self.traffic_light_passes[tl_id].append((bus_id, time, bool(was_green), float(wait_time), bool(had_stop)))

    def record_planned_stop(self, bus_id: str, duration: float):
        """记录一次计划停车（站点服务）。"""
        if bus_id not in self.buses:
            self.register_bus(bus_id, self.simulation_start_time)
        self.buses[bus_id].planned_stop_count += 1
        self.buses[bus_id].planned_stop_time += float(duration)

    def record_control_decision(self, bus_id: str, time: float, cmd_speed: float,
                              dist_to_tls: float, tls_state: str, road_speed_limit: float):
        """记录控制决策"""
        if bus_id in self.buses:
            self.buses[bus_id].control_history.append(ControlLog(
                time=time,
                cmd_speed=cmd_speed,
                dist_to_tls=dist_to_tls,
                tls_state=tls_state,
                road_speed_limit=road_speed_limit
            ))

    def record_realtime_headway(self, time: float, front_bus: str, rear_bus: str,
                                 distance_gap: float, rear_bus_speed: float, **kwargs):

        """
        记录实时车头时距

        Args:
            time: 当前仿真时间
            front_bus: 前车ID
            rear_bus: 后车ID
            distance_gap: 空间间隔 (米)，基于累计行驶距离计算
            rear_bus_speed: 后车当前速度 (m/s)
            spacetime_headway: 时空车头时距 (秒), default -1.0
        """
        # 仅记录“同位置”时空车头时距；无该值则不记入实时曲线
        spacetime = float(kwargs.get('spacetime_headway', -1.0))
        if spacetime < 0.0:
            return
        projected = float(kwargs.get("projected_headway", -1.0))
        source = str(kwargs.get("headway_source", ""))
        time_gap = spacetime

        self.realtime_headways.append(RealtimeHeadway(
            time=time,
            front_bus=front_bus,
            rear_bus=rear_bus,
            distance_gap=distance_gap,
            time_gap=min(time_gap, 9999.0),  # 限制最大值避免无穷大
            spacetime_headway=spacetime,
            projected_headway=projected,
            headway_source=source,
        ))

    def record_stop_event(self, event: StopEvent):
        """记录停车事件。"""
        self.stop_events.append(event)


    def get_realtime_headway_stats(self) -> Dict:
        """获取实时车头时距统计"""
        if not self.realtime_headways:
            return {
                'count': 0,
                'time_gap_mean': 0,
                'time_gap_std': 0,
                'distance_gap_mean': 0,
                'by_pair': {}
            }

        # 按车辆对分组
        by_pair: Dict[str, List[RealtimeHeadway]] = defaultdict(list)
        for hw in self.realtime_headways:
            pair_key = f"{hw.rear_bus}->{hw.front_bus}"
            by_pair[pair_key].append(hw)

        # 计算统计：只统计相邻对（排除环回 head->tail），避免与可视化/优化口径不一致
        valid_pairs = {"bus_2->bus_1", "bus_3->bus_2"}
        valid_headways = [hw for hw in self.realtime_headways if f"{hw.rear_bus}->{hw.front_bus}" in valid_pairs]
        all_time_gaps = [hw.time_gap for hw in valid_headways if hw.time_gap < 9999]
        all_dist_gaps = [hw.distance_gap for hw in valid_headways]

        pair_stats = {}
        for pair_key, hws in by_pair.items():
            time_gaps = [hw.time_gap for hw in hws if hw.time_gap < 9999]
            dist_gaps = [hw.distance_gap for hw in hws]
            pair_stats[pair_key] = {
                'count': len(hws),
                'time_gap_mean': sum(time_gaps) / len(time_gaps) if time_gaps else 0,
                'time_gap_std': self._calc_std(time_gaps) if time_gaps else 0,
                'distance_gap_mean': sum(dist_gaps) / len(dist_gaps) if dist_gaps else 0,
                'distance_gap_std': self._calc_std(dist_gaps) if dist_gaps else 0,
            }

        return {
            'count': len(valid_headways),
            'time_gap_mean': sum(all_time_gaps) / len(all_time_gaps) if all_time_gaps else 0,
            'time_gap_std': self._calc_std(all_time_gaps) if all_time_gaps else 0,
            'distance_gap_mean': sum(all_dist_gaps) / len(all_dist_gaps) if all_dist_gaps else 0,
            'distance_gap_std': self._calc_std(all_dist_gaps) if all_dist_gaps else 0,
            'by_pair': pair_stats
        }

    def get_bus_loop_count(self, bus_id: str) -> int:
        """获取公交车完成的圈数"""
        if bus_id in self.buses:
            return self.buses[bus_id].loop_count
        return 0
        
    def calculate_headway_stats(self) -> Dict:
        """计算车头时距统计（基于站点锚点的时空通过时刻）。"""
        headways = []
        headway_by_station = {}

        station_ids = set(self.station_arrivals.keys()) | set(self.station_passes.keys())
        for station_id in station_ids:
            arrivals = self.station_passes.get(station_id) or self.station_arrivals.get(station_id, [])
            # 按时间排序
            sorted_arrivals = sorted(arrivals, key=lambda x: x[1])
            station_headways = []

            for i in range(1, len(sorted_arrivals)):
                prev_bus = sorted_arrivals[i - 1][0]
                curr_bus = sorted_arrivals[i][0]
                if str(prev_bus) == str(curr_bus):
                    continue

                # 只统计相邻对（排除环回 bus_3->bus_1）
                is_valid = False
                if str(prev_bus) == "bus_1" and str(curr_bus) == "bus_2":
                    is_valid = True
                elif str(prev_bus) == "bus_2" and str(curr_bus) == "bus_3":
                    is_valid = True
                if not is_valid:
                    continue

                headway = float(sorted_arrivals[i][1]) - float(sorted_arrivals[i - 1][1])
                headways.append(headway)
                station_headways.append({
                    'from_bus': prev_bus,
                    'to_bus': curr_bus,
                    'headway': headway,
                    'deviation': headway - self.expected_headway
                })

            headway_by_station[station_id] = station_headways
            

        stats = {
            'all_headways': headways,
            'by_station': headway_by_station,
            'mean': sum(headways) / len(headways) if headways else 0,
            'min': min(headways) if headways else 0,
            'max': max(headways) if headways else 0,
            'std': self._calc_std(headways) if headways else 0,
            'mean_deviation': sum(abs(h - self.expected_headway) for h in headways) / len(headways) if headways else 0,
            'mean_absolute_deviation': sum(abs(h - (sum(headways) / len(headways))) for h in headways) / len(headways) if headways else 0,
        }
        
        return stats
        
    def _calc_std(self, values: List[float]) -> float:
        """计算标准差"""
        if len(values) < 2:
            return 0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5
        
    def get_stop_counts(self) -> Dict[str, int]:
        """获取各公交车停车次数"""
        return {bus_id: bus.stop_count for bus_id, bus in self.buses.items()}

    def get_planned_stop_counts(self) -> Dict[str, int]:
        """获取计划停车次数（站点服务）。"""
        return {bus_id: bus.planned_stop_count for bus_id, bus in self.buses.items()}

    def get_unplanned_stop_counts(self) -> Dict[str, int]:
        """获取非计划停车次数（总停车次数 - 计划停车次数，近似）。"""
        counts = {}
        for bus_id, bus in self.buses.items():
            counts[bus_id] = max(0, int(bus.stop_count) - int(bus.planned_stop_count))
        return counts
        
    def get_speed_stats(self) -> Dict:
        """获取速度统计"""
        stats = {}
        for bus_id, bus in self.buses.items():
            if bus.speed_history:
                speeds = [s[1] for s in bus.speed_history]
                stats[bus_id] = {
                    'mean': sum(speeds) / len(speeds),
                    'min': min(speeds),
                    'max': max(speeds),
                    'std': self._calc_std(speeds)
                }
        return stats
        
    def get_traffic_light_stats(self) -> Dict:
        """获取信号灯通过统计"""
        total_passes = 0
        pass_on_green = 0
        green_wave_passes = 0
        total_wait_time = 0.0
        
        for tl_id, passes in self.traffic_light_passes.items():
            for item in passes:
                total_passes += 1
                # 兼容两种格式：(bus_id,time,was_green) 或 (bus_id,time,was_green,wait_time,had_stop)
                was_green = bool(item[2]) if len(item) >= 3 else False
                wait_time = float(item[3]) if len(item) >= 4 else 0.0
                had_stop = bool(item[4]) if len(item) >= 5 else (wait_time > 1e-6)

                if was_green:
                    pass_on_green += 1

                total_wait_time += wait_time

                # 绿波/不停车通过：通过前没有发生停车等待
                if not had_stop:
                    green_wave_passes += 1
                    
        pass_on_green_rate = pass_on_green / total_passes if total_passes > 0 else 0.0
        green_wave_rate = green_wave_passes / total_passes if total_passes > 0 else 0.0
        avg_wait_time = total_wait_time / total_passes if total_passes > 0 else 0.0

        return {
            "total_passes": total_passes,
            "pass_on_green": pass_on_green,
            "pass_on_green_rate": pass_on_green_rate,
            # 兼容旧字段名：green_rate 仍表示“通过瞬间为绿灯的比例”
            "green_passes": pass_on_green,
            "green_rate": pass_on_green_rate,
            "green_wave_passes": green_wave_passes,
            "green_wave_rate": green_wave_rate,
            "total_wait_time": total_wait_time,
            "avg_wait_time": avg_wait_time,
        }
        
    def get_wait_times(self) -> Dict[str, float]:
        """
        获取各公交车累计停车时间（秒）

        注意：此处为“总停车时间”，包含站点服务/路口排队等；并不等同于“红灯等待时间”。
        """
        result: Dict[str, float] = {}
        for bus_id, bus in self.buses.items():
            total = float(bus.wait_time_at_lights)
            if bus.current_wait_start is not None:
                # 结束时仍处于停车状态，补齐最后一段
                end_time = self.simulation_end_time if self.simulation_end_time > 0 else (
                    bus.speed_history[-1][0] if bus.speed_history else 0.0
                )
                total += max(0.0, float(end_time) - float(bus.current_wait_start))
            result[bus_id] = total
        return result

    def get_planned_stop_times(self) -> Dict[str, float]:
        """获取计划停车累计时间（秒）。"""
        return {bus_id: float(bus.planned_stop_time) for bus_id, bus in self.buses.items()}

    def get_unplanned_stop_times(self) -> Dict[str, float]:
        """获取非计划停车累计时间（总停车时间 - 计划停车时间，近似）。"""
        total = self.get_wait_times()
        planned = self.get_planned_stop_times()
        return {bus_id: max(0.0, float(total.get(bus_id, 0.0)) - float(planned.get(bus_id, 0.0))) for bus_id in self.buses.keys()}

    def get_signal_wait_times(self) -> Dict[str, float]:
        """获取各公交车在信号灯前的停车等待时间（按通过记录汇总）。"""
        by_bus: Dict[str, float] = defaultdict(float)
        for _tl_id, passes in self.traffic_light_passes.items():
            for item in passes:
                if len(item) < 4:
                    continue
                bus_id = str(item[0])
                by_bus[bus_id] += float(item[3])
        return dict(by_bus)

    def get_intersection_stop_counts(self) -> Dict[str, int]:
        """按 TLS pass 统计的交叉口停车次数（每次过线至多计一次）。"""
        counts: Dict[str, int] = defaultdict(int)
        for _tl_id, passes in self.traffic_light_passes.items():
            for item in passes:
                if len(item) < 3:
                    continue
                bus_id = str(item[0])
                wait_time = float(item[3]) if len(item) >= 4 else 0.0
                had_stop = bool(item[4]) if len(item) >= 5 else (wait_time > 1e-6)
                if had_stop:
                    counts[bus_id] += 1
        return dict(counts)

    def get_stop_event_stats(self) -> Dict[str, Dict[str, int]]:
        """统计停车事件数量（按原因/车辆）。"""
        by_reason: Dict[str, int] = defaultdict(int)
        by_bus: Dict[str, int] = defaultdict(int)
        for event in self.stop_events:
            by_reason[str(event.reason)] += 1
            by_bus[str(event.bus_id)] += 1
        return {"by_reason": dict(by_reason), "by_bus": dict(by_bus), "count": len(self.stop_events)}
        
    def get_loop_times(self) -> Dict[str, List[float]]:
        """获取每圈用时"""
        loop_times = {}
        for bus_id, bus in self.buses.items():
            # 从到站记录计算每圈时间
            if self.start_edge in bus.arrival_times:
                times = bus.arrival_times[self.start_edge]
                loop_durations = []
                for i in range(1, len(times)):
                    loop_durations.append(times[i] - times[i-1])
                loop_times[bus_id] = loop_durations
        return loop_times
        
    def generate_report(self) -> Dict:
        """生成完整评价报告"""
        headway_stats = self.calculate_headway_stats()
        speed_stats = self.get_speed_stats()
        tl_stats = self.get_traffic_light_stats()
        
        # Serialize control logs
        control_logs = {}
        for bus_id, bus in self.buses.items():
            control_logs[bus_id] = [
                {
                    "time": log.time,
                    "cmd_speed": log.cmd_speed,
                    "dist_to_tls": log.dist_to_tls,
                    "tls_state": log.tls_state,
                    "road_speed_limit": log.road_speed_limit
                }
                for log in bus.control_history
            ]

        report = {
            'summary': {
                'simulation_duration': self.simulation_end_time - self.simulation_start_time,
                'total_buses': len(self.buses),
                'expected_headway': self.expected_headway
            },
            'headway': {
                'mean': headway_stats['mean'],
                'std': headway_stats['std'],
                'min': headway_stats['min'],
                'max': headway_stats['max'],
                'mean_absolute_deviation': headway_stats['mean_deviation']
            },
            'realtime_headway': self.get_realtime_headway_stats(),
            'stop_counts': self.get_stop_counts(),
            'planned_stop_counts': self.get_planned_stop_counts(),
            'unplanned_stop_counts': self.get_unplanned_stop_counts(),
            'speed': speed_stats,
            'traffic_light': tl_stats,
            'wait_times': self.get_wait_times(),
            'planned_stop_times': self.get_planned_stop_times(),
            'unplanned_stop_times': self.get_unplanned_stop_times(),
            'signal_wait_times': self.get_signal_wait_times(),
            'intersection_stop_counts': self.get_intersection_stop_counts(),
            'loop_counts': {bus_id: bus.loop_count for bus_id, bus in self.buses.items()},
            'detailed_headways': headway_stats['by_station'],
            'control_logs': control_logs,
            'stop_events': [
                {
                    "time": e.time,
                    "bus_id": e.bus_id,
                    "edge_id": e.edge_id,
                    "lane_id": e.lane_id,
                    "lane_pos": e.lane_pos,
                    "speed": e.speed,
                    "reason": e.reason,
                    "tls_id": e.tls_id,
                    "tls_state": e.tls_state,
                    "tls_dist": e.tls_dist,
                    "stop_id": e.stop_id,
                    "at_stop": e.at_stop,
                    "planned_stop_remaining": e.planned_stop_remaining,
                    "front_gap": e.front_gap,
                    "front_rel_speed": e.front_rel_speed,
                    "loop_count": e.loop_count,
                    "global_distance": e.global_distance,
                }
                for e in self.stop_events
            ],
            'stop_event_stats': self.get_stop_event_stats(),
        }
        
        return report
        
    def export_to_json(self, filepath: str):
        """导出报告到JSON文件"""
        report = self.generate_report()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[MetricsCollector] 报告已导出到 {filepath}")
        
    def get_speed_history(self, bus_id: str) -> List[tuple]:
        """获取公交车速度历史"""
        if bus_id in self.buses:
            return self.buses[bus_id].speed_history
        return []

    def update_trajectory(self, bus_id: str, global_dist: float, time: float):
        """更新车辆全局轨迹历史，并检测站点通过。"""
        last = self.last_seen.get(bus_id)
        if last is not None and self.station_positions and self.route_length > 1.0:
            prev_dist, prev_time = last
            if float(global_dist) > float(prev_dist):
                self._detect_station_crossings(
                    bus_id=bus_id,
                    prev_dist=float(prev_dist),
                    prev_time=float(prev_time),
                    curr_dist=float(global_dist),
                    curr_time=float(time),
                )
        self.last_seen[bus_id] = (float(global_dist), float(time))

        hist = self.trajectory_history[bus_id]
        if not hist or (global_dist > hist[-1][0] + 0.5):
            hist.append((float(global_dist), float(time)))
            # Keep last 20km
            if len(hist) > 0 and hist[-1][0] - hist[0][0] > 20000:
                 hist.pop(0)

    def _record_station_crossing(self, bus_id: str, station_id: str, time: float, dist: float):
        """记录车辆通过站点锚点（按全局距离）。"""
        self.station_passes[station_id].append((bus_id, float(time), float(dist)))
        if len(self.station_passes[station_id]) >= 2:
            prev_bus, prev_time, _ = self.station_passes[station_id][-2]
            if str(prev_bus) != str(bus_id):
                pair_key = f"{bus_id}->{prev_bus}"
                self.latest_station_headways[pair_key] = max(0.0, float(time) - float(prev_time))

    def _detect_station_crossings(
        self,
        bus_id: str,
        prev_dist: float,
        prev_time: float,
        curr_dist: float,
        curr_time: float,
    ):
        if curr_dist <= prev_dist:
            return
        loop_len = float(self.route_length)
        if loop_len <= 1.0:
            return
        for station_id, base_pos in self.station_positions.items():
            base = float(base_pos)
            k_min = math.floor((prev_dist - base) / loop_len) + 1
            k_max = math.floor((curr_dist - base) / loop_len)
            if k_max < k_min:
                continue
            if k_min < 0:
                k_min = 0
            for k in range(k_min, k_max + 1):
                target = base + k * loop_len
                if not (prev_dist < target <= curr_dist):
                    continue
                ratio = (target - prev_dist) / (curr_dist - prev_dist)
                t_pass = prev_time + ratio * (curr_time - prev_time)
                self._record_station_crossing(bus_id, station_id, t_pass, target)

    def get_latest_station_headway(self, rear_bus_id: str, front_bus_id: str) -> float:
        """返回最新站点 headway（rear->front），无则返回 -1."""
        key = f"{rear_bus_id}->{front_bus_id}"
        return float(self.latest_station_headways.get(key, -1.0))

    def calculate_spacetime_headway(self, rear_bus_id: str, front_bus_id: str, time: float, 
                                  rear_dist: float) -> float:
        """计算时空车头时距 H = T_now - T_front_pass(rear_dist)"""
        if float(rear_dist) < 0:
            return -1.0
        if front_bus_id not in self.trajectory_history:
            return -1.0
        
        hist = self.trajectory_history[front_bus_id]
        if not hist:
            return -1.0

        keys = [p[0] for p in hist]
        idx = bisect.bisect_left(keys, rear_dist)
        
        t_pass = -1.0
        if 0 < idx < len(hist):
             d1, t1 = hist[idx-1]
             d2, t2 = hist[idx]
             if d2 > d1:
                 ratio = (rear_dist - d1) / (d2 - d1)
                 t_pass = t1 + ratio * (t2 - t1)
        elif idx == len(hist) and len(hist) > 0:
             d_last, t_last = hist[-1]
             if abs(rear_dist - d_last) < 10.0:
                 t_pass = t_last
        elif idx == 0 and len(hist) > 0:
             d_first, t_first = hist[0]
             if abs(rear_dist - d_first) < 10.0:
                 t_pass = t_first

        if t_pass > 0:
            return max(0.0, time - t_pass)
        return -1.0

    def get_control_history(self, bus_id: str) -> List[ControlLog]:
        """获取控制历史"""
        if bus_id in self.buses:
            return self.buses[bus_id].control_history
        return []
        
    def print_summary(self):
        """打印详细的评价指标摘要"""
        headway_stats = self.calculate_headway_stats()
        rt_headway_stats = self.get_realtime_headway_stats()
        tl_stats = self.get_traffic_light_stats()
        stop_stats = self.get_stop_counts()
        planned_stops = self.get_planned_stop_counts()
        unplanned_stops = self.get_unplanned_stop_counts()
        intersection_stops = self.get_intersection_stop_counts()
        speed_stats = self.get_speed_stats()
        wait_times = self.get_wait_times()
        unplanned_wait_times = self.get_unplanned_stop_times()
        
        # Aggregate global metrics
        total_stops = sum(stop_stats.values())
        total_unplanned_stops = sum(unplanned_stops.values())
        total_intersection_stops = sum(intersection_stops.values())
        avg_speed_all = 0.0
        if speed_stats:
             avg_speed_all = sum(s['mean'] for s in speed_stats.values()) / len(speed_stats)

        print("\n" + "="*80)
        print(f"{'评价指标摘要 (METRIC SUMMARY)':^80}")
        print("="*80)
        
        # --- Headway Metrics ---
        print(f"{'车头时距指标 (HEADWAY)':<40} | {'数值 (VALUE)':<37}")
        print("-" * 80)
        print(f"{'站点车头时距均值 (Station Mean)':<40} | {headway_stats['mean']:7.2f} s")
        print(f"{'站点车头时距标准差 (Station Std)':<40} | {headway_stats['std']:7.2f} s")
        print(f"{'站点车头时距MAD (Station MAD)':<40} | {headway_stats.get('mean_absolute_deviation', 0):7.2f} s")
        print(f"{'站点车头时距范围 (Station Range)':<40} | {headway_stats['min']:7.2f} - {headway_stats['max']:.2f} s")
        print(f"{'实时车头时距均值 (Realtime Mean)':<40} | {rt_headway_stats['time_gap_mean']:7.2f} s")
        print(f"{'实时车头时距标准差 (Realtime Std)':<40} | {rt_headway_stats['time_gap_std']:7.2f} s")
        print(f"{'目标车头时距偏差 (Target Dev MAE)':<40} | {headway_stats['mean_deviation']:7.2f} s")
        
        # --- Traffic Light Metrics ---
        print("-" * 80)
        print(f"{'信号灯指标 (TRAFFIC LIGHT)':<40} | {'数值 (VALUE)':<37}")
        print("-" * 80)
        print(f"{'绿波通过率 (Green Wave Rate)':<40} | {tl_stats['green_wave_rate']*100:7.1f} %")
        print(f"{'绿灯通过率 (Pass on Green)':<40} | {tl_stats['pass_on_green_rate']*100:7.1f} %")
        print(f"{'信号灯通过总次数 (Total Passes)':<40} | {tl_stats['total_passes']:7d}")
        print(f"{'每次通过平均等待 (Avg Wait/Pass)':<40} | {tl_stats['avg_wait_time']:7.2f} s")
        print(f"{'总等待时间 (Total Wait Time)':<40} | {tl_stats['total_wait_time']:7.2f} s")
        
        # --- Stop & Delay Metrics ---
        print("-" * 80)
        print(f"{'停车与延误指标 (STOP & DELAY)':<40} | {'数值 (VALUE)':<37}")
        print("-" * 80)
        print(f"{'总停车次数 (Total Stops)':<40} | {total_stops:7d}")
        print(f"{'非计划停车次数 (Unplanned Stops)':<40} | {total_unplanned_stops:7d}")
        print(f"{'路口停车次数 (Intersection Stops)':<40} | {total_intersection_stops:7d}")
        print(f"{'平均非计划等待 (Avg Unplanned Wait)':<40} | {sum(unplanned_wait_times.values())/max(1, len(unplanned_wait_times)):7.2f} s")
        
        # --- Efficiency Metrics ---
        print("-" * 80)
        print(f"{'效率指标 (EFFICIENCY)':<40} | {'数值 (VALUE)':<37}")
        print("-" * 80)
        print(f"{'全局平均车速 (Avg Speed Global)':<40} | {avg_speed_all:7.2f} m/s ({(avg_speed_all*3.6):.1f} km/h)")
        for bus_id in sorted(self.buses.keys()):
             loops = self.buses[bus_id].loop_count
             print(f"{f'Completed Loops ({bus_id})':<40} | {loops:7d}")
             
        print("="*80 + "\n")
