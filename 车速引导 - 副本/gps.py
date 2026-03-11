import math
import json
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

@dataclass
class TrajectoryPoint:
    latitude: float
    longitude: float
    distance_to_stopline: float
    traffic_light_id: str
    global_distance: float = 0.0


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    # Earth radius in meters
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c

def load_reference_trajectory(file_path: str) -> List[TrajectoryPoint]:
    """
    Loads reference trajectory from JSONL file and computes global distance.
    File format: {"time": t, "longitude": lon, "latitude": lat, "traffic_light_id": id, "distance_to_traffic_light": d}
    """
    points = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                data = json.loads(line)
                points.append(TrajectoryPoint(
                    latitude=float(data.get('latitude') or 0.0),
                    longitude=float(data.get('longitude') or 0.0),
                    distance_to_stopline=float(data.get('distance_to_traffic_light') or 0.0),
                    traffic_light_id=str(data.get('traffic_light_id', ''))
                ))
    except Exception as e:
        print(f"Error loading trajectory file {file_path}: {e}")
        return []

    # Calculate cumulative global distance
    if points:
        points[0].global_distance = 0.0
        for i in range(1, len(points)):
            # Euclidean approximation for local distance (sufficient for relative ordering)
            # 1 degree lat approx 111km, 1 degree lon approx 111km * cos(lat)
            lat1, lon1 = points[i-1].latitude, points[i-1].longitude
            lat2, lon2 = points[i].latitude, points[i].longitude
            
            # Simple conversion to meters
            R = 6371000 # Earth radius
            dLat = math.radians(lat2 - lat1)
            dLon = math.radians(lon2 - lon1)
            a = math.sin(dLat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dLon/2)**2
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
            dist = R * c
            
            points[i].global_distance = points[i-1].global_distance + dist
            
    return points

def match_gps_to_trajectory(
    lat: float,
    lon: float,
    reference_trajectory: List[TrajectoryPoint],
    max_distance_m: Optional[float] = None,
) -> Optional[Tuple[float, float, str]]:
    """
    Matches a GPS point to the nearest point on the reference trajectory.
    Returns: (distance_to_stopline, global_distance, traffic_light_id)
    """
    if not reference_trajectory:
        return None

    # Find closest point (meters)
    min_dist_m = float("inf")
    closest_point = None

    for pt in reference_trajectory:
        d_m = _haversine_m(lat, lon, pt.latitude, pt.longitude)
        if d_m < min_dist_m:
            min_dist_m = d_m
            closest_point = pt
            
    if closest_point:
        if max_distance_m is not None and min_dist_m > float(max_distance_m):
            return None
        return (
            closest_point.distance_to_stopline,
            closest_point.global_distance,
            closest_point.traffic_light_id
        )
    return None


def calculate_spacetime_headway(
    rear_lat: float,
    rear_lon: float,
    t_now: float,
    front_history: List[Tuple[float, float, float]],
    max_distance_m: float = 3.0,
) -> Tuple[Optional[float], List[Tuple[float, float, float]]]:
    """
    计算后车相对于前车的时空车头时距，并清理前车过期轨迹。
    
    参数:
    - rear_lat, rear_lon: 后车当前的纬度、经度。
    - t_now: 当前系统时间（秒）。
    - front_history: 前车的历史轨迹列表，格式为 [(lat, lon, timestamp), ...]。
    
    返回:
    - headway: 计算出的车头时距（秒）。如果前车无轨迹则返回 None。
    - updated_history: 清理掉过时点后的前车轨迹列表。
    """
    if not front_history:
        return None, front_history

    # 1. 在前车轨迹中寻找距离后车当前经纬度最近的点（米）
    min_dist_m = float('inf')
    closest_idx = 0
    
    for i, (lat, lon, _) in enumerate(front_history):
        dist_m = _haversine_m(rear_lat, rear_lon, lat, lon)
        if dist_m < min_dist_m:
            min_dist_m = dist_m
            closest_idx = i

    # 1.5 超过最大距离阈值，认为无效
    if min_dist_m > float(max_distance_m):
        return None, front_history

    # 2. 获取前车经过该点的时间戳，计算时间差
    t_pass_front = front_history[closest_idx][2]
    headway = t_now - t_pass_front

    # 3. 【核心清理逻辑】
    # 删除前车在最近点之前的轨迹（因为后车已经跑过了这些地方）。
    # 这解决了环形线路里程累加误差问题，并防止内存无限增长。
    updated_history = front_history[closest_idx:]

    return max(0.0, headway), updated_history
