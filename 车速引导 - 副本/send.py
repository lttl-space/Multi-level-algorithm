import json
import time
from kafka import KafkaProducer

# 共享的 Kafka 服务器配置
KAFKA_BOOTSTRAP_SERVERS = '1.202.169.148:19092'

class CommandSender:
    def __init__(self):
        """初始化独立的 Kafka 生产者"""
        self.msg_cnt = 0  # 初始化消息编号计数器
        try:
            self.producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                # 序列化配置：将字典转为 JSON 字符串再转为 UTF-8 字节流
                value_serializer=lambda v: json.dumps(v).encode('utf-8')
            )
            print(f"✅ 成功连接至 Kafka 服务器: {KAFKA_BOOTSTRAP_SERVERS}")
        except Exception as e:
            print(f"❌ 连接 Kafka 服务器失败: {e}")
            self.producer = None

    def send_vehicle_plans(self, vehicles_data):
        """
        功能1：发送车辆控制策略 (带数据校验)
        topic: vehicle_control_plans
        
        :param vehicles_data: list, 包含各车辆控制参数的字典列表
        """
        if not self.producer: 
            print("⚠️ 生产者未初始化，无法发送车辆控制策略。")
            return

        # ---------------- 1. 数据安全校验 ----------------
        if not isinstance(vehicles_data, list) or len(vehicles_data) == 0:
            print("⚠️ [校验拦截] 车辆策略下发失败：数据必须是非空列表")
            return

        required_keys = {"veh_id", "Acc_time", "target_speed", "extra_dwell_cmd"}
        
        for idx, vehicle in enumerate(vehicles_data):
            # 1.1 校验是否缺失关键字段
            missing_keys = required_keys - vehicle.keys()
            if missing_keys:
                print(f"⚠️ [校验拦截] 车辆策略下发失败：第 {idx+1} 辆车数据缺失字段 {missing_keys}")
                return
            
            # 1.2 业务逻辑校验：目标速度不能为负数，且不能超过限速 (假设最高 20 m/s，约 72 km/h)
            speed = vehicle.get("target_speed")
            if not (0 <= speed <= 20):
                print(f"⚠️ [校验拦截] 车辆策略下发失败：车辆 {vehicle.get('veh_id')} 速度异常 ({speed} m/s)，不在 0~20 范围内")
                return
            
            # 1.3 业务逻辑校验：加减速时间不能为负
            acc_time = vehicle.get("Acc_time")
            if acc_time < 0:
                print(f"⚠️ [校验拦截] 车辆策略下发失败：车辆 {vehicle.get('veh_id')} Acc_time ({acc_time}) 不能为负")
                return
        # -------------------------------------------------

        # Kafka topic 已经标识消息类型，消息体本身只保留协议 data 字段。
        payload = {
            "timestamp": time.time() * 1000.0,  # 毫秒级时间戳，尽量贴近输入协议
            "per_vehicle": vehicles_data
        }

        try:
            future = self.producer.send('vehicle_control_plans', value=payload)
            self.producer.flush() 
            record_metadata = future.get(timeout=10)
            print(f"🚗 [车辆策略] 发送成功！包含 {len(vehicles_data)} 辆车 | Offset: {record_metadata.offset}")
        except Exception as e:
            print(f"❌ [车辆策略] 发送失败: {e}")

    def send_signal_control(self, intersection_id, traffic_light_id, control_time):
        """
        功能2：发送信号灯控制策略 (带数据校验)
        topic: gq_signal_control_data
        
        :param intersection_id: str, 路口id (如: 'c1', 'c2')
        :param traffic_light_id: int, 相位ID
        :param control_time: int, 控制时长(秒)。正为延长，负为缩短
        """
        if not self.producer: 
            print("⚠️ 生产者未初始化，无法发送信号控制策略。")
            return

        # ---------------- 2. 数据安全校验 ----------------
        # 2.1 校验路口 ID 是否在合法列表内
        valid_intersections = ['c1', 'c2', 'c3', 'c4']
        if intersection_id not in valid_intersections:
            print(f"⚠️ [校验拦截] 信号灯控制下发失败：未知的路口ID '{intersection_id}'，合法值为 {valid_intersections}")
            return
        
        # 2.2 校验调整时间是否在安全阈值内 (例如：限制单次调整幅度在 -60秒 到 60秒 之间)
        if not (-60 <= control_time <= 60):
            print(f"⚠️ [校验拦截] 信号灯控制下发失败：调整时间 {control_time}s 超出安全范围 (-60 ~ 60)")
            return
        
        # 2.3 校验相位 ID 是否合理 (假设相位一般是 1~8)
        if not (1 <= traffic_light_id <= 8):
            print(f"⚠️ [校验拦截] 信号灯控制下发失败：异常的相位ID '{traffic_light_id}'")
            return
        # -------------------------------------------------

        self.msg_cnt += 1  # 每次调用消息编号自增

        # 严格按照协议要求构建字段与类型
        payload = {
            "timestamp": int(time.time() * 1000),  # 13位毫秒级时间戳整型
            "msgCnt": int(self.msg_cnt),           # 消息编号递增
            "intersectionId": str(intersection_id),# 路口id
            "trafficLightId": int(traffic_light_id),# 相位ID
            "controlTime": int(control_time)       # 控制时长(秒)
        }

        try:
            future = self.producer.send('gq_signal_control_data', value=payload)
            self.producer.flush() 
            record_metadata = future.get(timeout=10)
            print(f"🚦 [信号灯策略] 发送成功！路口: {intersection_id}, 相位: {traffic_light_id}, 时长: {control_time}s | Offset: {record_metadata.offset}")
        except Exception as e:
            print(f"❌ [信号灯策略] 发送失败: {e}")

    def close(self):
        """关闭生产者连接"""
        if self.producer:
            self.producer.close()
            print("🔒 Kafka 生产者连接已安全关闭。")


# =====================================================================
# 测试用例 (可直接运行本文件查看效果)
# =====================================================================
if __name__ == "__main__":
    sender = CommandSender()

    print("\n--- 测试 1：正常的信号灯下发 ---")
    sender.send_signal_control("c1", 2, 15)  # 正常数据

    print("\n--- 测试 2：触发拦截的信号灯下发 ---")
    sender.send_signal_control("c5", 2, 15)  # 错误路口ID
    sender.send_signal_control("c2", 9, 15)  # 错误相位ID
    sender.send_signal_control("c2", 2, 90)  # 超出时长限制

    print("\n--- 测试 3：正常的车辆策略下发 ---")
    valid_vehicles = [
        {"veh_id": "BUS_001", "Acc_time": 1.0, "target_speed": 8.5, "extra_dwell_cmd": 5.0},
        {"veh_id": "BUS_002", "Acc_time": 1.0, "target_speed": 7.2, "extra_dwell_cmd": 0.0}
    ]
    sender.send_vehicle_plans(valid_vehicles)

    print("\n--- 测试 4：触发拦截的车辆策略下发 ---")
    invalid_vehicles_1 = [{"veh_id": "BUS_003", "Acc_time": 1.0, "target_speed": 25.0, "extra_dwell_cmd": 0.0}] # 超速
    sender.send_vehicle_plans(invalid_vehicles_1)
    
    invalid_vehicles_2 = [{"veh_id": "BUS_004", "target_speed": 10.0}] # 缺字段
    sender.send_vehicle_plans(invalid_vehicles_2)

    print("\n--- 结束 ---")
    sender.close()
