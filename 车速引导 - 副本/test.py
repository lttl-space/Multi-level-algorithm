import json
from kafka import KafkaConsumer, KafkaProducer

# 基础配置信息 [cite: 530]
KAFKA_BOOTSTRAP_SERVERS = '1.202.169.148:19092'

class IVCPS_Linker:
    def __init__(self):
        # 初始化生产者：用于“给”指令 
        self.producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        
        # 初始化消费者：用于“获取”数据 [cite: 536, 546]
        # 订阅车辆轨迹和信号灯实时状态两个主题
        self.consumer = KafkaConsumer(
            'gq_participants_data', 
            'gq_signal_realtime_status',
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            auto_offset_reset='latest',
            value_deserializer=lambda m: json.loads(m.decode('utf-8'))
        )

    def get_latest_data(self):
        """
        获取（监听）来自 IP 的最新数据
        """
        print("正在实时获取数据...")
        for message in self.consumer:
            topic = message.topic
            data = message.value
            
            if topic == 'gq_participants_data':
                # 处理车辆轨迹数据 [cite: 538, 542]
                print(f"收到车辆数据: {data.get('participantTrajectories')}")
                return topic, data
            
            elif topic == 'gq_signal_realtime_status':
                # 处理信号灯状态数据 [cite: 548]
                print(f"收到信号灯状态: {data.get('trafficSignalId')} 绿灯剩余: {data.get('greenRemainTime')}s")
                return topic, data

    def send_signal_control(self, intersection_id, traffic_light_id, control_time):
        """
        给（发送）控制指令到 IP 
        :param intersection_id: 路口ID (如 'c1')
        :param traffic_light_id: 相位ID
        :param control_time: 调整时长（正为延长，负为缩短）
        """
        payload = {
            "timestamp": 1700000000000, # 需根据实际情况生成当前毫秒时间戳 
            "msgCnt": 1,
            "intersectionId": str(intersection_id),
            "trafficLightId": int(traffic_light_id),
            "controlTime": int(control_time)
        }
        
        # 发送到控制协议对应的 topic 
        self.producer.send('gq_signal_control_data', value=payload)
        self.producer.flush()
        print(f"控制指令已下发至路口 {intersection_id}, 调整时长: {control_time}s")

# --- 使用示例 ---
if __name__ == "__main__":
    linker = IVCPS_Linker()
    
    # 示例 1: 获取一次数据
    topic, current_data = linker.get_latest_data()
    
    # 示例 2: 发送一次信号灯控制指令（延长5秒） 
    linker.send_signal_control(intersection_id='c1', traffic_light_id=1, control_time=5)