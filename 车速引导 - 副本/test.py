import json
import time
from datetime import datetime
from kafka import KafkaConsumer, KafkaProducer

# Kafka 服务器配置 [cite: 530]
KAFKA_BOOTSTRAP_SERVERS = '1.202.169.148:19092'

class IVCPS_Linker:
    def __init__(self):
        # 1. 每次启动生成唯一的文件名（例如：data_20260128_160530.jsonl）
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.filename = f"ivcps_log_{timestamp_str}.jsonl"
        print(f"系统启动。本次运行数据将实时保存至: {self.filename}")

        # 初始化生产者：用于发送信号微调指令 [cite: 561, 563]
        self.producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        
        # 初始化消费者：订阅车流和信号机数据 [cite: 536, 546]
        self.consumer = KafkaConsumer(
            'gq_participants_data', 
            'gq_signal_realtime_status',
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            auto_offset_reset='latest',
            value_deserializer=lambda m: json.loads(m.decode('utf-8'))
        )

    def _write_to_log(self, topic, data):
        """内部函数：将单条消息存入 jsonl 文件"""
        log_entry = {
            "local_save_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f'),
            "topic": topic,
            "data": data
        }
        with open(self.filename, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')

    def get_latest_data(self):
        """
        获取数据并自动存盘
        """
        for message in self.consumer:
            topic = message.topic
            data = message.value
            
            # 2. 核心逻辑：无论是什么数据，先存入 jsonl 文件
            self._write_to_log(topic, data)
            
            if topic == 'gq_participants_data':
                # 包含 id, longitude, latitude, speed 等车辆信息 [cite: 542]
                print(f"已记录车辆轨迹 [ID: {data.get('id')}]")
                return topic, data
            
            elif topic == 'gq_signal_realtime_status':
                # 包含 trafficSignalId, greenRemainTime 等信号状态 [cite: 548]
                print(f"已记录信号状态 [路口: {data.get('trafficSignalId')}]")
                return topic, data

    def send_signal_control(self, intersection_id, traffic_light_id, control_time):
        """
        发送并记录控制指令 [cite: 559, 563]
        """
        payload = {
            "timestamp": int(time.time() * 1000), # 协议要求的13位毫秒时间戳 [cite: 563]
            "msgCnt": int(time.time()),           # 消息编号 [cite: 563]
            "intersectionId": str(intersection_id), # 路口id [cite: 563]
            "trafficLightId": int(traffic_light_id), # 相位ID [cite: 563]
            "controlTime": int(control_time)         # 调整时长 (秒) [cite: 563]
        }
        
        # 记录已发出的控制指令
        self._write_to_log('sent_control_commands', payload)
        
        # 通过 Kafka 下发至信号机 [cite: 561]
        self.producer.send('gq_signal_control_data', value=payload)
        self.producer.flush()
        print(f"指令已下发并存档: 调整路口 {intersection_id} 时长 {control_time}s")

# --- 使用示例 ---
if __name__ == "__main__":
    linker = IVCPS_Linker()
    
    # 示例运行逻辑：循环监听并存盘
    print("开始实时数据采集，按 Ctrl+C 停止...")
    
    try:
        while True:
            # 每次循环都会自动把新拿到的数据写入文件
            linker.get_latest_data()

            send_signal_control(self, intersection_id, traffic_light_id, control_time)
    except KeyboardInterrupt:
        print(f"采集停止。请查看文件: {linker.filename}")