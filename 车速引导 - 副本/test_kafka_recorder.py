import argparse
import json
import time
import sys
from datetime import datetime

try:
    from kafka import KafkaConsumer
except ImportError:
    print("Error: kafka-python is not installed. Please install it using: pip install kafka-python")
    sys.exit(1)

def _init_log_path(path=None):
    if path:
        return str(path)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"test_data_log_{timestamp_str}.jsonl"
    return filename

def _write_to_log(path, topic, data):
    log_entry = {
        "local_save_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
        "topic": topic,
        "data": data,
    }
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"Error writing to log: {e}")

def main():
    parser = argparse.ArgumentParser(description="Test Kafka Data Storage (Standalone)")
    parser.add_argument("--bootstrap", default="1.202.169.148:19092", help="Kafka bootstrap servers")
    parser.add_argument("--topic-participants", default="gq_participants_data", help="Topic for vehicle data")
    parser.add_argument("--topic-signal", default="gq_signal_realtime_status", help="Topic for signal data")
    parser.add_argument("--group-id", default="test_recorder_group", help="Kafka consumer group id")
    parser.add_argument("--timeout", type=int, default=60, help="Stop after N seconds (0 to run forever)")
    
    args = parser.parse_args()

    print(f"Connecting to Kafka at: {args.bootstrap}")
    print(f"Subscribing to topics: {args.topic_participants}, {args.topic_signal}")
    
    try:
        consumer = KafkaConsumer(
            args.topic_participants, 
            args.topic_signal,
            bootstrap_servers=args.bootstrap,
            auto_offset_reset="latest",
            group_id=args.group_id,
            value_deserializer=lambda m: json.loads(m.decode("utf-8"))
        )
    except Exception as e:
        print(f"Failed to connect to Kafka: {e}")
        return

    log_path = _init_log_path()
    print(f"\nSUCCESS: Connected to Kafka.")
    print(f"Data recording started. Log file: {log_path}")
    print(f"Waiting for messages... (Press Ctrl+C to stop manually)")
    
    start_time = time.time()
    msg_count = 0
    
    try:
        while True:
            # Check timeout
            if args.timeout > 0 and (time.time() - start_time) > args.timeout:
                print(f"\nTimeout of {args.timeout}s reached. Stopping.")
                break
                
            # Poll for messages (non-blockingish)
            records = consumer.poll(timeout_ms=1000)
            
            for _tp, msgs in records.items():
                for msg in msgs:
                    _write_to_log(log_path, msg.topic, msg.value)
                    msg_count += 1
                    
                    # Print brief status every 10 messages or for different topics
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"[{timestamp}] Saved msg from [{msg.topic}] | Total saved: {msg_count}")

            if msg_count > 0 and msg_count % 100 == 0:
                 print(f"--> Flushed {msg_count} messages so far...")

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        consumer.close()
        print(f"\nProcess finished. Total messages saved: {msg_count}")
        print(f"Full log available at: {log_path}")

if __name__ == "__main__":
    main()
