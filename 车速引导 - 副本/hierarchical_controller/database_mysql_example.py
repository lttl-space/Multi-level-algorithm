import json
import time
from datetime import datetime
from typing import Any, Optional

try:
    import mysql.connector
    from mysql.connector import Error
except ImportError:
    raise ImportError("mysql-connector-python is required. Run: pip install mysql-connector-python")

class DatabaseRecorderMySQL:
    """
    Records Kafka messages and control commands to a MySQL database.
    
    Schema (Auto-created):
        kafka_logs table:
            id: INT AUTO_INCREMENT PRIMARY KEY
            timestamp: DOUBLE
            topic: VARCHAR(255)
            data: LONGTEXT
            local_time: VARCHAR(64)
    """

    def __init__(self, host: str, user: str, password: str, database: str = "custom_bus_algo"):
        """
        Initialize the database connection.
        """
        self.config = {
            'host': host,
            'user': user,
            'password': password,
            # 'database': database  <-- We might need to create DB first
        }
        self.target_db = database
        self.conn = None
        self._connect_and_init()

    def _connect_and_init(self):
        try:
            # 1. Connect without DB to create it if needed
            msg_conn = mysql.connector.connect(**self.config)
            cursor = msg_conn.cursor()
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.target_db}")
            msg_conn.close()

            # 2. Connect to the specific DB
            self.config['database'] = self.target_db
            self.conn = mysql.connector.connect(**self.config)
            self._create_table()
            print(f"[DatabaseMySQL] Connected to {self.target_db}")
        except Error as e:
            print(f"[DatabaseMySQL] Connection failed: {e}")

    def _create_table(self):
        if not self.conn: return
        cursor = self.conn.cursor()
        create_stmt = '''
            CREATE TABLE IF NOT EXISTS kafka_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp DOUBLE,
                topic VARCHAR(255),
                data LONGTEXT,
                local_time VARCHAR(64)
            )
        '''
        cursor.execute(create_stmt)
        self.conn.commit()

    def record(self, topic: str, data: Any, timestamp: Optional[float] = None):
        if not self.conn: return
        
        if timestamp is None:
            timestamp = time.time()
        
        local_time = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')
        
        if not isinstance(data, str):
            try:
                data_str = json.dumps(data, ensure_ascii=False)
            except Exception:
                data_str = str(data)
        else:
            data_str = data

        cursor = self.conn.cursor()
        try:
            sql = "INSERT INTO kafka_logs (timestamp, topic, data, local_time) VALUES (%s, %s, %s, %s)"
            cursor.execute(sql, (timestamp, topic, data_str, local_time))
            self.conn.commit()
        except Error as e:
            print(f"[DatabaseMySQL] Insert failed: {e}")
            # Optional: Automatic reconnect logic could go here

    def close(self):
        if self.conn and self.conn.is_connected():
            self.conn.close()
