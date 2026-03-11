import sqlite3
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional

class DatabaseRecorder:
    """
    Records Kafka messages and control commands to a SQLite database.
    
    Schema:
        kafka_logs table:
            id: Auto-increment primary key
            timestamp: Unix timestamp (float) of the event
            topic: Kafka topic name
            data: JSON stringified data
            local_time: Readable local time string
    """

    def __init__(self, db_path: str):
        """
        Initialize the database connection and create tables if they don't exist.
        
        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = db_path
        self._ensure_dir()
        self.conn = sqlite3.connect(self.db_path)
        self._create_table()

    def _ensure_dir(self):
        directory = os.path.dirname(self.db_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

    def _create_table(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS kafka_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                topic TEXT,
                data TEXT,
                local_time TEXT
            )
        ''')
        self.conn.commit()

    def record(self, topic: str, data: Any, timestamp: Optional[float] = None):
        """
        Insert a record into the database.
        
        Args:
            topic: The topic name (or source) of the data.
            data: The data payload (will be converted to JSON string).
            timestamp: Optional timestamp. If None, uses current time.
        """
        if timestamp is None:
            timestamp = time.time()
        
        local_time = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')
        
        # Ensure data is a JSON string
        if not isinstance(data, str):
            try:
                data_str = json.dumps(data, ensure_ascii=False)
            except Exception:
                data_str = str(data)
        else:
            data_str = data

        cursor = self.conn.cursor()
        try:
            cursor.execute('''
                INSERT INTO kafka_logs (timestamp, topic, data, local_time)
                VALUES (?, ?, ?, ?)
            ''', (timestamp, topic, data_str, local_time))
            self.conn.commit()
        except Exception as e:
            print(f"[DatabaseRecorder] Error inserting record: {e}")

    def close(self):
        """Close the database connection."""
        if self.conn:
            self.conn.close()
