import sqlite3
import os
from datetime import datetime

class DBManager:
    def __init__(self, db_path="knowledge/baby_ia.db"):
        self.db_path = db_path
        # Ensure knowledge dir exists
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.init_db()

    def init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Table for learned objects
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS objects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT UNIQUE,
                created_at DATETIME,
                image_count INTEGER DEFAULT 0
            )
        ''')
        
        # Table for learning events (logs)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS learning_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                object_label TEXT,
                shot_index INTEGER,
                timestamp DATETIME,
                total_examples_after INTEGER
            )
        ''')
        
        conn.commit()
        conn.close()

    def register_object(self, label):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR IGNORE INTO objects (label, created_at)
                VALUES (?, ?)
            ''', (label, datetime.now()))
            conn.commit()
        finally:
            conn.close()

    def get_all_objects(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        try:
            cursor.execute('SELECT * FROM objects ORDER BY created_at DESC')
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def delete_object(self, label):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute('DELETE FROM objects WHERE label = ?', (label,))
            cursor.execute('DELETE FROM learning_events WHERE object_label = ?', (label,))
            conn.commit()
        finally:
            conn.close()

    def log_learning_event(self, label, shot_index, total_examples):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            # Add event
            cursor.execute('''
                INSERT INTO learning_events (object_label, shot_index, timestamp, total_examples_after)
                VALUES (?, ?, ?, ?)
            ''', (label, shot_index, datetime.now(), total_examples))
            
            # Update object count
            cursor.execute('''
                UPDATE objects SET image_count = image_count + 1 WHERE label = ?
            ''', (label,))
            
            conn.commit()
        finally:
            conn.close()

    def get_stats(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute('SELECT COUNT(*) FROM objects')
            total_objects = cursor.fetchone()[0]
            
            cursor.execute('SELECT MAX(timestamp) FROM learning_events')
            last_training = cursor.fetchone()[0]
            
            return {
                "total_objects": total_objects,
                "last_training": last_training
            }
        finally:
            conn.close()
