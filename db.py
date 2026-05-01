import sqlite3
import json
from datetime import datetime
from typing import List, Optional, Dict, Any


class DatabaseManager:
    def __init__(self, db_path: str = "network_configs.db"):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS network_configs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                layers TEXT NOT NULL,
                input_shape TEXT NOT NULL
            )
        ''')
        conn.commit()
        conn.close()
    
    def _get_connection(self):
        return sqlite3.connect(self.db_path)
    
    def save_config(self, name: str, layers: List[Dict[str, Any]], input_shape: Dict[str, Any]) -> int:
        now = datetime.now().isoformat()
        layers_json = json.dumps(layers)
        input_shape_json = json.dumps(input_shape)
        
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO network_configs (name, created_at, updated_at, layers, input_shape)
            VALUES (?, ?, ?, ?, ?)
        ''', (name, now, now, layers_json, input_shape_json))
        config_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return config_id
    
    def update_config(self, config_id: int, name: str, layers: List[Dict[str, Any]], input_shape: Dict[str, Any]) -> bool:
        now = datetime.now().isoformat()
        layers_json = json.dumps(layers)
        input_shape_json = json.dumps(input_shape)
        
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE network_configs
            SET name = ?, updated_at = ?, layers = ?, input_shape = ?
            WHERE id = ?
        ''', (name, now, layers_json, input_shape_json, config_id))
        rows_affected = cursor.rowcount
        conn.commit()
        conn.close()
        return rows_affected > 0
    
    def get_config(self, config_id: int) -> Optional[Dict[str, Any]]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, name, created_at, updated_at, layers, input_shape
            FROM network_configs
            WHERE id = ?
        ''', (config_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return {
                'id': row[0],
                'name': row[1],
                'created_at': row[2],
                'updated_at': row[3],
                'layers': json.loads(row[4]),
                'input_shape': json.loads(row[5])
            }
        return None
    
    def get_all_configs(self) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, name, created_at, updated_at, layers, input_shape
            FROM network_configs
            ORDER BY updated_at DESC
        ''')
        rows = cursor.fetchall()
        conn.close()
        
        configs = []
        for row in rows:
            configs.append({
                'id': row[0],
                'name': row[1],
                'created_at': row[2],
                'updated_at': row[3],
                'layers': json.loads(row[4]),
                'input_shape': json.loads(row[5])
            })
        return configs
    
    def delete_config(self, config_id: int) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            DELETE FROM network_configs
            WHERE id = ?
        ''', (config_id,))
        rows_affected = cursor.rowcount
        conn.commit()
        conn.close()
        return rows_affected > 0
