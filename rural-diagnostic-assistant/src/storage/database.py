import sqlite3
import json
from datetime import datetime
from pathlib import Path

from src.config import DATABASE_CONFIG


class LocalDatabase:
    def __init__(self, db_path: str = None):
        self.db_path = Path(db_path or DATABASE_CONFIG["path"])
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS patients (
                    id TEXT PRIMARY KEY,
                    name TEXT,
                    age INTEGER,
                    location TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS scans (
                    id TEXT PRIMARY KEY,
                    patient_id TEXT REFERENCES patients(id),
                    image_hash TEXT,
                    specimen_type TEXT,
                    raw_result TEXT,
                    triage TEXT,
                    inference_time_ms REAL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    synced INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS sync_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id TEXT,
                    status TEXT,
                    attempted_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_scans_triage ON scans(triage);
                CREATE INDEX IF NOT EXISTS idx_scans_synced ON scans(synced);
            """)

    def save_scan(self, patient_id: str, scan_id: str, image_hash: str,
                  specimen_type: str, result: dict) -> str:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO scans VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (scan_id, patient_id, image_hash, specimen_type,
                 json.dumps(result), result.get("triage", "normal"),
                 result.get("inference_time_ms", 0),
                 datetime.now().isoformat()),
            )
        return scan_id

    def get_recent_scans(self, limit: int = 20) -> list[dict]:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM scans ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_unsynced_scans(self) -> list[dict]:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM scans WHERE synced = 0").fetchall()
            return [dict(r) for r in rows]

    def mark_synced(self, scan_id: str):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("UPDATE scans SET synced = 1 WHERE id = ?", (scan_id,))
            conn.execute("INSERT INTO sync_log (scan_id, status) VALUES (?, ?)", (scan_id, "synced"))

    def get_triage_counts(self) -> dict:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT triage, COUNT(*) as count FROM scans GROUP BY triage"
            ).fetchall()
            return {r["triage"]: r["count"] for r in rows}
