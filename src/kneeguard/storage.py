from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from werkzeug.security import check_password_hash, generate_password_hash


class LocalStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_schema(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    score REAL,
                    payload_json TEXT NOT NULL,
                    silhouette_path TEXT
                );
                """
            )

    def create_user(self, username: str, password: str) -> bool:
        username = username.strip().lower()
        if len(username) < 3 or len(password) < 8:
            return False
        try:
            with self._lock, self._connect() as db:
                db.execute(
                    "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
                    (
                        username,
                        generate_password_hash(password),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def authenticate(self, username: str, password: str) -> bool:
        with self._connect() as db:
            row = db.execute(
                "SELECT password_hash FROM users WHERE username = ?",
                (username.strip().lower(),),
            ).fetchone()
        return bool(row and check_password_hash(row["password_hash"], password))

    def add_event(self, payload: dict, silhouette_path: Optional[str] = None) -> int:
        created = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as db:
            cursor = db.execute(
                """
                INSERT INTO events(event_type, created_at, score, payload_json, silhouette_path)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    payload.get("event", "fall_detected"),
                    created,
                    float(payload.get("score", 0.0)),
                    json.dumps(payload, separators=(",", ":")),
                    silhouette_path,
                ),
            )
            return int(cursor.lastrowid)

    def recent_events(self, limit: int = 50) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, event_type, created_at, score, payload_json, silhouette_path "
                "FROM events ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "event_type": row["event_type"],
                "created_at": row["created_at"],
                "score": row["score"],
                "payload": json.loads(row["payload_json"]),
                "silhouette_path": row["silhouette_path"],
            }
            for row in rows
        ]

    def purge_old_events(self, retention_days: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
        with self._lock, self._connect() as db:
            cursor = db.execute("DELETE FROM events WHERE created_at < ?", (cutoff,))
            return cursor.rowcount
