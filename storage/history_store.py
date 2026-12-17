import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class CaseHistoryStore:
    def __init__(self, db_path: str = "cases_history.db"):
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    clinical_history TEXT,
                    ml_summary_json TEXT,
                    report_text TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_case(self, filename: str, modality: str, clinical_history: str, ml_summary: dict | None, report_text: str):
        now_iso = datetime.now(timezone.utc).isoformat()
        ml_json = json.dumps(ml_summary or {})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cases (created_at, filename, modality, clinical_history, ml_summary_json, report_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now_iso, filename, modality, clinical_history or "", ml_json, report_text),
            )
            conn.commit()

    def list_cases(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, filename, modality, clinical_history, ml_summary_json, report_text
                FROM cases
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        results = []
        for r in rows:
            results.append(
                {
                    "id": r[0],
                    "created_at": r[1],
                    "filename": r[2],
                    "modality": r[3],
                    "clinical_history": r[4],
                    "ml_summary": json.loads(r[5] or "{}"),
                    "report_text": r[6],
                }
            )
        return results
