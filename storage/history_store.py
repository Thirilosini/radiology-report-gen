import json
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4

AUDIT_COLUMNS = {
    "filename": "TEXT DEFAULT ''",
    "clinical_history": "TEXT DEFAULT ''",
    "ml_summary": "TEXT DEFAULT ''",
    "modality": "TEXT DEFAULT 'X-Ray'",
    "model_version": "TEXT DEFAULT 'uncalibrated-baseline'",
    "report_version": "INTEGER DEFAULT 1",
    "review_status": "TEXT DEFAULT 'Pending'",
    "reviewed_by": "TEXT DEFAULT ''",
    "reviewed_at": "TEXT DEFAULT ''",
}


def ensure_audit_columns(conn: sqlite3.Connection, table: str = "cases") -> None:
    existing = {
        row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for col, col_def in AUDIT_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")
    conn.commit()


def mark_case_reviewed(
    conn: sqlite3.Connection,
    case_id: str,
    reviewer: str,
    table: str = "cases",
    status: str = "Reviewed",
) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    conn.execute(
        f"""
        UPDATE {table}
        SET review_status = ?, reviewed_by = ?, reviewed_at = ?
        WHERE id = ?
        """,
        (status, reviewer, timestamp, case_id),
    )
    conn.commit()


class CaseHistoryStore:
    def __init__(self, db_path: str = "cases_history.db", table: str = "cases") -> None:
        self.db_path = db_path
        self.table = table
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    id TEXT PRIMARY KEY,
                    created_at TEXT,
                    filename TEXT DEFAULT '',
                    scan_name TEXT DEFAULT '',
                    clinical_history TEXT DEFAULT '',
                    ml_summary TEXT DEFAULT '',
                    report_text TEXT DEFAULT '',
                    modality TEXT DEFAULT 'X-Ray',
                    model_version TEXT DEFAULT 'uncalibrated-baseline',
                    report_version INTEGER DEFAULT 1,
                    review_status TEXT DEFAULT 'Pending',
                    reviewed_by TEXT DEFAULT '',
                    reviewed_at TEXT DEFAULT ''
                )
                """
            )
            ensure_audit_columns(conn, self.table)

    def save_case(
        self,
        filename: str = "",
        modality: str = "X-Ray",
        clinical_history: str = "",
        ml_summary: object = "",
        report_text: str = "",
        case_id: str | None = None,
        scan_name: str | None = None,
        model_version: str = "uncalibrated-baseline",
        report_version: int = 1,
        review_status: str = "Pending",
    ) -> str:
        cid = case_id or str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        resolved_scan = scan_name if scan_name is not None else filename
        ml_text = (
            json.dumps(ml_summary, default=str, ensure_ascii=False)
            if isinstance(ml_summary, (dict, list, tuple, set))
            else str(ml_summary or "")
        )
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {self.table} (
                    id, created_at, filename, scan_name, clinical_history,
                    ml_summary, report_text, modality, model_version,
                    report_version, review_status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    filename = excluded.filename,
                    scan_name = excluded.scan_name,
                    clinical_history = excluded.clinical_history,
                    ml_summary = excluded.ml_summary,
                    report_text = excluded.report_text,
                    modality = excluded.modality,
                    model_version = excluded.model_version,
                    report_version = excluded.report_version
                """,
                (
                    cid,
                    created_at,
                    filename,
                    resolved_scan,
                    clinical_history,
                    ml_text,
                    report_text,
                    modality,
                    model_version,
                    report_version,
                    review_status,
                ),
            )
            conn.commit()
        return cid

    def list_cases(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM {self.table} ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_reviewed(
        self, case_id: str, reviewer: str, status: str = "Reviewed"
    ) -> None:
        with self._connect() as conn:
            mark_case_reviewed(conn, case_id, reviewer, self.table, status)