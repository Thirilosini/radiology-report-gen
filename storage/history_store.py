import sqlite3
from datetime import datetime, timezone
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
                    scan_name TEXT,
                    report_text TEXT,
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
        case_id: str,
        scan_name: str,
        report_text: str,
        modality: str = "X-Ray",
        model_version: str = "uncalibrated-baseline",
        report_version: int = 1,
        review_status: str = "Pending",
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {self.table} (
                    id, created_at, scan_name, report_text,
                    modality, model_version, report_version, review_status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    scan_name = excluded.scan_name,
                    report_text = excluded.report_text,
                    modality = excluded.modality,
                    model_version = excluded.model_version,
                    report_version = excluded.report_version
                """,
                (
                    case_id,
                    created_at,
                    scan_name,
                    report_text,
                    modality,
                    model_version,
                    report_version,
                    review_status,
                ),
            )
            conn.commit()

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