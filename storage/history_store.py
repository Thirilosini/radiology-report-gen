import sqlite3
from datetime import datetime, timezone

AUDIT_COLUMNS = {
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