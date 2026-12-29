import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("database/wids_events.db")
VALID_STATUSES = ("NEW", "ACKNOWLEDGED", "RESOLVED")


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create the events table if it does not exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                binary_result TEXT NOT NULL,
                attack_type TEXT NOT NULL,
                ground_truth TEXT,
                detection_method TEXT NOT NULL,
                confidence REAL,
                severity TEXT NOT NULL,
                channel_model TEXT NOT NULL,
                global_mean_power REAL,
                pilot_data_ratio REAL,
                flagged_sc_ratio REAL,
                status TEXT NOT NULL DEFAULT 'NEW'
            )
            """
        )
        conn.commit()


def log_event(
    result: dict[str, Any],
    features: dict[str, float],
    channel_model: str,
    ground_truth: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a single detection event and return its unique row ID."""
    init_db(db_path)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO events (
                timestamp, binary_result, attack_type, ground_truth,
                detection_method, confidence, severity, channel_model,
                global_mean_power, pilot_data_ratio, flagged_sc_ratio, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'NEW')
            """,
            (
                ts,
                result["binary_result"],
                result["attack_type"],
                ground_truth,
                result["detection_method"],
                result.get("confidence"),
                result["severity"],
                channel_model,
                features.get("global_mean_power"),
                features.get("pilot_data_ratio"),
                features.get("flagged_sc_ratio"),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_events(
    attack_filter: str | None = None,
    severity_filter: str | None = None,
    status_filter: str | None = None,
    limit: int = 200,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Retrieve stored events with optional filtering."""
    init_db(db_path)
    query = "SELECT * FROM events WHERE 1=1"
    params: list[Any] = []

    if attack_filter and attack_filter != "ALL":
        query += " AND attack_type = ?"
        params.append(attack_filter)
    if severity_filter and severity_filter != "ALL":
        query += " AND severity = ?"
        params.append(severity_filter)
    if status_filter and status_filter != "ALL":
        query += " AND status = ?"
        params.append(status_filter)

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def update_event_status(
    event_id: int,
    new_status: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Update an event's status (NEW, ACKNOWLEDGED, RESOLVED)."""
    if new_status not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Must be one of {VALID_STATUSES}.")
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("UPDATE events SET status = ? WHERE id = ?", (new_status, event_id))
        conn.commit()
