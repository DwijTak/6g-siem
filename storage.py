import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "siem_events.db"


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                ground_truth TEXT NOT NULL,
                detected TEXT NOT NULL,
                match INTEGER NOT NULL,
                snr_db REAL NOT NULL,
                jsr_db REAL NOT NULL,
                global_pwr REAL NOT NULL,
                pilot_data_ratio REAL NOT NULL,
                median_sc_pwr REAL NOT NULL,
                threshold REAL NOT NULL,
                flagged_count INTEGER NOT NULL,
                flagged_lanes TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_event(result: dict):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lanes = result.get("flagged_lanes", [])
    lanes_str = ",".join(str(x) for x in lanes[:32])
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO events (
                timestamp, ground_truth, detected, match, snr_db, jsr_db,
                global_pwr, pilot_data_ratio, median_sc_pwr, threshold,
                flagged_count, flagged_lanes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                result["ground_truth"],
                result["detected"],
                int(result["ground_truth"] == result["detected"]),
                float(result["snr_db"]),
                float(result["jsr_db"]),
                float(result["global_pwr"]),
                float(result["pilot_data_ratio"]),
                float(result["median_sc_pwr"]),
                float(result["threshold"]),
                len(lanes),
                lanes_str,
            ),
        )
        conn.commit()


def fetch_events(limit: int = 100):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(r) for r in rows]


def get_db_summary():
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(match), 0) FROM events"
        ).fetchone()
    total, matches = row[0], row[1]
    acc = (matches / total * 100.0) if total > 0 else 0.0
    return {"total": total, "matches": matches, "accuracy": acc}


def clear_events():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM events")
        conn.commit()
