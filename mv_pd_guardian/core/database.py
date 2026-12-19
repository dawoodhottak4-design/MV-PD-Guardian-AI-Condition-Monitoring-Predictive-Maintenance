from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Union

import pandas as pd

DB_PATH = Path("data/mv_pd_guardian.db")


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS assets (
            asset_id TEXT PRIMARY KEY,
            asset_type TEXT NOT NULL,
            voltage_kv REAL NOT NULL,
            age_years REAL NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            location_label TEXT DEFAULT ''
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS diagnostic_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            pd_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            apparent_charge_pc REAL NOT NULL,
            pulse_rate_pps REAL NOT NULL,
            pdiv_ratio REAL NOT NULL,
            health_index INTEGER NOT NULL,
            rul_years REAL NOT NULL,
            classifier_used TEXT NOT NULL,
            action_summary TEXT NOT NULL
        )
        """
    )

    seed_assets = [
        ("MV-CBL-204", "MV Cable", 11.0, 9.0, 30.1798, 66.9750, "Quetta Feeder (Demo)"),
        ("MV-SWG-102", "MV Switchgear", 11.0, 12.0, 30.1950, 67.0010, "Substation A (Demo)"),
    ]
    cur.executemany(
        """
        INSERT OR IGNORE INTO assets (
            asset_id, asset_type, voltage_kv, age_years, lat, lon, location_label
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        seed_assets,
    )

    seed_logs = [
        (
            "MV-CBL-204",
            "2026-12-18 10:00:00",
            "Internal",
            0.94,
            52.0,
            420.0,
            0.0,
            3,
            14.5,
            "Profile Fallback",
            "Baseline seed entry (synthetic demo data).",
        ),
    ]
    cur.executemany(
        """
        INSERT INTO diagnostic_logs (
            asset_id, timestamp, pd_type, confidence, apparent_charge_pc,
            pulse_rate_pps, pdiv_ratio, health_index, rul_years,
            classifier_used, action_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        seed_logs,
    )

    conn.commit()
    conn.close()


def get_all_assets() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM assets ORDER BY asset_id", conn)
    conn.close()
    return df


def register_asset(
    asset_id: str,
    asset_type: str,
    voltage_kv: float,
    age_years: float,
    lat: float,
    lon: float,
    location_label: str = "",
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    clean_id = str(asset_id).strip()
    if not clean_id:
        return {"ok": False, "reason": "asset_id_required", "message": "Asset ID cannot be empty."}

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT 1 FROM assets WHERE asset_id = ? LIMIT 1", (clean_id,))
    exists = cur.fetchone() is not None
    if exists and not allow_overwrite:
        conn.close()
        return {
            "ok": False,
            "reason": "duplicate_asset_id",
            "message": f"Asset '{clean_id}' already exists. Overwrite blocked.",
        }

    if exists and allow_overwrite:
        cur.execute(
            """
            UPDATE assets
            SET asset_type = ?, voltage_kv = ?, age_years = ?, lat = ?, lon = ?, location_label = ?
            WHERE asset_id = ?
            """,
            (asset_type, float(voltage_kv), float(age_years), float(lat), float(lon), location_label, clean_id),
        )
    else:
        cur.execute(
            """
            INSERT INTO assets (
                asset_id, asset_type, voltage_kv, age_years, lat, lon, location_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (clean_id, asset_type, float(voltage_kv), float(age_years), float(lat), float(lon), location_label),
        )

    conn.commit()
    conn.close()
    return {"ok": True, "reason": "saved", "message": f"Asset '{clean_id}' registered."}


def record_diagnostic_result(
    asset_id: str,
    pd_type: str,
    confidence: float,
    apparent_charge_pc: float,
    pulse_rate_pps: float,
    pdiv_ratio: float,
    health_index: int,
    rul_years: float,
    classifier_used: str,
    action_summary: str,
) -> None:
    conn = get_connection()
    cur = conn.cursor()
    now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    cur.execute(
        """
        INSERT INTO diagnostic_logs (
            asset_id, timestamp, pd_type, confidence, apparent_charge_pc,
            pulse_rate_pps, pdiv_ratio, health_index, rul_years,
            classifier_used, action_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(asset_id),
            now_str,
            str(pd_type),
            float(confidence),
            float(apparent_charge_pc),
            float(pulse_rate_pps),
            float(pdiv_ratio),
            int(health_index),
            float(rul_years),
            str(classifier_used),
            str(action_summary),
        ),
    )
    conn.commit()
    conn.close()


def get_diagnostic_logs(limit: int = 100) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM diagnostic_logs ORDER BY id DESC LIMIT ?",
        conn,
        params=(int(limit),),
    )
    conn.close()
    return df
