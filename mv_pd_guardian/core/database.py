import os
import sqlite3
from datetime import datetime
from typing import Optional
import pandas as pd

DB_PATH = os.path.join("mv_pd_guardian", "mv_pd_guardian.db")


def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS assets (
            asset_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            asset_type TEXT NOT NULL,
            voltage_kv REAL NOT NULL,
            insulation_type TEXT NOT NULL,
            install_year INTEGER NOT NULL,
            substation TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            recommended_sensor TEXT NOT NULL,
            health_index INTEGER NOT NULL,
            rul_years REAL NOT NULL,
            last_pd_type TEXT NOT NULL,
            last_updated TEXT NOT NULL
        )
    """)

    cur.execute("""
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
            action_summary TEXT NOT NULL,
            FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
        )
    """)

    cur.execute("SELECT COUNT(*) AS cnt FROM assets")
    count = cur.fetchone()["cnt"]

    if count == 0:
        now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        seed_assets = [
            (
                "MV-CBL-101", "Feeder North-04 Underground XLPE", "MV Cable",
                13.8, "XLPE", 2014, "Substation Alpha",
                63.0951, 21.6165, "HFCT Clamp + VLF/PD Sensor",
                4, 11.5, "Corona", now_str,
            ),
            (
                "MV-CBL-204", "Harbour Ring Main Feeder 2B", "MV Cable",
                20.0, "XLPE", 2010, "Substation Beta",
                63.1024, 21.5980, "HFCT + Acoustic Emission",
                2, 3.2, "Internal", now_str,
            ),
            (
                "MV-CBL-309", "Industrial Zone Feeder 09", "MV Cable",
                11.0, "PILC/XLPE", 2006, "Substation Gamma",
                63.0840, 21.6410, "HFCT + PDIV/RIV Analyzer",
                3, 6.4, "Surface", now_str,
            ),
            (
                "MV-SWG-12", "Busbar Section-A Switchgear Bay 12", "MV Switchgear",
                20.0, "Air/Epoxy", 2016, "Substation Alpha",
                63.0960, 21.6180, "TEV + UHF Sensor",
                4, 13.0, "Corona", now_str,
            ),
            (
                "MV-SWG-18", "Feeder Bay 18 Metal-Clad Switchgear", "MV Switchgear",
                13.8, "Epoxy Resin", 2011, "Substation Delta",
                63.1110, 21.6290, "UHF + TEV + Ultrasonic",
                2, 2.5, "Surface", now_str,
            ),
        ]
        cur.executemany("""
            INSERT INTO assets (
                asset_id, name, asset_type, voltage_kv, insulation_type,
                install_year, substation, latitude, longitude, recommended_sensor,
                health_index, rul_years, last_pd_type, last_updated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, seed_assets)

        seed_logs = [
            ("MV-CBL-101", now_str, "Corona", 0.94, 42.0, 85.0, 1.08, 4, 11.5, "XGBoost (Tuned)", "Monitor trend; inspect termination shielding at next routine window."),
            ("MV-CBL-204", now_str, "Internal", 0.97, 295.0, 340.0, 1.48, 2, 3.2, "XGBoost (Tuned)", "High internal void activity; schedule cable diagnostic & targeted replacement."),
            ("MV-CBL-309", now_str, "Surface", 0.91, 135.0, 190.0, 1.24, 3, 6.4, "Random Forest (Tuned)", "Surface tracking signs; clean/re-insulate termination & re-test in 3 months."),
            ("MV-SWG-12", now_str, "Corona", 0.93, 28.0, 60.0, 1.05, 4, 13.0, "XGBoost (Tuned)", "Low-level corona; continue periodic TEV/UHF condition monitoring."),
            ("MV-SWG-18", now_str, "Surface", 0.96, 210.0, 280.0, 1.39, 2, 2.5, "XGBoost (Tuned)", "Elevated surface PD in switchgear bay; plan de-energized inspection & cleaning."),
        ]
        cur.executemany("""
            INSERT INTO diagnostic_logs (
                asset_id, timestamp, pd_type, confidence, apparent_charge_pc,
                pulse_rate_pps, pdiv_ratio, health_index, rul_years, classifier_used, action_summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, seed_logs)

    conn.commit()
    conn.close()


def get_all_assets() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM assets ORDER BY health_index ASC, asset_id ASC", conn)
    conn.close()
    return df


def register_asset(
    asset_id: str,
    name: str,
    asset_type: str,
    voltage_kv: float,
    insulation_type: str,
    install_year: int,
    substation: str,
    latitude: float,
    longitude: float,
    recommended_sensor: str,
):
    conn = get_connection()
    cur = conn.cursor()
    now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("""
        INSERT OR REPLACE INTO assets (
            asset_id, name, asset_type, voltage_kv, insulation_type,
            install_year, substation, latitude, longitude, recommended_sensor,
            health_index, rul_years, last_pd_type, last_updated
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 5, 18.0, 'None (Baseline)', ?)
    """, (
        asset_id, name, asset_type, voltage_kv, insulation_type,
        install_year, substation, latitude, longitude, recommended_sensor, now_str
    ))
    conn.commit()
    conn.close()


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
):
    conn = get_connection()
    cur = conn.cursor()
    now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    cur.execute("""
        INSERT INTO diagnostic_logs (
            asset_id, timestamp, pd_type, confidence, apparent_charge_pc,
            pulse_rate_pps, pdiv_ratio, health_index, rul_years, classifier_used, action_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        asset_id, now_str, pd_type, confidence, apparent_charge_pc,
        pulse_rate_pps, pdiv_ratio, health_index, rul_years, classifier_used, action_summary
    ))

    cur.execute("""
        UPDATE assets
        SET health_index = ?, rul_years = ?, last_pd_type = ?, last_updated = ?
        WHERE asset_id = ?
    """, (health_index, rul_years, pd_type, now_str, asset_id))

    conn.commit()
    conn.close()


def get_diagnostic_logs(asset_id: Optional[str] = None) -> pd.DataFrame:
    conn = get_connection()
    if asset_id:
        df = pd.read_sql_query(
            "SELECT * FROM diagnostic_logs WHERE asset_id = ? ORDER BY id DESC LIMIT 100",
            conn,
            params=(asset_id,),
        )
    else:
        df = pd.read_sql_query("SELECT * FROM diagnostic_logs ORDER BY id DESC LIMIT 200", conn)
    conn.close()
    return df
