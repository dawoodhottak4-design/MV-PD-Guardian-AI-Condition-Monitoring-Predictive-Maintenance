import sqlite3
import os
from datetime import datetime
from typing import Optional
import pandas as pd

DB_PATH = os.path.join("data", "grid_assets.db")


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
        status_note TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS diagnostic_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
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
        FOREIGN KEY(asset_id) REFERENCES assets(asset_id)
    )
    """)

    cur.execute("SELECT COUNT(*) as cnt FROM assets")
    if cur.fetchone()["cnt"] == 0:
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        seed_assets = [
            (
                "MV-CBL-101", "Feeder North-04 Underground XLPE", "MV Cable",
                20.0, "XLPE (5.5 mm)", 2014, "Substation Alpha",
                63.0951, 21.6165, "HFCT (Earthing Conductor) + UHF at Joints",
                4, 18.5, "Corona", "Minor external termination corona; routine monitoring active.", now
            ),
            (
                "MV-CBL-204", "Industrial Ring-02 Splice #7", "MV Cable",
                20.0, "XLPE", 2006, "Substation Beta",
                63.1024, 21.6310, "HFCT + Localized Acoustic Sensor at Splice",
                2, 3.2, "Internal", "Void ionization in splice #7; electrical treeing risk—plan urgent replacement.", now
            ),
            (
                "MV-CBL-309", "Harbor Link Termination Bay-3", "MV Cable",
                11.0, "EPR", 2011, "Substation Gamma",
                63.0842, 21.5980, "Rogowski Coil (RC) + UHF Termination Coupler",
                3, 9.4, "Surface", "Polluted/wet stress-cone surface tracking; schedule cleaning & sealing.", now
            ),
            (
                "MV-SWG-01", "20kV Metal-Clad Bay-A1 (Busbar)", "MV Switchgear",
                20.0, "Epoxy-Resin / Air", 1998, "Substation Alpha",
                63.0955, 21.6172, "HFCT on Ground + Internal D-dot / UHF Sensor",
                3, 7.8, "Surface", "Bus-bar support surface discharge; inspect compartment heaters & insulators.", now
            ),
            (
                "MV-SWG-02", "20kV Outgoing Feeder Bay-B4 (Bushing)", "MV Switchgear",
                20.0, "Cast Epoxy Bushing", 1994, "Substation Beta",
                63.1028, 21.6318, "UHF Compartment Sensor + HFCT Ground",
                1, 0.8, "Internal", "Critical internal void PD in epoxy bushing; isolate bay & replace immediately.", now
            ),
        ]
        cur.executemany("""
        INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, seed_assets)

        seed_logs = [
            ("MV-CBL-101", now, "Corona", 0.992, 14.5, 45.0, 1.12, 4, 18.5, "XGBoost (RFE+Bayes)", "Log event; verify termination clearance."),
            ("MV-CBL-204", now, "Internal", 0.998, 315.4, 410.0, 1.65, 2, 3.2, "XGBoost (RFE+Bayes)", "Start planning process for cable/joint replacement."),
            ("MV-CBL-309", now, "Surface", 0.985, 291.0, 260.0, 1.38, 3, 9.4, "SVM (Medium Gaussian)", "Increase inspection frequency; clean & seal stress cone."),
            ("MV-SWG-01", now, "Surface", 0.979, 210.0, 195.0, 1.31, 3, 7.8, "Random Forest (RFE)", "Check dehumidification/heaters; clean bus-bar insulation."),
            ("MV-SWG-02", now, "Internal", 0.999, 480.0, 620.0, 1.88, 1, 0.8, "XGBoost (RFE+Bayes)", "Immediate de-energization & bushing replacement required."),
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
    asset_id: str, name: str, asset_type: str, voltage_kv: float,
    insulation_type: str, install_year: int, substation: str,
    latitude: float, longitude: float, recommended_sensor: str
):
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    cur.execute("""
    INSERT OR REPLACE INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        asset_id, name, asset_type, voltage_kv, insulation_type,
        install_year, substation, latitude, longitude, recommended_sensor,
        5, 25.0, "None (Baseline)", "Newly registered asset in as-new baseline state.", now
    ))
    conn.commit()
    conn.close()


def record_diagnostic_result(
    asset_id: str, pd_type: str, confidence: float, apparent_charge_pc: float,
    pulse_rate_pps: float, pdiv_ratio: float, health_index: int,
    rul_years: float, classifier_used: str, action_summary: str
):
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    cur.execute("""
    INSERT INTO diagnostic_logs (
        asset_id, timestamp, pd_type, confidence, apparent_charge_pc,
        pulse_rate_pps, pdiv_ratio, health_index, rul_years, classifier_used, action_summary
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        asset_id, now, pd_type, confidence, apparent_charge_pc,
        pulse_rate_pps, pdiv_ratio, health_index, rul_years, classifier_used, action_summary
    ))
    cur.execute("""
    UPDATE assets
    SET health_index = ?, rul_years = ?, last_pd_type = ?, status_note = ?, updated_at = ?
    WHERE asset_id = ?
    """, (health_index, rul_years, pd_type, action_summary, now, asset_id))
    conn.commit()
    conn.close()


def get_diagnostic_logs(asset_id: Optional[str] = None) -> pd.DataFrame:
    conn = get_connection()
    if asset_id:
        df = pd.read_sql_query(
            "SELECT * FROM diagnostic_logs WHERE asset_id = ? ORDER BY log_id DESC",
            conn, params=(asset_id,)
        )
    else:
        df = pd.read_sql_query("SELECT * FROM diagnostic_logs ORDER BY log_id DESC", conn)
    conn.close()
    return df
```[cite: 141]

Jab yeh commit ho jaye to batayein, main aapko agli file **`core/signal_processing.py`** ka code de deta hoon[cite: 133, 140].
