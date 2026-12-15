"""
GreenRoute AI - SQLite Connection & Initialization Helpers
"""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from flask import current_app, g
from werkzeug.security import generate_password_hash

from config import Config
from ml.campus_network import SHUTTLE_ROUTES, get_campus_roads

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def get_db_path() -> Path:
    try:
        return Path(current_app.config["DATABASE_PATH"])
    except RuntimeError:
        return Config.DATABASE_PATH


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        db_path = get_db_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), detect_types=sqlite3.PARSE_DECLTYPES)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g.db = conn
    return g.db


def close_db(e=None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def create_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = db_path or Config.DATABASE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_and_seed_db(db_path: Optional[Path] = None, force_reseed: bool = False) -> dict:
    """Create schema and seed campus roads, users, traffic, parking, anomalies, and settings."""
    path = db_path or Config.DATABASE_PATH
    if force_reseed and path.exists():
        path.unlink()

    conn = create_connection(path)
    try:
        conn.executescript(SCHEMA_PATH.read_text())
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 1. Users
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count == 0:
            demo_users = [
                ("admin", "Dr. Aarav Mehta (Traffic Ops Lead)", "admin", generate_password_hash("greenroute123"), now_iso),
                ("analyst", "Priya Nair (Mobility Analyst)", "analyst", generate_password_hash("campus2026"), now_iso),
            ]
            conn.executemany(
                "INSERT INTO users (username, full_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                demo_users,
            )

        # 2. Roads
        road_count = conn.execute("SELECT COUNT(*) FROM roads").fetchone()[0]
        if road_count == 0:
            roads = get_campus_roads()
            conn.executemany(
                """
                INSERT INTO roads (
                    road_id, road_name, from_node, to_node, from_name, to_name,
                    road_type, speed_limit, lanes, width_m, distance_m,
                    pedestrian_zone, accessibility_score, historical_incident_rate, coordinates_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["road_id"],
                        r["road_name"],
                        r["from_node"],
                        r["to_node"],
                        r["from_name"],
                        r["to_name"],
                        r["road_type"],
                        r["speed_limit"],
                        r["lanes"],
                        r["width_m"],
                        r["distance_m"],
                        r["pedestrian_zone"],
                        r["accessibility_score"],
                        r["historical_incident_rate"],
                        json.dumps(r["coordinates"]),
                    )
                    for r in roads
                ],
            )

        # 3. Traffic records
        traffic_count = conn.execute("SELECT COUNT(*) FROM traffic_records").fetchone()[0]
        traffic_csv = Config.DATA_DIR / "campus_traffic.csv"
        if traffic_count == 0 and traffic_csv.exists():
            tdf = pd.read_csv(traffic_csv)
            # Keep last 10 days (4080 rows) for snappy analytics & dashboard queries
            recent_tdf = tdf.tail(4080)
            conn.executemany(
                """
                INSERT INTO traffic_records (
                    timestamp, road_id, road_name, vehicle_count, pedestrian_count,
                    average_speed, occupancy, weather, visibility, hour, day_of_week,
                    congestion_score, traffic_level, risk_score, risk_level, is_anomaly
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        row["timestamp"],
                        row["road_id"],
                        row["road_name"],
                        int(row["vehicle_count"]),
                        int(row["pedestrian_count"]),
                        float(row["average_speed"]),
                        float(row["occupancy"]),
                        row["weather"],
                        float(row["visibility"]),
                        int(row["hour"]),
                        int(row["day_of_week"]),
                        float(row["congestion_score"]),
                        row["traffic_level"],
                        float(row["risk_score"]),
                        row["risk_level"],
                        int(row["is_anomaly"]),
                    )
                    for _, row in recent_tdf.iterrows()
                ],
            )

            # Seed anomaly records from anomalous rows in recent traffic
            anom_rows = recent_tdf[recent_tdf["is_anomaly"] == 1].tail(45)
            anom_inserts = []
            for _, row in anom_rows.iterrows():
                atype = row["anomaly_type"] if "anomaly_type" in row and row["anomaly_type"] != "Normal" else "Sudden Bottleneck"
                occ = float(row["occupancy"])
                spd = float(row["average_speed"])
                ped = int(row["pedestrian_count"])
                score = round(min(0.95, 0.52 + (occ / 220.0) + max(0.0, (14.0 - spd) / 40.0)), 4)
                sev = "Critical" if score > 0.72 else ("High" if score > 0.60 else "Moderate")
                exp = (
                    f"Historical dataset event ({atype}): occupancy {occ:.1f}%, "
                    f"speed {spd:.1f} km/h, pedestrian count {ped}."
                )
                anom_inserts.append(
                    (
                        row["timestamp"],
                        row["road_id"],
                        row["road_name"],
                        int(row["vehicle_count"]),
                        ped,
                        spd,
                        occ,
                        score,
                        atype,
                        sev,
                        1,
                        exp,
                        "dataset_seed",
                    )
                )
            conn.executemany(
                """
                INSERT INTO anomaly_records (
                    timestamp, road_id, road_name, vehicle_count, pedestrian_count,
                    average_speed, occupancy, anomaly_score, anomaly_type, severity,
                    is_anomaly, explanation, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                anom_inserts,
            )

        # 4. Parking records
        parking_count = conn.execute("SELECT COUNT(*) FROM parking_records").fetchone()[0]
        parking_csv = Config.DATA_DIR / "campus_parking.csv"
        if parking_count == 0 and parking_csv.exists():
            pdf = pd.read_csv(parking_csv).tail(600)
            p_inserts = []
            for _, row in pdf.iterrows():
                fut_pct = float(row["future_occupancy_pct"])
                status = (
                    "Full / Critical"
                    if fut_pct >= 90
                    else ("Filling Fast" if fut_pct >= 72 else ("Moderate Availability" if fut_pct >= 45 else "Ample Availability"))
                )
                p_inserts.append(
                    (
                        row["timestamp"],
                        row["area_id"],
                        row["area_name"],
                        int(row["total_spaces"]),
                        int(row["current_occupied"]),
                        float(row["current_occupancy_pct"]),
                        fut_pct,
                        int(row["future_occupied"]),
                        status,
                        row["weather"],
                        "dataset_seed",
                    )
                )
            conn.executemany(
                """
                INSERT INTO parking_records (
                    timestamp, area_id, area_name, total_spaces, occupied_spaces,
                    occupancy_pct, predicted_future_pct, predicted_future_occupied,
                    parking_status, weather, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                p_inserts,
            )

        # 5. Default Settings
        settings_count = conn.execute("SELECT COUNT(*) FROM app_settings").fetchone()[0]
        if settings_count == 0:
            default_settings = {
                "route_weights": json.dumps(Config.DEFAULT_ROUTE_WEIGHTS),
                "prediction_settings": json.dumps(
                    {
                        "congestion_alert_threshold": 65,
                        "risk_alert_threshold": 55,
                        "auto_log_predictions": True,
                        "enable_shap_explanations": True,
                    }
                ),
                "dashboard_preferences": json.dumps(
                    {
                        "default_hour": 9,
                        "default_weather": "Clear",
                        "map_default_view": "traffic",
                        "refresh_interval_sec": 60,
                    }
                ),
            }
            conn.executemany(
                "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
                [(k, v, now_iso) for k, v in default_settings.items()],
            )

        # 6. Seed Campus Events
        ev_count = conn.execute("SELECT COUNT(*) FROM campus_events").fetchone()[0]
        if ev_count == 0:
            seed_events = [
                ("Annual TechVista Symposium", "College Fest", "B06", "Main Auditorium & Tech Hub", "N9", "10:00", "17:30", 950, "Active", now_iso),
                ("End-Semester Midday Examinations", "Examination", "B01", "Academic Block A (CSE & IT)", "N3", "13:00", "16:00", 620, "Scheduled", now_iso),
                ("Campus Placement Drive — Day 1", "Placement Drive", "B08", "Administration & Medical Center", "N2", "09:00", "18:00", 380, "Scheduled", now_iso),
            ]
            conn.executemany(
                """
                INSERT INTO campus_events (
                    event_name, event_type, building_id, building_name, node_id,
                    start_time, end_time, expected_attendance, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_events,
            )

        # 7. Seed Active Campus Disruptions
        dis_count = conn.execute("SELECT COUNT(*) FROM campus_disruptions").fetchone()[0]
        if dis_count == 0:
            exp_str = (datetime.now() + timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S")
            seed_disruptions = [
                ("R05", "Library Promenade", "Under Maintenance", "High", "Utility trench work near Central Library steps", exp_str, 1, now_iso, "admin"),
                ("R10", "Central Campus Cross", "Crowded", "Moderate", "Food court festival stalls narrowing walkway", exp_str, 1, now_iso, "admin"),
            ]
            conn.executemany(
                """
                INSERT INTO campus_disruptions (
                    road_id, road_name, disruption_type, severity, reason, expires_at, is_active, created_at, created_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_disruptions,
            )

        # 8. Seed Community Reports
        rep_count = conn.execute("SELECT COUNT(*) FROM community_reports").fetchone()[0]
        if rep_count == 0:
            exp_rep = (datetime.now() + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S")
            seed_reports = [
                ("Blocked pathway", "R05", "Library Promenade", "Temporary barricades beside south library steps.", None, None, "Verified", now_iso, exp_rep, "admin"),
                ("Crowded walkway", "R07", "Scholars Way", "Heavy student overflow between 12:55 and 13:15 class change.", None, None, "Pending", now_iso, exp_rep, None),
                ("Shuttle delay", "N10", "South Transit Gate", "Green Express Loop running ~4 min behind schedule.", None, None, "Verified", now_iso, exp_rep, "admin"),
                ("Accessibility obstacle", "R10", "Central Campus Cross", "Staircase handrail repair blocking south ramp shortcut.", None, None, "Pending", now_iso, exp_rep, None),
            ]
            conn.executemany(
                """
                INSERT INTO community_reports (
                    category, location_id, location_name, description, photo_name, photo_preview,
                    status, reported_at, expires_at, verified_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_reports,
            )

        # 9. Seed Campus Shuttles
        sh_count = conn.execute("SELECT COUNT(*) FROM shuttle_status").fetchone()[0]
        if sh_count == 0:
            seed_shuttles = [
                (SHUTTLE_ROUTES[0]["route_id"], SHUTTLE_ROUTES[0]["route_name"], "N4 - Central Library Hub", 2, "Moderate", "Active", now_iso),
                (SHUTTLE_ROUTES[1]["route_id"], SHUTTLE_ROUTES[1]["route_name"], "N6 - Cafeteria & Student Union", 5, "Crowded", "Delayed (+5m)", now_iso),
            ]
            conn.executemany(
                """
                INSERT INTO shuttle_status (
                    route_id, route_name, current_stop, delay_min, crowd_level, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                seed_shuttles,
            )

        conn.commit()
        return {
            "roads": conn.execute("SELECT COUNT(*) FROM roads").fetchone()[0],
            "traffic_records": conn.execute("SELECT COUNT(*) FROM traffic_records").fetchone()[0],
            "anomaly_records": conn.execute("SELECT COUNT(*) FROM anomaly_records").fetchone()[0],
            "parking_records": conn.execute("SELECT COUNT(*) FROM parking_records").fetchone()[0],
            "users": conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
        }
    finally:
        conn.close()
