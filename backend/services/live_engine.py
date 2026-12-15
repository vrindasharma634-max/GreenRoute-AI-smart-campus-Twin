"""
GreenRoute AI - Live Campus Mobility Engine & Dynamic Campus Context

Provides:
1. Dynamic campus relocation (re-centering nodes, buildings, roads, parking, and
   street-snapped polylines onto any searched university or GPS coordinate).
2. Real-time wall-clock telemetry & ML scoring that evolves smoothly with the
   current time of day, active campus events, and active disruptions.
"""

import json
import math
from datetime import datetime
from typing import Any

import numpy as np

from backend.database.db import get_db
from ml.campus_network import (
    ACADEMIC_TIMETABLE,
    CAMPUS_BUILDINGS,
    CAMPUS_CENTER,
    CAMPUS_ZOOM,
    NODES,
    PARKING_AREAS,
    SHUTTLE_ROUTES,
    get_campus_roads,
    haversine_meters,
)

CONTEXT_KEY = "active_campus_context"


def _default_context() -> dict[str, Any]:
    return {
        "campus_name": "Demo University Campus (IIT Delhi Area)",
        "center": list(CAMPUS_CENTER),
        "zoom": CAMPUS_ZOOM,
        "nodes": {nid: dict(n) for nid, n in NODES.items()},
        "buildings": [dict(b) for b in CAMPUS_BUILDINGS],
        "parking_areas": [dict(p) for p in PARKING_AREAS],
        "snapped_polylines": {},
        "is_relocated": False,
    }


def get_active_campus_context() -> dict[str, Any]:
    """Load active campus topology from SQLite app_settings, or default."""
    try:
        db = get_db()
        row = db.execute("SELECT value FROM app_settings WHERE key = ?", (CONTEXT_KEY,)).fetchone()
        if row:
            parsed = json.loads(row["value"])
            if isinstance(parsed, dict) and "nodes" in parsed and "center" in parsed:
                return parsed
    except Exception:
        pass
    return _default_context()


def relocate_campus_context(
    campus_name: str,
    new_lat: float,
    new_lng: float,
    discovered_places: list[dict] | None = None,
) -> dict[str, Any]:
    """
    Shift the campus digital twin network cleanly to `(new_lat, new_lng)`,
    optionally aligning landmarks with real discovered Google Places POIs,
    and update SQLite `roads` geometry + `app_settings`.
    """
    base_lat, base_lng = CAMPUS_CENTER
    dlat = float(new_lat) - base_lat
    dlng = float(new_lng) - base_lng

    new_nodes: dict[str, dict] = {}
    for nid, n in NODES.items():
        node_copy = dict(n)
        node_copy["lat"] = round(n["lat"] + dlat, 6)
        node_copy["lng"] = round(n["lng"] + dlng, 6)
        new_nodes[nid] = node_copy

    # If real campus POIs were discovered via Google Places / Nominatim, snap key buildings/nodes near them
    if discovered_places:
        target_node_order = ["N3", "N4", "N6", "N7", "N1", "N5", "N8", "N9", "N2", "N10"]
        for idx, poi in enumerate(discovered_places[: len(target_node_order)]):
            nid = target_node_order[idx]
            if "lat" in poi and "lng" in poi:
                # Keep POI within 1.5km of campus center so graph stays cohesive
                if haversine_meters(new_lat, new_lng, float(poi["lat"]), float(poi["lng"])) <= 1800:
                    new_nodes[nid]["lat"] = round(float(poi["lat"]), 6)
                    new_nodes[nid]["lng"] = round(float(poi["lng"]), 6)
                    if poi.get("name"):
                        new_nodes[nid]["description"] = f"Near {poi['name']}"

    new_buildings = []
    for b in CAMPUS_BUILDINGS:
        nd = new_nodes.get(b["node_id"], {})
        b_copy = dict(b)
        b_copy["lat"] = round(nd.get("lat", b["lat"] + dlat) + 0.00015, 6)
        b_copy["lng"] = round(nd.get("lng", b["lng"] + dlng) - 0.00015, 6)
        new_buildings.append(b_copy)

    new_parking = []
    for p in PARKING_AREAS:
        p_copy = dict(p)
        p_copy["lat"] = round(p["lat"] + dlat, 6)
        p_copy["lng"] = round(p["lng"] + dlng, 6)
        new_parking.append(p_copy)

    ctx = {
        "campus_name": campus_name.strip() or "Custom Live Campus",
        "center": [round(float(new_lat), 6), round(float(new_lng), 6)],
        "zoom": 16,
        "nodes": new_nodes,
        "buildings": new_buildings,
        "parking_areas": new_parking,
        "snapped_polylines": {},
        "is_relocated": True,
    }

    db = get_db()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
        (CONTEXT_KEY, json.dumps(ctx), now_iso),
    )

    # Update `roads` coordinates & haversine distances in SQLite
    for r in get_campus_roads():
        nf = new_nodes[r["from_node"]]
        nt = new_nodes[r["to_node"]]
        coords = [[nf["lat"], nf["lng"]], [nt["lat"], nt["lng"]]]
        dist_m = haversine_meters(nf["lat"], nf["lng"], nt["lat"], nt["lng"])
        db.execute(
            "UPDATE roads SET coordinates_json = ?, distance_m = ? WHERE road_id = ?",
            (json.dumps(coords), dist_m, r["road_id"]),
        )

    db.commit()
    return ctx


def save_snapped_polylines(snapped_map: dict[str, list[list[float]]]) -> dict[str, Any]:
    """Persist real Google Directions street-snapped coordinates for campus edges."""
    ctx = get_active_campus_context()
    existing = ctx.get("snapped_polylines") or {}
    db = get_db()
    for road_id, coords in snapped_map.items():
        if isinstance(coords, list) and len(coords) >= 2:
            existing[road_id] = coords
            db.execute(
                "UPDATE roads SET coordinates_json = ? WHERE road_id = ?",
                (json.dumps(coords), road_id),
            )
    ctx["snapped_polylines"] = existing
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
        (CONTEXT_KEY, json.dumps(ctx), now_iso),
    )
    db.commit()
    return ctx


def reset_campus_context() -> dict[str, Any]:
    ctx = _default_context()
    db = get_db()
    db.execute("DELETE FROM app_settings WHERE key = ?", (CONTEXT_KEY,))
    for r in get_campus_roads():
        db.execute(
            "UPDATE roads SET coordinates_json = ?, distance_m = ? WHERE road_id = ?",
            (json.dumps(r["coordinates"]), r["distance_m"], r["road_id"]),
        )
    db.commit()
    return ctx


def compute_live_road_tick(
    road_dict: dict,
    base_obs: dict,
    predictor: Any,
    now_dt: datetime | None = None,
    active_events: list[dict] | None = None,
) -> dict[str, Any]:
    """
    Compute live wall-clock campus road telemetry modulated by:
    - Real current hour & minute-level class transition wave
    - Smooth deterministic + live second-bucket micro-variation
    - Active campus events near the road's endpoints
    - Active disruptions on the road
    """
    now = now_dt or datetime.now()
    hour = now.hour
    dow = now.weekday()
    is_weekend = 1 if dow >= 5 else 0

    # Time-varying 8-second live bucket so KPIs/colors gently breathe on live poll
    bucket = int(now.timestamp() // 8)
    seed_val = (bucket * 131 + sum(ord(c) for c in road_dict["road_id"])) % 100000
    rng = np.random.default_rng(seed_val)

    tt = ACADEMIC_TIMETABLE.get(hour, {"active_classes": 2, "starting": 1, "ending": 1, "students_moving": 220})
    class_wave = 1.0 + 0.18 * math.sin((now.minute / 60.0) * 2 * math.pi)
    demand_scale = (0.35 if is_weekend else 1.0) * class_wave

    ped_zone = float(road_dict.get("pedestrian_zone", 0.5))
    speed_limit = float(road_dict.get("speed_limit", 30))
    lanes = float(road_dict.get("lanes", 2))

    # Base flow driven by timetable + road geometry + live fluctuation
    students_moving = tt["students_moving"] * demand_scale
    live_peds = int(np.clip((students_moving * (0.04 + 0.11 * ped_zone)) + rng.normal(0, 6), 4, 340))
    live_vehs = int(np.clip((students_moving * 0.045 * (0.6 + 0.4 * lanes / 2.0)) + rng.normal(0, 4), 3, 180))

    # Boost if an active campus event touches either node of this road
    if active_events:
        for ev in active_events:
            if ev.get("node_id") in (road_dict.get("from_node"), road_dict.get("to_node")):
                att = int(ev.get("expected_attendance", 300))
                live_peds = int(min(360, live_peds + att * 0.08))
                live_vehs = int(min(210, live_vehs + att * 0.04))

    # Boost if a soft disruption (Crowded / Unsafe) is active
    dis = road_dict.get("active_disruption")
    if dis and dis.get("disruption_type") in ("Crowded", "Unsafe"):
        live_peds = int(min(380, live_peds * 1.3))

    occ = float(np.clip((live_vehs / (70.0 * lanes)) * 100.0 + (live_peds * ped_zone * 0.09) + rng.normal(0, 2.0), 4.0, 98.0))
    avg_spd = float(np.clip(speed_limit * max(0.22, 1.0 - 0.72 * ((occ / 100.0) ** 1.2)) + rng.normal(0, 1.1), 4.5, speed_limit))
    weather = base_obs.get("weather", "Clear")
    vis = float(base_obs.get("visibility", 880.0))

    payload = {
        "road_id": road_dict["road_id"],
        "vehicle_count": live_vehs,
        "pedestrian_count": live_peds,
        "average_speed": round(avg_spd, 1),
        "occupancy": round(occ, 1),
        "weather": weather,
        "visibility": vis,
        "hour": hour,
        "day_of_week": dow,
        "historical_avg_occupancy": round(float(base_obs.get("occupancy", occ)), 1),
    }
    t_pred = predictor.predict_traffic(payload, include_shap=False)
    r_pred = predictor.predict_risk(payload, include_shap=False)

    return {
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "vehicle_count": live_vehs,
        "pedestrian_count": live_peds,
        "average_speed": round(avg_spd, 1),
        "occupancy": round(occ, 1),
        "weather": weather,
        "visibility": vis,
        "hour": hour,
        "day_of_week": dow,
        "congestion_score": t_pred["congestion_score"],
        "traffic_level": t_pred["traffic_level"],
        "risk_score": r_pred["risk_score"],
        "risk_level": r_pred["risk_level"],
        "is_anomaly": 1 if (occ > 88 and avg_spd < 9) else 0,
        "live_mode": True,
    }
