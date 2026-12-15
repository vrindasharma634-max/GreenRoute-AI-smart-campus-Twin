"""
GreenRoute AI - Singleton ML Service & Campus Road State Provider
"""

import json
from threading import Lock
from ml.campus_network import (
    CAMPUS_BUILDINGS,
    CAMPUS_CENTER,
    CAMPUS_ZOOM,
    NODES,
    PARKING_AREAS,
    SHUTTLE_ROUTES,
    get_campus_roads,
)
from ml.prediction.predictor import GreenRoutePredictor
from backend.database.db import get_db
from backend.services.live_engine import compute_live_road_tick, get_active_campus_context

_predictor_lock = Lock()
_predictor_instance: GreenRoutePredictor | None = None


def get_predictor() -> GreenRoutePredictor:
    global _predictor_instance
    if _predictor_instance is None:
        with _predictor_lock:
            if _predictor_instance is None:
                _predictor_instance = GreenRoutePredictor()
    return _predictor_instance


def get_latest_campus_road_states(hour_filter: int | None = None, live: bool = True) -> list[dict]:
    """
    Join campus road geometry from SQLite `roads` (plus active campus context)
    with either live wall-clock ML-scored telemetry or hour-filtered snapshot.
    """
    db = get_db()
    roads = db.execute("SELECT * FROM roads ORDER BY road_id").fetchall()
    ctx = get_active_campus_context()
    active_nodes = ctx.get("nodes", NODES)
    snapped_map = ctx.get("snapped_polylines", {})

    if hour_filter is not None:
        latest_rows = db.execute(
            """
            SELECT tr.*
            FROM traffic_records tr
            INNER JOIN (
                SELECT road_id, MAX(timestamp) AS max_ts
                FROM traffic_records
                WHERE hour = ?
                GROUP BY road_id
            ) latest ON tr.road_id = latest.road_id AND tr.timestamp = latest.max_ts
            """,
            (hour_filter,),
        ).fetchall()
    else:
        latest_rows = db.execute(
            """
            SELECT tr.*
            FROM traffic_records tr
            INNER JOIN (
                SELECT road_id, MAX(timestamp) AS max_ts
                FROM traffic_records
                GROUP BY road_id
            ) latest ON tr.road_id = latest.road_id AND tr.timestamp = latest.max_ts
            """
        ).fetchall()

    latest_map = {row["road_id"]: dict(row) for row in latest_rows}
    meta_by_id = {r["road_id"]: r for r in get_campus_roads()}

    disruption_rows = db.execute(
        "SELECT * FROM campus_disruptions WHERE is_active = 1"
    ).fetchall()
    disrupt_map: dict[str, dict] = {dr["road_id"]: dict(dr) for dr in disruption_rows}

    active_events = [dict(e) for e in db.execute("SELECT * FROM campus_events WHERE status = 'Active'").fetchall()]
    predictor = get_predictor()

    enriched = []
    for r in roads:
        rd = dict(r)
        if rd["road_id"] in snapped_map and len(snapped_map[rd["road_id"]]) >= 2:
            rd["coordinates"] = snapped_map[rd["road_id"]]
        else:
            rd["coordinates"] = json.loads(rd.pop("coordinates_json"))
        if "coordinates_json" in rd:
            rd.pop("coordinates_json", None)

        nf = active_nodes.get(rd["from_node"])
        nt = active_nodes.get(rd["to_node"])
        if nf and nt:
            rd["from_name"] = nf["name"]
            rd["to_name"] = nt["name"]

        extra = meta_by_id.get(rd["road_id"], {})
        rd["pathway_mode"] = extra.get("pathway_mode", "shared_corridor")
        rd["has_stairs"] = extra.get("has_stairs", False)
        rd["has_ramp"] = extra.get("has_ramp", True)
        rd["path_capacity"] = extra.get("path_capacity", 180)
        rd["known_obstacles"] = extra.get("known_obstacles", "None")
        rd["conflict_zone_type"] = extra.get("conflict_zone_type", "Junction")
        rd["active_disruption"] = disrupt_map.get(rd["road_id"])

        obs = latest_map.get(rd["road_id"], {})
        if hour_filter is None and live:
            rd["current_state"] = compute_live_road_tick(
                rd, obs, predictor, active_events=active_events
            )
        else:
            rd["current_state"] = {
                "timestamp": obs.get("timestamp", "Simulated Baseline"),
                "vehicle_count": obs.get("vehicle_count", 35),
                "pedestrian_count": obs.get("pedestrian_count", 45),
                "average_speed": obs.get("average_speed", round(rd["speed_limit"] * 0.8, 1)),
                "occupancy": obs.get("occupancy", 32.0),
                "weather": obs.get("weather", "Clear"),
                "visibility": obs.get("visibility", 850.0),
                "hour": obs.get("hour", 9),
                "day_of_week": obs.get("day_of_week", 1),
                "congestion_score": obs.get("congestion_score", 28.0),
                "traffic_level": obs.get("traffic_level", "Low"),
                "risk_score": obs.get("risk_score", 20.0),
                "risk_level": obs.get("risk_level", "Low Risk"),
                "is_anomaly": obs.get("is_anomaly", 0),
                "live_mode": False,
            }
        enriched.append(rd)
    return enriched


def get_campus_topology_meta() -> dict:
    ctx = get_active_campus_context()
    nodes_map = ctx.get("nodes", NODES)
    return {
        "campus_name": ctx.get("campus_name", "Demonstration Campus"),
        "is_relocated": bool(ctx.get("is_relocated", False)),
        "center": ctx.get("center", CAMPUS_CENTER),
        "zoom": ctx.get("zoom", CAMPUS_ZOOM),
        "nodes": list(nodes_map.values()),
        "buildings": ctx.get("buildings", CAMPUS_BUILDINGS),
        "parking_areas": ctx.get("parking_areas", PARKING_AREAS),
        "shuttles": SHUTTLE_ROUTES,
        "has_snapped_streets": bool(ctx.get("snapped_polylines")),
        "network_disclosure": f"{ctx.get('campus_name', 'Campus')} Mobility Digital Twin",
    }
