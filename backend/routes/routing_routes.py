"""
GreenRoute AI - Campus Route Optimization APIs
"""

import json
from datetime import datetime
from flask import Blueprint, jsonify, request
from backend.database.db import get_db
from backend.services.auth_service import get_current_user, login_required
from backend.services.route_service import optimize_campus_routes
from backend.utils.validators import ValidationError, parse_float, parse_int, parse_weather, require_json

routing_bp = Blueprint("routing_api", __name__, url_prefix="/api/routes")


@routing_bp.route("/optimize", methods=["POST"])
@login_required
def optimize_routes():
    try:
        raw = require_json(request.get_json(silent=True))
        start_node = str(raw.get("start_node", "")).strip()
        end_node = str(raw.get("end_node", "")).strip()
        preference = str(raw.get("preference", "balanced")).strip()
        algorithm = str(raw.get("algorithm", "dijkstra")).strip()
        hour = parse_int(raw, "hour", default=9, min_val=0, max_val=23) if raw.get("hour") not in (None, "") else None
        weather = parse_weather(raw, "weather", default="Clear") if raw.get("weather") else None

        custom_weights = None
        if isinstance(raw.get("weights"), dict):
            w = raw["weights"]
            custom_weights = {
                "distance": parse_float(w, "distance", default=0.25, min_val=0.0, max_val=1.0),
                "congestion": parse_float(w, "congestion", default=0.30, min_val=0.0, max_val=1.0),
                "risk": parse_float(w, "risk", default=0.30, min_val=0.0, max_val=1.0),
                "pedestrian_conflict": parse_float(w, "pedestrian_conflict", default=0.15, min_val=0.0, max_val=1.0),
            }

        accessible_only = bool(raw.get("accessible_only", False))
        ignore_disruptions = bool(raw.get("ignore_disruptions", False))

        res = optimize_campus_routes(
            start_node=start_node,
            end_node=end_node,
            preference=preference,
            algorithm=algorithm,
            hour=hour,
            weather=weather,
            custom_weights=custom_weights,
            accessible_only=accessible_only,
            ignore_disruptions=ignore_disruptions,
        )
    except (ValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    # Persist recommended route in SQLite route_history
    rec_route = next((r for r in res["routes"] if r["route_key"] == res["recommended_key"]), res["routes"][0])
    db = get_db()
    user = get_current_user() or {"username": "system"}
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        """
        INSERT INTO route_history (
            created_at, username, start_node, end_node, preference,
            recommended_route_name, distance_m, estimated_time_min,
            risk_score, congestion_score, route_cost, path_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_iso,
            user["username"],
            res["start_node"]["name"],
            res["end_node"]["name"],
            preference,
            rec_route["route_name"],
            rec_route["distance_m"],
            rec_route["estimated_time_min"],
            rec_route["risk_score"],
            rec_route["congestion_score"],
            rec_route["route_cost"],
            json.dumps([n["name"] for n in rec_route["node_sequence"]]),
        ),
    )
    db.commit()
    return jsonify(res)


@routing_bp.route("/history", methods=["GET"])
@login_required
def route_history():
    db = get_db()
    rows = [dict(r) for r in db.execute("SELECT * FROM route_history ORDER BY id DESC LIMIT 20").fetchall()]
    return jsonify({"history": rows})
