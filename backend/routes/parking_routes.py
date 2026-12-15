"""
GreenRoute AI - Smart Campus Parking Prediction APIs
"""

from datetime import datetime
from flask import Blueprint, jsonify, request
from backend.database.db import get_db
from backend.services.auth_service import login_required
from backend.services.ml_service import get_predictor
from backend.utils.validators import ValidationError, parse_float, parse_int, parse_weather, require_json
from ml.campus_network import PARKING_AREAS

parking_bp = Blueprint("parking_api", __name__, url_prefix="/api/parking")


@parking_bp.route("/areas", methods=["GET"])
@login_required
def list_parking_areas():
    db = get_db()
    latest_rows = db.execute(
        """
        SELECT pr.*
        FROM parking_records pr
        INNER JOIN (
            SELECT area_id, MAX(id) AS max_id
            FROM parking_records
            GROUP BY area_id
        ) latest ON pr.id = latest.max_id
        """
    ).fetchall()
    latest_map = {r["area_id"]: dict(r) for r in latest_rows}

    hourly_rows = db.execute(
        """
        SELECT area_id,
               SUBSTR(timestamp, 12, 2) AS hour_str,
               ROUND(AVG(occupancy_pct), 1) AS avg_occ_pct
        FROM parking_records
        GROUP BY area_id, hour_str
        ORDER BY area_id, hour_str
        """
    ).fetchall()

    trends: dict[str, list[dict]] = {}
    for hr in hourly_rows:
        trends.setdefault(hr["area_id"], []).append({"hour": int(hr["hour_str"]), "avg_occ_pct": hr["avg_occ_pct"]})

    areas = []
    for area in PARKING_AREAS:
        rec = latest_map.get(area["area_id"], {})
        occ = rec.get("occupied_spaces", int(area["total_spaces"] * 0.5))
        pct = rec.get("occupancy_pct", 50.0)
        areas.append(
            {
                **area,
                "current_occupied": occ,
                "available_spaces": max(0, area["total_spaces"] - occ),
                "occupancy_pct": pct,
                "predicted_future_pct": rec.get("predicted_future_pct", pct),
                "parking_status": rec.get("parking_status", "Moderate Availability"),
                "hourly_trend": trends.get(area["area_id"], []),
            }
        )

    return jsonify({"areas": areas})


@parking_bp.route("/predict", methods=["POST"])
@login_required
def predict_parking():
    try:
        raw = require_json(request.get_json(silent=True))
        area_id = str(raw.get("area_id", "P1")).strip()
        area_match = next((p for p in PARKING_AREAS if p["area_id"] == area_id), PARKING_AREAS[0])
        total_spaces = parse_int(raw, "total_spaces", default=area_match["total_spaces"], min_val=10, max_val=2000)
        current_occupied = parse_int(raw, "current_occupied", default=total_spaces // 2, min_val=0, max_val=total_spaces)
        curr_pct = round((current_occupied / max(1, total_spaces)) * 100.0, 2)
        hist_pct = parse_float(raw, "historical_occupancy_pct", default=curr_pct, min_val=0.0, max_val=100.0)
        hour = parse_int(raw, "hour", default=11, min_val=0, max_val=23)
        day_of_week = parse_int(raw, "day_of_week", default=1, min_val=0, max_val=6)
        weather = parse_weather(raw, "weather", default="Clear")
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    predictor = get_predictor()
    res = predictor.predict_parking(
        {
            "area_id": area_match["area_id"],
            "total_spaces": total_spaces,
            "current_occupied": current_occupied,
            "historical_occupancy_pct": hist_pct,
            "hour": hour,
            "day_of_week": day_of_week,
            "weather": weather,
        }
    )

    db = get_db()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        """
        INSERT INTO parking_records (
            timestamp, area_id, area_name, total_spaces, occupied_spaces,
            occupancy_pct, predicted_future_pct, predicted_future_occupied,
            parking_status, weather, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_iso,
            res["area_id"],
            res["area_name"],
            res["total_spaces"],
            res["current_occupied"],
            res["current_occupancy_pct"],
            res["predicted_future_occupancy_pct"],
            res["predicted_future_occupied"],
            res["parking_status"],
            weather,
            "live_prediction",
        ),
    )
    db.commit()
    return jsonify(res)
