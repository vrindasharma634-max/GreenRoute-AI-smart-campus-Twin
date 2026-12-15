"""
GreenRoute AI - Traffic Anomaly Detection APIs (Isolation Forest)
"""

from datetime import datetime
from flask import Blueprint, jsonify, request
from backend.database.db import get_db
from backend.services.auth_service import login_required
from backend.services.ml_service import get_predictor
from backend.utils.validators import ValidationError, parse_float, parse_int, require_json

anomaly_bp = Blueprint("anomaly_api", __name__, url_prefix="/api/anomaly")


@anomaly_bp.route("/detect", methods=["POST"])
@login_required
def detect_anomaly():
    try:
        raw = require_json(request.get_json(silent=True))
        payload = {
            "road_id": str(raw.get("road_id") or raw.get("road_name") or "R01"),
            "vehicle_count": parse_int(raw, "vehicle_count", default=60, min_val=0, max_val=500),
            "pedestrian_count": parse_int(raw, "pedestrian_count", default=70, min_val=0, max_val=800),
            "average_speed": parse_float(raw, "average_speed", default=22.0, min_val=0.5, max_val=100.0),
            "occupancy": parse_float(raw, "occupancy", default=45.0, min_val=0.0, max_val=100.0),
            "visibility": parse_float(raw, "visibility", default=800.0, min_val=10.0, max_val=1000.0),
            "hour": parse_int(raw, "hour", default=9, min_val=0, max_val=23),
            "historical_avg_occupancy": parse_float(raw, "historical_avg_occupancy", default=35.0, min_val=0.0, max_val=100.0),
        }
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    predictor = get_predictor()
    res = predictor.detect_anomaly(payload)

    db = get_db()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        """
        INSERT INTO anomaly_records (
            timestamp, road_id, road_name, vehicle_count, pedestrian_count,
            average_speed, occupancy, anomaly_score, anomaly_type, severity,
            is_anomaly, explanation, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_iso,
            res["road_id"],
            res["road_name"],
            payload["vehicle_count"],
            payload["pedestrian_count"],
            payload["average_speed"],
            payload["occupancy"],
            res["anomaly_score"],
            res["anomaly_type"],
            res["severity"],
            1 if res["is_anomaly"] else 0,
            res["explanation"],
            "live_check",
        ),
    )
    db.commit()
    return jsonify(res)


@anomaly_bp.route("/history", methods=["GET"])
@login_required
def anomaly_history():
    db = get_db()
    road_id = request.args.get("road_id", "").strip()
    date_prefix = request.args.get("date", "").strip()
    anomaly_type = request.args.get("anomaly_type", "").strip()
    severity = request.args.get("severity", "").strip()
    only_anomalies = request.args.get("only_anomalies", "false").lower() == "true"

    clauses = ["1=1"]
    params = []
    if road_id:
        clauses.append("road_id = ?")
        params.append(road_id)
    if date_prefix:
        clauses.append("timestamp LIKE ?")
        params.append(f"{date_prefix}%")
    if anomaly_type:
        clauses.append("anomaly_type = ?")
        params.append(anomaly_type)
    if severity:
        clauses.append("severity = ?")
        params.append(severity)
    if only_anomalies:
        clauses.append("is_anomaly = 1")

    rows = [
        dict(r)
        for r in db.execute(
            f"SELECT * FROM anomaly_records WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT 100",
            params,
        ).fetchall()
    ]

    sev_counts: dict[str, int] = {}
    road_counts: dict[str, int] = {}
    date_counts: dict[str, int] = {}
    for r in rows:
        sev = r["severity"]
        sev_counts[sev] = sev_counts.get(sev, 0) + 1
        if r["is_anomaly"] == 1:
            rname = r["road_name"]
            road_counts[rname] = road_counts.get(rname, 0) + 1
            day_key = str(r["timestamp"])[:10]
            date_counts[day_key] = date_counts.get(day_key, 0) + 1

    road_dist = [{"road_name": k, "count": v} for k, v in sorted(road_counts.items(), key=lambda x: x[1], reverse=True)[:8]]
    timeline = [{"date": k, "count": v} for k, v in sorted(date_counts.items())]

    summary = {
        "total_records": len(rows),
        "anomaly_count": sum(1 for r in rows if r["is_anomaly"] == 1),
        "normal_count": sum(1 for r in rows if r["is_anomaly"] == 0),
        "severity_distribution": sev_counts,
        "road_distribution": road_dist,
        "timeline": timeline,
    }
    return jsonify({"records": rows, "summary": summary})
