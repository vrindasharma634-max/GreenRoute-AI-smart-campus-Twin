"""
GreenRoute AI - Analytics, Model Metrics & CSV Export APIs
"""

import csv
import io
from flask import Blueprint, Response, jsonify, request
from backend.database.db import get_db
from backend.services.auth_service import login_required
from backend.services.ml_service import get_predictor

analytics_bp = Blueprint("analytics_api", __name__, url_prefix="/api")


def _build_filter_clause(args) -> tuple[str, list]:
    clauses = ["1=1"]
    params = []

    road_id = args.get("road_id", "").strip()
    date_val = args.get("date", "").strip()
    time_period = args.get("time_period", "").strip().lower()
    traffic_level = args.get("traffic_level", "").strip()

    if road_id:
        clauses.append("road_id = ?")
        params.append(road_id)
    if date_val:
        clauses.append("timestamp LIKE ?")
        params.append(f"{date_val}%")
    if traffic_level:
        clauses.append("traffic_level = ?")
        params.append(traffic_level)
    if time_period == "morning":
        clauses.append("hour BETWEEN 6 AND 11")
    elif time_period == "afternoon":
        clauses.append("hour BETWEEN 12 AND 16")
    elif time_period == "evening":
        clauses.append("hour BETWEEN 17 AND 21")
    elif time_period == "night":
        clauses.append("(hour >= 22 OR hour <= 5)")

    return " AND ".join(clauses), params


@analytics_bp.route("/analytics", methods=["GET"])
@login_required
def get_analytics():
    db = get_db()
    where_sql, params = _build_filter_clause(request.args)

    # Hourly traffic & risk trend
    hourly = [
        dict(r)
        for r in db.execute(
            f"""
            SELECT hour,
                   ROUND(AVG(congestion_score), 2) AS avg_congestion,
                   ROUND(AVG(risk_score), 2) AS avg_risk,
                   ROUND(AVG(vehicle_count), 1) AS avg_vehicles,
                   ROUND(AVG(pedestrian_count), 1) AS avg_pedestrians,
                   COUNT(*) AS samples
            FROM traffic_records
            WHERE {where_sql}
            GROUP BY hour
            ORDER BY hour
            """,
            params,
        ).fetchall()
    ]

    # Congestion frequency
    cong_freq = [
        dict(r)
        for r in db.execute(
            f"SELECT traffic_level, COUNT(*) AS count FROM traffic_records WHERE {where_sql} GROUP BY traffic_level",
            params,
        ).fetchall()
    ]

    # Risk frequency
    risk_freq = [
        dict(r)
        for r in db.execute(
            f"SELECT risk_level, COUNT(*) AS count FROM traffic_records WHERE {where_sql} GROUP BY risk_level",
            params,
        ).fetchall()
    ]

    # Road-wise comparison
    road_cmp = [
        dict(r)
        for r in db.execute(
            f"""
            SELECT road_id, road_name,
                   ROUND(AVG(congestion_score), 2) AS avg_congestion,
                   ROUND(AVG(risk_score), 2) AS avg_risk,
                   ROUND(AVG(vehicle_count), 1) AS avg_vehicles,
                   ROUND(AVG(average_speed), 1) AS avg_speed,
                   SUM(is_anomaly) AS anomalies
            FROM traffic_records
            WHERE {where_sql}
            GROUP BY road_id, road_name
            ORDER BY avg_congestion DESC
            """,
            params,
        ).fetchall()
    ]

    # Anomaly trend by severity
    anom_trend = [
        dict(r)
        for r in db.execute(
            "SELECT severity, COUNT(*) AS count FROM anomaly_records WHERE is_anomaly = 1 GROUP BY severity"
        ).fetchall()
    ]

    # Parking summary
    parking_cmp = [
        dict(r)
        for r in db.execute(
            """
            SELECT area_id, area_name,
                   ROUND(AVG(occupancy_pct), 1) AS avg_occupancy_pct,
                   ROUND(MAX(occupancy_pct), 1) AS peak_occupancy_pct
            FROM parking_records
            GROUP BY area_id, area_name
            ORDER BY avg_occupancy_pct DESC
            """
        ).fetchall()
    ]

    # Available filter dates
    dates = [
        r[0]
        for r in db.execute(
            "SELECT DISTINCT SUBSTR(timestamp, 1, 10) AS dt FROM traffic_records ORDER BY dt DESC LIMIT 15"
        ).fetchall()
    ]

    return jsonify(
        {
            "hourly_trends": hourly,
            "congestion_frequency": cong_freq,
            "risk_frequency": risk_freq,
            "road_comparison": road_cmp,
            "anomaly_trends": anom_trend,
            "parking_comparison": parking_cmp,
            "available_dates": dates,
        }
    )


@analytics_bp.route("/analytics/export", methods=["GET"])
@login_required
def export_analytics_csv():
    db = get_db()
    where_sql, params = _build_filter_clause(request.args)
    rows = db.execute(
        f"""
        SELECT timestamp, road_id, road_name, vehicle_count, pedestrian_count,
               average_speed, occupancy, weather, visibility, hour,
               congestion_score, traffic_level, risk_score, risk_level, is_anomaly
        FROM traffic_records
        WHERE {where_sql}
        ORDER BY timestamp DESC
        LIMIT 2500
        """,
        params,
    ).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "timestamp",
            "road_id",
            "road_name",
            "vehicle_count",
            "pedestrian_count",
            "average_speed",
            "occupancy",
            "weather",
            "visibility",
            "hour",
            "congestion_score",
            "traffic_level",
            "risk_score",
            "risk_level",
            "is_anomaly",
        ]
    )
    for r in rows:
        writer.writerow(list(r))

    csv_bytes = output.getvalue()
    return Response(
        csv_bytes,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=greenroute_traffic_analytics.csv"},
    )


@analytics_bp.route("/model/metrics", methods=["GET"])
@login_required
def get_model_metrics():
    predictor = get_predictor()
    return jsonify(predictor.get_evaluation_report())
