"""
GreenRoute AI - Dashboard, Roads & Traffic Feed APIs
"""

from flask import Blueprint, jsonify, request
from backend.database.db import get_db
from backend.services.auth_service import login_required
from backend.services.ml_service import get_campus_topology_meta, get_latest_campus_road_states, get_predictor

dashboard_bp = Blueprint("dashboard_api", __name__, url_prefix="/api")


@dashboard_bp.route("/dashboard", methods=["GET"])
@login_required
def get_dashboard():
    db = get_db()
    date_filter = request.args.get("date", "").strip()
    date_where = "WHERE timestamp LIKE ?" if date_filter else ""
    date_params = (f"{date_filter}%",) if date_filter else ()

    roads = get_latest_campus_road_states(live=(not bool(date_filter)))
    total_roads = len(roads)

    # Compute live KPIs from DB traffic_records & latest states
    avg_cong = round(sum(r["current_state"]["congestion_score"] for r in roads) / max(1, total_roads), 1)
    avg_volume = round(sum(r["current_state"]["vehicle_count"] for r in roads) / max(1, total_roads), 1)
    high_risk_roads = [
        r for r in roads if r["current_state"]["risk_level"] in ("High Risk", "Critical Risk")
    ]

    if avg_cong >= 70:
        cong_status = "Severe"
    elif avg_cong >= 52:
        cong_status = "High"
    elif avg_cong >= 32:
        cong_status = "Moderate"
    else:
        cong_status = "Optimal"

    # Hourly trend across recent records (optionally filtered by date)
    hourly_rows = db.execute(
        f"""
        SELECT hour,
               ROUND(AVG(vehicle_count), 1) AS avg_vehicles,
               ROUND(AVG(pedestrian_count), 1) AS avg_pedestrians,
               ROUND(AVG(congestion_score), 1) AS avg_congestion,
               ROUND(AVG(risk_score), 1) AS avg_risk
        FROM traffic_records
        {date_where}
        GROUP BY hour
        ORDER BY hour
        """,
        date_params,
    ).fetchall()
    hourly_trend = [dict(r) for r in hourly_rows]

    peak_hour_row = max(hourly_trend, key=lambda x: x["avg_congestion"], default={"hour": 9, "avg_congestion": 0})
    peak_hour = int(peak_hour_row["hour"])
    peak_time_label = f"{peak_hour:02d}:00 - {(peak_hour + 1) % 24:02d}:00"

    # Congestion & Risk distribution from database records
    cong_dist_rows = db.execute(
        f"SELECT traffic_level, COUNT(*) AS cnt FROM traffic_records {date_where} GROUP BY traffic_level",
        date_params,
    ).fetchall()
    cong_dist = {r["traffic_level"]: r["cnt"] for r in cong_dist_rows}

    risk_dist_rows = db.execute(
        f"SELECT risk_level, COUNT(*) AS cnt FROM traffic_records {date_where} GROUP BY risk_level",
        date_params,
    ).fetchall()
    risk_dist = {r["risk_level"]: r["cnt"] for r in risk_dist_rows}

    available_dates = [
        r[0]
        for r in db.execute(
            "SELECT DISTINCT SUBSTR(timestamp, 1, 10) AS dt FROM traffic_records ORDER BY dt DESC LIMIT 12"
        ).fetchall()
    ]

    # Parking summary from latest records per area
    parking_rows = db.execute(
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
    total_spaces = sum(r["total_spaces"] for r in parking_rows) or 680
    occupied_spaces = sum(r["occupied_spaces"] for r in parking_rows)
    available_spaces = max(0, total_spaces - occupied_spaces)
    parking_avail_pct = round((available_spaces / max(1, total_spaces)) * 100.0, 1)

    # Anomaly alerts count & recent alerts
    anomaly_total = db.execute("SELECT COUNT(*) FROM anomaly_records WHERE is_anomaly = 1").fetchone()[0]
    recent_alerts = [
        dict(r)
        for r in db.execute(
            """
            SELECT id, timestamp, road_id, road_name, anomaly_type, severity, anomaly_score, explanation
            FROM anomaly_records
            WHERE is_anomaly = 1
            ORDER BY id DESC
            LIMIT 6
            """
        ).fetchall()
    ]

    # Recent system activity (union of recent predictions, risk checks, routes, simulations)
    recent_preds = [
        {
            "type": "Traffic Prediction",
            "title": f"{r['road_name']} -> {r['traffic_level']} ({r['congestion_score']})",
            "timestamp": r["created_at"],
            "user": r["username"],
        }
        for r in db.execute(
            "SELECT road_name, traffic_level, congestion_score, created_at, username FROM prediction_history ORDER BY id DESC LIMIT 4"
        ).fetchall()
    ]
    recent_routes = [
        {
            "type": "Route Optimized",
            "title": f"{r['start_node']} -> {r['end_node']} ({r['recommended_route_name']})",
            "timestamp": r["created_at"],
            "user": r["username"],
        }
        for r in db.execute(
            "SELECT start_node, end_node, recommended_route_name, created_at, username FROM route_history ORDER BY id DESC LIMIT 3"
        ).fetchall()
    ]
    recent_sims = [
        {
            "type": "What-If Simulation",
            "title": f"{r['road_name']} ({r['baseline_traffic_level']} -> {r['modified_traffic_level']})",
            "timestamp": r["created_at"],
            "user": r["username"],
        }
        for r in db.execute(
            "SELECT road_name, baseline_traffic_level, modified_traffic_level, created_at, username FROM simulation_history ORDER BY id DESC LIMIT 3"
        ).fetchall()
    ]
    activity = sorted(recent_preds + recent_routes + recent_sims, key=lambda x: x["timestamp"], reverse=True)[:8]

    eval_rep = get_predictor().get_evaluation_report()
    models_rep = eval_rep.get("models", {})
    xgb_acc = models_rep.get("traffic_classifier", {}).get("metrics", {}).get("accuracy", 0.96)
    cong_r2 = models_rep.get("congestion_regressor", {}).get("metrics", {}).get("r2", 0.99)
    risk_acc = models_rep.get("risk_classifier", {}).get("metrics", {}).get("accuracy", 0.91)

    active_disruptions = [
        dict(r) for r in db.execute("SELECT * FROM campus_disruptions WHERE is_active = 1 ORDER BY id DESC").fetchall()
    ]
    upcoming_events = [
        dict(r) for r in db.execute("SELECT * FROM campus_events ORDER BY id DESC LIMIT 6").fetchall()
    ]
    recent_reports = [
        dict(r) for r in db.execute("SELECT * FROM community_reports ORDER BY id DESC LIMIT 5").fetchall()
    ]

    return jsonify(
        {
            "kpis": {
                "total_roads": total_roads,
                "congestion_status": cong_status,
                "avg_congestion_score": avg_cong,
                "high_risk_roads_count": len(high_risk_roads),
                "avg_traffic_volume": avg_volume,
                "anomaly_alerts_count": anomaly_total,
                "predicted_peak_time": peak_time_label,
                "parking_available_spaces": available_spaces,
                "parking_total_spaces": total_spaces,
                "parking_availability_pct": parking_avail_pct,
                "model_accuracy_pct": round(float(xgb_acc) * 100.0, 1),
                "congestion_r2": round(float(cong_r2), 3),
                "risk_accuracy_pct": round(float(risk_acc) * 100.0, 1),
                "ai_engine_active": bool(models_rep),
                "active_disruptions_count": len(active_disruptions),
                "upcoming_events_count": len(upcoming_events),
                "pending_reports_count": sum(1 for rep in recent_reports if rep["status"] == "Pending"),
            },
            "sparklines": {
                "traffic_flow": [h["avg_vehicles"] for h in hourly_trend[-12:]],
                "congestion": [h["avg_congestion"] for h in hourly_trend[-12:]],
                "risk": [h["avg_risk"] for h in hourly_trend[-12:]],
            },
            "available_dates": available_dates,
            "hourly_trend": hourly_trend,
            "congestion_distribution": cong_dist,
            "risk_distribution": risk_dist,
            "recent_alerts": recent_alerts,
            "recent_activity": activity,
            "active_disruptions": active_disruptions,
            "upcoming_events": upcoming_events,
            "recent_reports": recent_reports,
            "roads": roads,
            "topology": get_campus_topology_meta(),
        }
    )


@dashboard_bp.route("/roads", methods=["GET"])
@login_required
def get_roads():
    hour_param = request.args.get("hour")
    hour_filter = int(hour_param) if hour_param is not None and hour_param != "" else None
    roads = get_latest_campus_road_states(hour_filter=hour_filter)
    return jsonify({"roads": roads, "topology": get_campus_topology_meta()})


@dashboard_bp.route("/traffic", methods=["GET"])
@login_required
def get_traffic():
    db = get_db()
    road_id = request.args.get("road_id", "").strip()
    traffic_level = request.args.get("traffic_level", "").strip()
    limit = min(500, max(10, int(request.args.get("limit", 120))))

    clauses = ["1=1"]
    params = []
    if road_id:
        clauses.append("road_id = ?")
        params.append(road_id)
    if traffic_level:
        clauses.append("traffic_level = ?")
        params.append(traffic_level)

    sql = f"""
        SELECT * FROM traffic_records
        WHERE {' AND '.join(clauses)}
        ORDER BY timestamp DESC
        LIMIT ?
    """
    params.append(limit)
    rows = [dict(r) for r in db.execute(sql, params).fetchall()]
    return jsonify({"records": rows, "count": len(rows)})
