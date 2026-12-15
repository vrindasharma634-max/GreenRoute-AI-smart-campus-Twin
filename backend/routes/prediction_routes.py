"""
GreenRoute AI - Traffic, Risk, Explainable AI & What-If Simulator APIs
"""

import json
from datetime import datetime
from flask import Blueprint, jsonify, request
from backend.database.db import get_db
from backend.services.auth_service import get_current_user, login_required
from backend.services.ml_service import get_predictor
from backend.utils.validators import ValidationError, parse_float, parse_int, parse_weather, require_json

prediction_bp = Blueprint("prediction_api", __name__, url_prefix="/api")


def _validate_traffic_payload(data: dict) -> dict:
    road_ref = data.get("road_id") or data.get("road_name") or "R01"
    vehicle_count = parse_int(data, "vehicle_count", default=55, min_val=0, max_val=500)
    pedestrian_count = parse_int(data, "pedestrian_count", default=70, min_val=0, max_val=800)
    average_speed = parse_float(data, "average_speed", default=22.0, min_val=1.0, max_val=100.0)
    occupancy = parse_float(data, "occupancy", default=48.0, min_val=0.0, max_val=100.0)
    visibility = parse_float(data, "visibility", default=800.0, min_val=20.0, max_val=1000.0)
    hour = parse_int(data, "hour", default=9, min_val=0, max_val=23)
    day_of_week = parse_int(data, "day_of_week", default=1, min_val=0, max_val=6)
    weather = parse_weather(data, "weather", default="Clear")
    hist_occ = parse_float(data, "historical_avg_occupancy", default=max(5.0, occupancy * 0.85), min_val=0.0, max_val=100.0)

    clean = {
        "road_id": str(road_ref),
        "vehicle_count": vehicle_count,
        "pedestrian_count": pedestrian_count,
        "average_speed": average_speed,
        "occupancy": occupancy,
        "visibility": visibility,
        "hour": hour,
        "day_of_week": day_of_week,
        "weather": weather,
        "historical_avg_occupancy": hist_occ,
    }
    if "road_type" in data and data["road_type"]:
        clean["road_type"] = str(data["road_type"])
    if "historical_incident_rate" in data and data["historical_incident_rate"] not in (None, ""):
        clean["historical_incident_rate"] = parse_float(data, "historical_incident_rate", min_val=0.0, max_val=1.0)
    return clean


@prediction_bp.route("/traffic/predict", methods=["POST"])
@login_required
def predict_traffic():
    try:
        raw = require_json(request.get_json(silent=True))
        payload = _validate_traffic_payload(raw)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    predictor = get_predictor()
    res = predictor.predict_traffic(payload, include_shap=True)

    db = get_db()
    user = get_current_user() or {"username": "system"}
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        """
        INSERT INTO prediction_history (
            created_at, username, road_id, road_name, vehicle_count, pedestrian_count,
            average_speed, occupancy, weather, visibility, hour, day_of_week,
            traffic_level, congestion_score, confidence, recommended_action, explanation_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_iso,
            user["username"],
            res["road_id"],
            res["road_name"],
            payload["vehicle_count"],
            payload["pedestrian_count"],
            payload["average_speed"],
            payload["occupancy"],
            payload["weather"],
            payload["visibility"],
            payload["hour"],
            payload["day_of_week"],
            res["traffic_level"],
            res["congestion_score"],
            res["confidence"],
            res["recommended_action"],
            res["shap_explanation"]["narrative"],
        ),
    )
    db.commit()
    return jsonify(res)


@prediction_bp.route("/risk/predict", methods=["POST"])
@login_required
def predict_risk():
    try:
        raw = require_json(request.get_json(silent=True))
        payload = _validate_traffic_payload(raw)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    predictor = get_predictor()
    res = predictor.predict_risk(payload, include_shap=True)

    db = get_db()
    user = get_current_user() or {"username": "system"}
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        """
        INSERT INTO risk_history (
            created_at, username, road_id, road_name, vehicle_count, pedestrian_count,
            average_speed, occupancy, weather, visibility, road_type,
            risk_level, risk_score, confidence, recommended_action, explanation_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_iso,
            user["username"],
            res["road_id"],
            res["road_name"],
            payload["vehicle_count"],
            payload["pedestrian_count"],
            payload["average_speed"],
            payload["occupancy"],
            payload["weather"],
            payload["visibility"],
            res["inputs"]["road_type"],
            res["risk_level"],
            res["risk_score"],
            res["confidence"],
            res["recommended_action"],
            res["shap_explanation"]["narrative"],
        ),
    )
    db.commit()
    return jsonify(res)


@prediction_bp.route("/explain", methods=["POST"])
@login_required
def explain_prediction():
    try:
        raw = require_json(request.get_json(silent=True))
        mode = str(raw.get("mode", "traffic")).lower()
        if mode not in ("traffic", "risk", "schedule"):
            raise ValidationError("Field 'mode' must be 'traffic', 'risk', or 'schedule'.")
        payload = raw if mode == "schedule" else _validate_traffic_payload(raw)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    predictor = get_predictor()
    res = predictor.explain(payload, mode=mode)
    return jsonify(res)


@prediction_bp.route("/simulator/run", methods=["POST"])
@login_required
def run_simulator():
    try:
        raw = require_json(request.get_json(silent=True))
        baseline_raw = raw.get("baseline")
        modified_raw = raw.get("modified")
        if not isinstance(baseline_raw, dict) or not isinstance(modified_raw, dict):
            raise ValidationError("Simulator requires 'baseline' and 'modified' scenario objects.")
        baseline_payload = _validate_traffic_payload(baseline_raw)
        modified_payload = _validate_traffic_payload(modified_raw)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    predictor = get_predictor()
    base_traffic = predictor.predict_traffic(baseline_payload, include_shap=True)
    base_risk = predictor.predict_risk(baseline_payload, include_shap=False)

    mod_traffic = predictor.predict_traffic(modified_payload, include_shap=True)
    mod_risk = predictor.predict_risk(modified_payload, include_shap=True)

    delta_cong = round(mod_traffic["congestion_score"] - base_traffic["congestion_score"], 2)
    delta_risk = round(mod_risk["risk_score"] - base_risk["risk_score"], 2)

    # Compare SHAP feature impacts between baseline and modified
    base_shap_map = {f["feature"]: f["shap_value"] for f in base_traffic["shap_explanation"]["factors"]}
    mod_shap_deltas = []
    for f in mod_traffic["shap_explanation"]["factors"]:
        b_val = base_shap_map.get(f["feature"], 0.0)
        mod_shap_deltas.append(
            {
                "feature": f["feature"],
                "label": f["label"],
                "baseline_shap": round(b_val, 4),
                "modified_shap": f["shap_value"],
                "delta_shap": round(f["shap_value"] - b_val, 4),
                "input_value": f["input_value"],
            }
        )
    mod_shap_deltas.sort(key=lambda x: abs(x["delta_shap"]), reverse=True)

    db = get_db()
    user = get_current_user() or {"username": "system"}
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        """
        INSERT INTO simulation_history (
            created_at, username, road_id, road_name,
            baseline_traffic_level, modified_traffic_level,
            baseline_congestion, modified_congestion,
            baseline_risk, modified_risk, delta_congestion, delta_risk, scenario_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_iso,
            user["username"],
            mod_traffic["road_id"],
            mod_traffic["road_name"],
            base_traffic["traffic_level"],
            mod_traffic["traffic_level"],
            base_traffic["congestion_score"],
            mod_traffic["congestion_score"],
            base_risk["risk_level"],
            mod_risk["risk_level"],
            delta_cong,
            delta_risk,
            json.dumps({"baseline": baseline_payload, "modified": modified_payload}),
        ),
    )
    db.commit()

    return jsonify(
        {
            "baseline": {"traffic": base_traffic, "risk": base_risk},
            "modified": {"traffic": mod_traffic, "risk": mod_risk},
            "deltas": {
                "congestion_score_delta": delta_cong,
                "risk_score_delta": delta_risk,
                "traffic_level_changed": base_traffic["traffic_level"] != mod_traffic["traffic_level"],
                "risk_level_changed": base_risk["risk_level"] != mod_risk["risk_level"],
            },
            "shap_delta_comparison": mod_shap_deltas[:8],
            "recommendation": (
                f"{mod_traffic['recommended_action']} Safety guidance: {mod_risk['recommended_action']}"
            ),
        }
    )


@prediction_bp.route("/predictions/history", methods=["GET"])
@login_required
def get_prediction_history():
    db = get_db()
    traffic_hist = [
        dict(r)
        for r in db.execute("SELECT * FROM prediction_history ORDER BY id DESC LIMIT 20").fetchall()
    ]
    risk_hist = [
        dict(r)
        for r in db.execute("SELECT * FROM risk_history ORDER BY id DESC LIMIT 20").fetchall()
    ]
    return jsonify({"traffic_history": traffic_hist, "risk_history": risk_hist})
