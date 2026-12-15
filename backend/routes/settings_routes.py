"""
GreenRoute AI - Configuration & Settings APIs
"""

import json
from datetime import datetime
from flask import Blueprint, jsonify, request
from backend.database.db import get_db
from backend.services.auth_service import login_required
from backend.utils.validators import ValidationError, parse_float, parse_int, require_json
from config import Config

settings_bp = Blueprint("settings_api", __name__, url_prefix="/api/settings")


@settings_bp.route("", methods=["GET"])
@login_required
def get_settings():
    db = get_db()
    rows = db.execute("SELECT key, value, updated_at FROM app_settings").fetchall()
    parsed = {}
    for r in rows:
        try:
            parsed[r["key"]] = json.loads(r["value"])
        except ValueError:
            parsed[r["key"]] = r["value"]

    return jsonify(
        {
            "settings": parsed,
            "app_info": {
                "app_name": Config.APP_NAME,
                "version": Config.APP_VERSION,
                "network_label": Config.DEMO_NETWORK_LABEL,
                "dataset_disclosure": Config.DATASET_DISCLOSURE,
                "google_maps_live": bool(Config.GOOGLE_MAPS_API_KEY),
            },
        }
    )


@settings_bp.route("", methods=["PUT"])
@login_required
def update_settings():
    try:
        raw = require_json(request.get_json(silent=True))
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    db = get_db()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        if "route_weights" in raw and isinstance(raw["route_weights"], dict):
            rw = raw["route_weights"]
            clean_rw = {
                "distance": parse_float(rw, "distance", default=0.25, min_val=0.0, max_val=1.0),
                "congestion": parse_float(rw, "congestion", default=0.30, min_val=0.0, max_val=1.0),
                "risk": parse_float(rw, "risk", default=0.30, min_val=0.0, max_val=1.0),
                "pedestrian_conflict": parse_float(rw, "pedestrian_conflict", default=0.15, min_val=0.0, max_val=1.0),
            }
            if sum(clean_rw.values()) <= 0:
                raise ValidationError("At least one route weight must be greater than 0.")
            db.execute(
                "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
                ("route_weights", json.dumps(clean_rw), now_iso),
            )

        if "prediction_settings" in raw and isinstance(raw["prediction_settings"], dict):
            ps = raw["prediction_settings"]
            clean_ps = {
                "congestion_alert_threshold": parse_int(ps, "congestion_alert_threshold", default=65, min_val=20, max_val=95),
                "risk_alert_threshold": parse_int(ps, "risk_alert_threshold", default=55, min_val=20, max_val=95),
                "auto_log_predictions": bool(ps.get("auto_log_predictions", True)),
                "enable_shap_explanations": bool(ps.get("enable_shap_explanations", True)),
            }
            db.execute(
                "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
                ("prediction_settings", json.dumps(clean_ps), now_iso),
            )

        if "dashboard_preferences" in raw and isinstance(raw["dashboard_preferences"], dict):
            dp = raw["dashboard_preferences"]
            clean_dp = {
                "default_hour": parse_int(dp, "default_hour", default=9, min_val=0, max_val=23),
                "default_weather": str(dp.get("default_weather", "Clear")),
                "map_default_view": str(dp.get("map_default_view", "traffic")),
                "refresh_interval_sec": parse_int(dp, "refresh_interval_sec", default=60, min_val=15, max_val=300),
            }
            db.execute(
                "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
                ("dashboard_preferences", json.dumps(clean_dp), now_iso),
            )
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    db.commit()
    return get_settings()
