"""
GreenRoute AI - Unified Model Loader & Inference Engine

Loads persisted joblib model bundles from `ml/models/`, runs real ML
inference, invokes SHAP TreeExplainer for local & global explanations,
and computes transparent anomaly & parking predictions.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.campus_network import PARKING_AREAS, get_campus_roads
from ml.explainability.shap_explainer import ShapExplanationEngine
from ml.preprocessing.pipelines import FEATURE_DISPLAY_NAMES

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def _recommended_traffic_action(level: str, score: float, weather: str, ped_count: int) -> str:
    actions = []
    if level in ("High", "Severe"):
        actions.append("Divert through-traffic via Perimeter/Bypass routes and extend green signal phase.")
    elif level == "Medium":
        actions.append("Monitor junction flow and advise shuttle operators of moderate slowdown.")
    else:
        actions.append("Maintain standard signal timing; corridor operates smoothly.")

    if ped_count >= 130:
        actions.append("Activate pedestrian crossing priority and campus marshals.")
    if weather in ("Heavy Rain", "Fog"):
        actions.append(f"Enable low-visibility ({weather}) advisory signage and reduce posted speed.")
    return " ".join(actions)


def _recommended_risk_action(risk_level: str, weather: str, ped_count: int, speed: float) -> str:
    if risk_level == "Critical Risk":
        base = "Immediate intervention: restrict non-essential vehicle entry, deploy traffic marshals, and reroute campus shuttles."
    elif risk_level == "High Risk":
        base = "High safety alert: enforce 15 km/h speed calming, activate flashing crosswalk beacons, and recommend alternate corridors."
    elif risk_level == "Moderate Risk":
        base = "Advisory caution: monitor pedestrian-vehicle overlap and notify campus security patrol."
    else:
        base = "Safe operating state: routine automated monitoring active."

    extras = []
    if weather in ("Heavy Rain", "Fog"):
        extras.append(f"Issue {weather} braking-distance warning.")
    if ped_count >= 120 and speed >= 22:
        extras.append("High speed near dense pedestrian zone detected.")
    return f"{base} {' '.join(extras)}".strip()


class GreenRoutePredictor:
    """Singleton-friendly wrapper over all trained GreenRoute AI models."""

    def __init__(self, model_dir: Path | None = None):
        self.model_dir = model_dir or MODEL_DIR
        self._bundles: dict[str, dict] = {}
        self._roads_by_id = {r["road_id"]: r for r in get_campus_roads()}
        self._roads_by_name = {r["road_name"].lower(): r for r in self._roads_by_id.values()}
        self._parking_by_id = {p["area_id"]: p for p in PARKING_AREAS}
        self.explainer = ShapExplanationEngine()
        self._load_models()

    def _load_models(self) -> None:
        files = {
            "traffic_classifier": "traffic_classifier.joblib",
            "congestion_regressor": "congestion_regressor.joblib",
            "risk_classifier": "risk_classifier.joblib",
            "anomaly_detector": "anomaly_detector.joblib",
            "parking_regressor": "parking_regressor.joblib",
            "schedule_demand_regressor": "schedule_demand_regressor.joblib",
            "schedule_crowd_classifier": "schedule_crowd_classifier.joblib",
        }
        for key, fname in files.items():
            path = self.model_dir / fname
            if not path.exists():
                raise FileNotFoundError(f"Trained model artifact missing: {path}. Run scripts/train_models.py.")
            self._bundles[key] = joblib.load(path)

    def get_evaluation_report(self) -> dict:
        report_path = self.model_dir / "evaluation_report.json"
        if report_path.exists():
            return json.loads(report_path.read_text())
        return {}

    def resolve_road(self, road_id_or_name: str | None) -> dict:
        if road_id_or_name:
            key = str(road_id_or_name).strip()
            if key in self._roads_by_id:
                return self._roads_by_id[key]
            if key.lower() in self._roads_by_name:
                return self._roads_by_name[key.lower()]
        return next(iter(self._roads_by_id.values()))

    def _enrich_traffic_features(self, payload: dict) -> tuple[dict, dict]:
        road = self.resolve_road(payload.get("road_id") or payload.get("road_name"))
        dow = int(payload.get("day_of_week", 1))
        is_weekend = int(payload.get("is_weekend", 1 if dow >= 5 else 0))
        occ = float(payload.get("occupancy", 45.0))
        hist_occ = float(payload.get("historical_avg_occupancy", max(5.0, occ * 0.85)))

        features = {
            "vehicle_count": float(payload.get("vehicle_count", 45)),
            "pedestrian_count": float(payload.get("pedestrian_count", 60)),
            "average_speed": float(payload.get("average_speed", 24.0)),
            "occupancy": occ,
            "visibility": float(payload.get("visibility", 800.0)),
            "hour": int(payload.get("hour", 9)),
            "day_of_week": dow,
            "is_weekend": is_weekend,
            "speed_limit": float(payload.get("speed_limit", road["speed_limit"])),
            "lanes": float(payload.get("lanes", road["lanes"])),
            "pedestrian_zone": float(payload.get("pedestrian_zone", road["pedestrian_zone"])),
            "historical_avg_occupancy": hist_occ,
            "historical_incident_rate": float(payload.get("historical_incident_rate", road["historical_incident_rate"])),
            "weather": str(payload.get("weather", "Clear")),
            "road_type": str(payload.get("road_type", road["road_type"])),
        }
        return road, features

    def predict_traffic(self, payload: dict, include_shap: bool = True) -> dict:
        road, feat = self._enrich_traffic_features(payload)
        clf_bundle = self._bundles["traffic_classifier"]
        reg_bundle = self._bundles["congestion_regressor"]

        df_in = pd.DataFrame([{f: feat[f] for f in clf_bundle["all_features"]}])
        X_in = clf_bundle["preprocessor"].transform(df_in)

        probs = clf_bundle["model"].predict_proba(X_in)[0]
        pred_idx = int(np.argmax(probs))
        classes = clf_bundle["classes"]
        pred_level = classes[pred_idx]
        confidence = float(probs[pred_idx])

        cong_score = float(np.clip(reg_bundle["model"].predict(X_in)[0], 0.0, 100.0))

        condition_map = {
            "Low": "Free-flowing campus traffic",
            "Medium": "Moderate build-up near crossings",
            "High": "Heavy congestion and queue formation",
            "Severe": "Severe bottleneck / gridlock risk",
        }

        result = {
            "road_id": road["road_id"],
            "road_name": road["road_name"],
            "traffic_level": pred_level,
            "congestion_score": round(cong_score, 2),
            "estimated_condition": condition_map.get(pred_level, "Moderate"),
            "confidence": round(confidence, 4),
            "confidence_note": "Estimated from XGBoost class softmax probabilities on synthetic training distribution.",
            "class_probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
            "recommended_action": _recommended_traffic_action(
                pred_level, cong_score, feat["weather"], int(feat["pedestrian_count"])
            ),
            "model_used": clf_bundle["model_name"],
            "score_model_used": reg_bundle["model_name"],
            "inputs": feat,
        }

        if include_shap:
            # Explain continuous congestion score via SHAP TreeExplainer (exact additive points)
            # AND provide classifier SHAP if requested
            shap_cong = self.explainer.explain_prediction(
                bundle_key="congestion_regressor",
                bundle=reg_bundle,
                raw_input=feat,
                target_class_idx=None,
                predicted_label=f"{pred_level} ({cong_score:.1f}/100)",
                domain="traffic",
            )
            result["shap_explanation"] = shap_cong

        return result

    def predict_risk(self, payload: dict, include_shap: bool = True) -> dict:
        road, feat = self._enrich_traffic_features(payload)
        risk_bundle = self._bundles["risk_classifier"]

        df_in = pd.DataFrame([{f: feat[f] for f in risk_bundle["all_features"]}])
        X_in = risk_bundle["preprocessor"].transform(df_in)

        probs = risk_bundle["model"].predict_proba(X_in)[0]
        pred_idx = int(np.argmax(probs))
        classes = risk_bundle["classes"]
        pred_risk = classes[pred_idx]

        # Calibrated expected risk score from class probability midpoints [12, 33, 51, 78]
        midpoints = np.array([12.0, 33.0, 51.0, 78.0])
        risk_score = float(np.clip(np.dot(probs, midpoints), 0.0, 100.0))

        result = {
            "road_id": road["road_id"],
            "road_name": road["road_name"],
            "risk_level": pred_risk,
            "risk_score": round(risk_score, 2),
            "confidence": round(float(probs[pred_idx]), 4),
            "class_probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
            "recommended_action": _recommended_risk_action(
                pred_risk, feat["weather"], int(feat["pedestrian_count"]), feat["average_speed"]
            ),
            "model_used": risk_bundle["model_name"],
            "synthetic_disclaimer": (
                "Risk model is trained on simulated campus safety scenarios (not validated on real-world police accident records)."
            ),
            "inputs": feat,
        }

        if include_shap:
            result["shap_explanation"] = self.explainer.explain_prediction(
                bundle_key="risk_classifier",
                bundle=risk_bundle,
                raw_input=feat,
                target_class_idx=pred_idx,
                predicted_label=pred_risk,
                domain="risk",
            )

        return result

    def explain(self, payload: dict, mode: str = "traffic") -> dict:
        if mode == "schedule":
            res = self.predict_schedule_mobility(payload, include_shap=True)
            return {
                "mode": "schedule",
                "prediction": {
                    "road_id": res["road_id"],
                    "road_name": res["road_name"],
                    "label": res["crowd_level"],
                    "score": res["expected_pedestrian_demand"],
                    "confidence": res["confidence"],
                },
                "explanation": res["shap_explanation"],
            }
        if mode == "risk":
            res = self.predict_risk(payload, include_shap=True)
            return {
                "mode": "risk",
                "prediction": {
                    "road_id": res["road_id"],
                    "road_name": res["road_name"],
                    "label": res["risk_level"],
                    "score": res["risk_score"],
                    "confidence": res["confidence"],
                },
                "explanation": res["shap_explanation"],
            }

        res = self.predict_traffic(payload, include_shap=True)
        return {
            "mode": "traffic",
            "prediction": {
                "road_id": res["road_id"],
                "road_name": res["road_name"],
                "label": res["traffic_level"],
                "score": res["congestion_score"],
                "confidence": res["confidence"],
            },
            "explanation": res["shap_explanation"],
        }

    def detect_anomaly(self, payload: dict) -> dict:
        road, feat = self._enrich_traffic_features(payload)
        anom_bundle = self._bundles["anomaly_detector"]
        feats = anom_bundle["features"]
        df_in = pd.DataFrame([{f: feat[f] for f in feats}])
        X_in = anom_bundle["preprocessor"].transform(df_in)

        raw_pred = int(anom_bundle["model"].predict(X_in)[0])  # -1 anomaly, 1 normal
        decision = float(anom_bundle["model"].decision_function(X_in)[0])
        is_anomaly = raw_pred == -1
        # Higher anomaly_score in [0, 1+] means more unusual
        anomaly_score = round(float(max(0.0, 0.5 - decision)), 4)

        stats = anom_bundle["feature_stats"]
        deviations = []
        for f in feats:
            val = float(feat[f])
            mean = stats[f]["mean"]
            std = stats[f]["std"]
            z = (val - mean) / std
            deviations.append(
                {
                    "feature": f,
                    "label": FEATURE_DISPLAY_NAMES.get(f, f),
                    "value": round(val, 2),
                    "baseline_mean": round(mean, 2),
                    "z_score": round(z, 2),
                }
            )
        deviations.sort(key=lambda d: abs(d["z_score"]), reverse=True)
        top_devs = [d for d in deviations if abs(d["z_score"]) >= 1.5][:3]

        if is_anomaly:
            if feat["average_speed"] < 11 and feat["occupancy"] > 70:
                anomaly_type = "Sudden Bottleneck / Stall"
            elif feat["pedestrian_count"] > 190:
                anomaly_type = "Pedestrian Surge"
            elif feat["average_speed"] < 10:
                anomaly_type = "Speed Drop Incident"
            else:
                anomaly_type = "Multivariate Outlier"

            severity = "Critical" if anomaly_score > 0.62 else ("High" if anomaly_score > 0.53 else "Moderate")
            if top_devs:
                reasons = ", ".join(
                    f"{d['label']} ({d['value']} vs avg {d['baseline_mean']}, z={d['z_score']:+.1f})"
                    for d in top_devs
                )
                reason_text = f"Flagged as unusual ({anomaly_type}) due to {reasons}."
            else:
                reason_text = f"Flagged by Isolation Forest multivariate split depth (score={anomaly_score:.3f})."
        else:
            anomaly_type = "Normal"
            severity = "Normal"
            reason_text = "Traffic feature combination lies within expected campus operating distribution."

        return {
            "road_id": road["road_id"],
            "road_name": road["road_name"],
            "is_anomaly": is_anomaly,
            "status": "Anomaly Detected" if is_anomaly else "Normal",
            "anomaly_type": anomaly_type,
            "severity": severity,
            "anomaly_score": anomaly_score,
            "decision_function": round(decision, 4),
            "explanation": reason_text,
            "top_deviations": deviations[:5],
            "model_used": anom_bundle["model_name"],
            "inputs": feat,
        }

    def predict_parking(self, payload: dict) -> dict:
        area_id = str(payload.get("area_id", "P1"))
        area = self._parking_by_id.get(area_id, PARKING_AREAS[0])
        total_spaces = int(payload.get("total_spaces", area["total_spaces"]))
        current_occupied = int(np.clip(int(payload.get("current_occupied", total_spaces // 2)), 0, total_spaces))
        curr_pct = round((current_occupied / max(1, total_spaces)) * 100.0, 2)
        hist_pct = float(payload.get("historical_occupancy_pct", curr_pct))
        hour = int(payload.get("hour", 10))
        dow = int(payload.get("day_of_week", 1))
        is_weekend = int(payload.get("is_weekend", 1 if dow >= 5 else 0))
        weather = str(payload.get("weather", "Clear"))

        park_bundle = self._bundles["parking_regressor"]
        row = {
            "total_spaces": total_spaces,
            "current_occupied": current_occupied,
            "current_occupancy_pct": curr_pct,
            "historical_occupancy_pct": hist_pct,
            "hour": hour,
            "day_of_week": dow,
            "is_weekend": is_weekend,
            "area_id": area["area_id"],
            "weather": weather,
        }
        df_in = pd.DataFrame([row])
        X_in = park_bundle["preprocessor"].transform(df_in)
        pred_future_pct = float(np.clip(park_bundle["model"].predict(X_in)[0], 0.0, 100.0))
        pred_future_occ = int(round((pred_future_pct / 100.0) * total_spaces))
        available_now = total_spaces - current_occupied
        available_future = total_spaces - pred_future_occ

        if pred_future_pct >= 90:
            status = "Full / Critical"
            rec = "Redirect incoming vehicles to Innovation & South Transit Hub or Main Gate Visitor Parking."
        elif pred_future_pct >= 72:
            status = "Filling Fast"
            rec = "Limited spaces expected within 1 hour; display availability alert on campus app."
        elif pred_future_pct >= 45:
            status = "Moderate Availability"
            rec = "Normal turnover expected; sufficient capacity for next hour."
        else:
            status = "Ample Availability"
            rec = "Open capacity available; suitable for shuttle/visitor overflow."

        return {
            "area_id": area["area_id"],
            "area_name": area["area_name"],
            "zone_type": area["zone_type"],
            "total_spaces": total_spaces,
            "current_occupied": current_occupied,
            "available_spaces": available_now,
            "current_occupancy_pct": curr_pct,
            "predicted_future_occupancy_pct": round(pred_future_pct, 2),
            "predicted_future_occupied": pred_future_occ,
            "predicted_future_available": available_future,
            "parking_status": status,
            "recommendation": rec,
            "model_used": park_bundle["model_name"],
        }

    def predict_schedule_mobility(self, payload: dict, include_shap: bool = True) -> dict:
        """
        Run schedule-aware campus pedestrian demand & crowd classification across
        5-min, 15-min, and 30-min forecast horizons using trained ML models + SHAP.
        """
        road = self.resolve_road(payload.get("road_id") or payload.get("road_name"))
        hour = int(payload.get("hour", 9))
        minute_slot = int(payload.get("minute_slot", 0))
        dow = int(payload.get("day_of_week", 1))
        is_weekend = int(payload.get("is_weekend", 1 if dow >= 5 else 0))
        active_classes = int(payload.get("active_classes", 24))
        starting_classes = int(payload.get("starting_classes", 16))
        ending_classes = int(payload.get("ending_classes", 14))
        moving = int(payload.get("enrolled_students_moving", 1450))
        event_att = int(payload.get("event_attendance", 0))
        has_event = int(payload.get("has_event", 1 if event_att > 0 else 0))
        event_type = str(payload.get("event_type", "None" if not has_event else "College Fest"))
        weather = str(payload.get("weather", "Clear"))
        path_cap = int(payload.get("path_capacity", road["path_capacity"]))
        ped_zone = float(payload.get("pedestrian_zone", road["pedestrian_zone"]))
        hist_demand = float(
            payload.get(
                "historical_crowd_demand",
                max(15.0, moving * (0.04 + 0.13 * ped_zone) + event_att * 0.06),
            )
        )

        reg_bundle = self._bundles["schedule_demand_regressor"]
        clf_bundle = self._bundles["schedule_crowd_classifier"]
        classes = clf_bundle["classes"]

        horizons = []
        base_feat = None
        for h_min in (5, 15, 30):
            row = {
                "hour": hour,
                "minute_slot": minute_slot,
                "day_of_week": dow,
                "is_weekend": is_weekend,
                "horizon_min": h_min,
                "active_classes": active_classes,
                "starting_classes": starting_classes,
                "ending_classes": ending_classes,
                "enrolled_students_moving": moving,
                "event_attendance": event_att,
                "has_event": has_event,
                "path_capacity": path_cap,
                "pedestrian_zone": ped_zone,
                "historical_crowd_demand": hist_demand,
                "pathway_mode": road["pathway_mode"],
                "weather": weather,
                "event_type": event_type,
            }
            if h_min == 15:
                base_feat = row

            df_in = pd.DataFrame([row])[reg_bundle["all_features"]]
            X_in = reg_bundle["preprocessor"].transform(df_in)
            demand_val = float(np.clip(reg_bundle["model"].predict(X_in)[0], 0.0, 500.0))
            probs = clf_bundle["model"].predict_proba(X_in)[0]
            cls_idx = int(np.argmax(probs))
            crowd_lbl = classes[cls_idx]

            horizons.append(
                {
                    "horizon_min": h_min,
                    "expected_pedestrian_demand": round(demand_val, 1),
                    "capacity_utilization_pct": round((demand_val / max(1, path_cap)) * 100.0, 1),
                    "crowd_level": crowd_lbl,
                    "confidence": round(float(probs[cls_idx]), 4),
                }
            )

        primary = horizons[1]  # 15-min forecast
        result = {
            "road_id": road["road_id"],
            "road_name": road["road_name"],
            "pathway_mode": road["pathway_mode"],
            "path_capacity": path_cap,
            "primary_horizon_min": 15,
            "expected_pedestrian_demand": primary["expected_pedestrian_demand"],
            "crowd_level": primary["crowd_level"],
            "capacity_utilization_pct": primary["capacity_utilization_pct"],
            "confidence": primary["confidence"],
            "horizons": horizons,
            "model_used": reg_bundle["model_name"],
            "classifier_used": clf_bundle["model_name"],
            "synthetic_disclosure": "Trained on simulated campus academic schedule mobility data (seed=42).",
            "inputs": base_feat,
        }

        if include_shap and base_feat is not None:
            result["shap_explanation"] = self.explainer.explain_prediction(
                bundle_key="schedule_demand_regressor",
                bundle=reg_bundle,
                raw_input=base_feat,
                target_class_idx=None,
                predicted_label=f"{primary['crowd_level']} ({primary['expected_pedestrian_demand']:.0f} peds)",
                domain="traffic",
            )
        return result
