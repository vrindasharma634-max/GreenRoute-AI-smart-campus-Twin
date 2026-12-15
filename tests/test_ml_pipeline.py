"""Tests for GreenRoute AI ML models, preprocessing, and SHAP explainability."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.prediction.predictor import GreenRoutePredictor


def test_predictor_loads_and_evaluates():
    predictor = GreenRoutePredictor()
    report = predictor.get_evaluation_report()
    assert "models" in report
    assert report["models"]["traffic_classifier"]["metrics"]["accuracy"] > 0.85
    assert report["models"]["congestion_regressor"]["metrics"]["r2"] > 0.90
    assert report["models"]["risk_classifier"]["metrics"]["accuracy"] > 0.80
    assert report["models"]["parking_regressor"]["metrics"]["r2"] > 0.85


def test_traffic_prediction_and_real_shap():
    predictor = GreenRoutePredictor()
    res = predictor.predict_traffic(
        {
            "road_id": "R05",
            "vehicle_count": 120,
            "pedestrian_count": 185,
            "average_speed": 9.5,
            "occupancy": 85.0,
            "weather": "Heavy Rain",
            "visibility": 220.0,
            "hour": 9,
            "day_of_week": 2,
        }
    )
    assert res["traffic_level"] in ("Low", "Medium", "High", "Severe")
    assert 0.0 <= res["congestion_score"] <= 100.0
    assert res["shap_explanation"]["is_real_shap"] is True
    assert res["shap_explanation"]["explanation_method"] == "SHAP TreeExplainer"
    assert len(res["shap_explanation"]["factors"]) >= 8
    assert len(res["shap_explanation"]["narrative"]) > 20


def test_risk_prediction_and_shap():
    predictor = GreenRoutePredictor()
    res = predictor.predict_risk(
        {
            "road_id": "R05",
            "vehicle_count": 100,
            "pedestrian_count": 210,
            "average_speed": 18.0,
            "occupancy": 78.0,
            "weather": "Fog",
            "visibility": 140.0,
            "hour": 13,
            "day_of_week": 1,
        }
    )
    assert res["risk_level"] in ("Low Risk", "Moderate Risk", "High Risk", "Critical Risk")
    assert 0.0 <= res["risk_score"] <= 100.0
    assert res["shap_explanation"]["is_real_shap"] is True


def test_anomaly_detection_distinguishes_outlier():
    predictor = GreenRoutePredictor()
    normal = predictor.detect_anomaly(
        {
            "road_id": "R01",
            "vehicle_count": 30,
            "pedestrian_count": 35,
            "average_speed": 28.0,
            "occupancy": 25.0,
            "visibility": 900.0,
            "hour": 11,
            "historical_avg_occupancy": 26.0,
        }
    )
    outlier = predictor.detect_anomaly(
        {
            "road_id": "R05",
            "vehicle_count": 175,
            "pedestrian_count": 270,
            "average_speed": 4.0,
            "occupancy": 97.0,
            "visibility": 180.0,
            "hour": 3,
            "historical_avg_occupancy": 18.0,
        }
    )
    assert normal["is_anomaly"] is False
    assert outlier["is_anomaly"] is True
    assert outlier["anomaly_score"] > normal["anomaly_score"]


def test_parking_prediction_bounds():
    predictor = GreenRoutePredictor()
    res = predictor.predict_parking(
        {
            "area_id": "P2",
            "total_spaces": 180,
            "current_occupied": 145,
            "historical_occupancy_pct": 78.0,
            "hour": 11,
            "day_of_week": 2,
            "weather": "Light Rain",
        }
    )
    assert 0.0 <= res["predicted_future_occupancy_pct"] <= 100.0
    assert 0 <= res["predicted_future_occupied"] <= 180
