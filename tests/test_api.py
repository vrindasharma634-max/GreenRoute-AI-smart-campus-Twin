"""End-to-end Flask API integration tests (auth, predictions, XAI, simulator, routing, anomaly, parking, analytics)."""

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app
from backend.database.db import init_and_seed_db


@pytest.fixture()
def auth_client(tmp_path):
    db_file = tmp_path / "api_test.db"
    init_and_seed_db(db_path=db_file, force_reseed=True)
    app = create_app({"TESTING": True, "DATABASE_PATH": db_file})
    client = app.test_client()

    # Verify protected route rejects unauthenticated access
    unauth = client.get("/api/dashboard")
    assert unauth.status_code == 401

    # Login with seeded admin account
    login_res = client.post("/api/auth/login", json={"username": "admin", "password": "greenroute123"})
    assert login_res.status_code == 200
    assert login_res.get_json()["user"]["username"] == "admin"
    return client


def test_dashboard_and_roads_api(auth_client):
    dash = auth_client.get("/api/dashboard")
    assert dash.status_code == 200
    body = dash.get_json()
    assert body["kpis"]["total_roads"] == 17
    assert len(body["hourly_trend"]) == 24

    roads = auth_client.get("/api/roads?hour=9")
    assert roads.status_code == 200
    assert len(roads.get_json()["roads"]) == 17


def test_prediction_risk_xai_and_simulator_apis(auth_client):
    payload = {
        "road_id": "R05",
        "vehicle_count": 110,
        "pedestrian_count": 170,
        "average_speed": 11.5,
        "occupancy": 80.0,
        "weather": "Light Rain",
        "visibility": 450.0,
        "hour": 9,
        "day_of_week": 2,
    }
    t_res = auth_client.post("/api/traffic/predict", json=payload)
    assert t_res.status_code == 200
    assert t_res.get_json()["shap_explanation"]["is_real_shap"] is True

    r_res = auth_client.post("/api/risk/predict", json=payload)
    assert r_res.status_code == 200
    assert r_res.get_json()["risk_level"] in ("Low Risk", "Moderate Risk", "High Risk", "Critical Risk")

    x_res = auth_client.post("/api/explain", json={"mode": "risk", **payload})
    assert x_res.status_code == 200
    assert x_res.get_json()["explanation"]["is_real_shap"] is True

    sim_res = auth_client.post(
        "/api/simulator/run",
        json={
            "baseline": payload,
            "modified": {**payload, "vehicle_count": 30, "occupancy": 25.0, "average_speed": 24.0, "weather": "Clear"},
        },
    )
    assert sim_res.status_code == 200
    assert sim_res.get_json()["deltas"]["congestion_score_delta"] < 0


def test_routing_anomaly_parking_analytics_and_settings_apis(auth_client):
    rt = auth_client.post(
        "/api/routes/optimize",
        json={"start_node": "N1", "end_node": "N7", "preference": "balanced", "algorithm": "dijkstra"},
    )
    assert rt.status_code == 200
    assert len(rt.get_json()["routes"]) == 3

    an = auth_client.post(
        "/api/anomaly/detect",
        json={
            "road_id": "R05",
            "vehicle_count": 165,
            "pedestrian_count": 260,
            "average_speed": 4.2,
            "occupancy": 96.0,
            "visibility": 200.0,
            "hour": 14,
        },
    )
    assert an.status_code == 200
    assert "anomaly_score" in an.get_json()

    hist = auth_client.get("/api/anomaly/history")
    assert hist.status_code == 200
    assert len(hist.get_json()["records"]) > 0

    pk = auth_client.post(
        "/api/parking/predict",
        json={"area_id": "P2", "total_spaces": 180, "current_occupied": 130, "hour": 12, "day_of_week": 1},
    )
    assert pk.status_code == 200
    assert "predicted_future_occupancy_pct" in pk.get_json()

    anl = auth_client.get("/api/analytics?time_period=morning")
    assert anl.status_code == 200
    assert len(anl.get_json()["road_comparison"]) == 17

    csv_res = auth_client.get("/api/analytics/export")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.content_type

    metrics = auth_client.get("/api/model/metrics")
    assert metrics.status_code == 200
    assert "traffic_classifier" in metrics.get_json()["models"]

    upd = auth_client.put(
        "/api/settings",
        json={"route_weights": {"distance": 0.2, "congestion": 0.3, "risk": 0.35, "pedestrian_conflict": 0.15}},
    )
    assert upd.status_code == 200

    bad = auth_client.post("/api/traffic/predict", json={"occupancy": 250})
    assert bad.status_code == 400
