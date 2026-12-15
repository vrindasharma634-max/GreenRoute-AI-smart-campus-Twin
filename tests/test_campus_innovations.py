"""End-to-end tests for Smart Campus Mobility Digital Twin innovations."""

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app
from backend.database.db import init_and_seed_db


@pytest.fixture()
def campus_client(tmp_path):
    db_file = tmp_path / "campus_innov_test.db"
    init_and_seed_db(db_path=db_file, force_reseed=True)
    app = create_app({"TESTING": True, "DATABASE_PATH": db_file})
    client = app.test_client()
    res = client.post("/api/auth/login", json={"username": "admin", "password": "greenroute123"})
    assert res.status_code == 200
    return client


def test_digital_twin_and_schedule_prediction(campus_client):
    twin = campus_client.get("/api/campus/digital-twin?hour=9&scenario=fest")
    assert twin.status_code == 200
    body = twin.get_json()
    assert len(body["buildings"]) == 10
    assert len(body["roads"]) == 17
    assert len(body["shuttle_routes"]) == 2

    sched = campus_client.post(
        "/api/campus/schedule/predict",
        json={
            "road_id": "R07",
            "hour": 9,
            "active_classes": 28,
            "starting_classes": 20,
            "ending_classes": 14,
            "enrolled_students_moving": 1700,
            "event_attendance": 600,
            "event_type": "College Fest",
        },
    )
    assert sched.status_code == 200
    s_body = sched.get_json()
    assert len(s_body["horizons"]) == 3
    assert [h["horizon_min"] for h in s_body["horizons"]] == [5, 15, 30]
    assert s_body["shap_explanation"]["is_real_shap"] is True


def test_accessibility_routing_and_disruptions(campus_client):
    acc_rt = campus_client.post(
        "/api/routes/optimize",
        json={
            "start_node": "N2",
            "end_node": "N6",
            "preference": "accessible",
            "accessible_only": True,
        },
    )
    assert acc_rt.status_code == 200
    rec = next(r for r in acc_rt.get_json()["routes"] if r["route_key"] == "recommended")
    assert rec["has_stairs"] is False

    impact = campus_client.post("/api/campus/disruptions/impact", json={"start_node": "N1", "end_node": "N7"})
    assert impact.status_code == 200
    assert "before" in impact.get_json() and "after" in impact.get_json()


def test_events_scenario_lab_safety_shuttles_and_reports(campus_client):
    ev = campus_client.post(
        "/api/campus/events",
        json={
            "event_name": "Spring Convocation",
            "event_type": "Graduation",
            "building_id": "B06",
            "start_time": "09:30",
            "end_time": "14:00",
            "expected_attendance": 1100,
        },
    )
    assert ev.status_code == 201
    assert ev.get_json()["event"]["mobility_impact"]["gate_surge_pct"] > 20

    lab = campus_client.post("/api/campus/scenario-lab/run", json={"preset": "main_gate_closure", "hour": 9})
    assert lab.status_code == 200
    assert lab.get_json()["is_simulated"] is True
    assert len(lab.get_json()["affected_pathways"]) > 0

    safety = campus_client.get("/api/campus/safety/conflicts")
    assert safety.status_code == 200
    assert len(safety.get_json()["conflict_zones"]) == 17

    sh = campus_client.post(
        "/api/campus/shuttles/simulate",
        json={"route_id": "SH1", "delay_min": 8, "crowd_level": "Overcrowded", "current_stop": "N4 - Central Library Hub"},
    )
    assert sh.status_code == 200
    assert sh.get_json()["shuttles"][0]["delay_min"] == 8

    rep = campus_client.post(
        "/api/campus/reports",
        json={"category": "Crowded walkway", "location_id": "R07", "description": "Heavy lunch rush"},
    )
    assert rep.status_code == 201
    rep_id = rep.get_json()["report"]["id"]
    mod = campus_client.patch(f"/api/campus/reports/{rep_id}/moderate", json={"status": "Verified"})
    assert mod.status_code == 200
    assert mod.get_json()["report"]["status"] == "Verified"


def test_live_campus_relocation_and_snapping(campus_client):
    # Verify live wall-clock mode on dashboard
    dash = campus_client.get("/api/dashboard")
    assert dash.status_code == 200
    assert dash.get_json()["roads"][0]["current_state"]["live_mode"] is True

    # Relocate campus to Christ University Bengaluru coordinates
    rel = campus_client.post(
        "/api/campus/context",
        json={"campus_name": "Christ University Bengaluru", "lat": 12.9344, "lng": 77.6062},
    )
    assert rel.status_code == 200
    topo = rel.get_json()["topology"]
    assert topo["is_relocated"] is True
    assert abs(topo["center"][0] - 12.9344) < 0.001

    # Verify routing and digital twin moved to Christ University coordinates
    rt = campus_client.post("/api/routes/optimize", json={"start_node": "N1", "end_node": "N7"})
    assert rt.status_code == 200
    assert abs(rt.get_json()["start_node"]["lat"] - 12.9344) < 0.05

    sh = campus_client.get("/api/campus/shuttles")
    assert sh.status_code == 200
    assert abs(sh.get_json()["shuttles"][0]["stop_coords"][0][0] - 12.9344) < 0.05

    # Verify street-snapped polyline persistence
    snap = campus_client.post(
        "/api/campus/context",
        json={"snapped_polylines": {"R01": [[12.930, 77.601], [12.931, 77.602], [12.932, 77.603]]}},
    )
    assert snap.status_code == 200
    assert snap.get_json()["topology"]["has_snapped_streets"] is True

    # Reset back to default campus
    rst = campus_client.post("/api/campus/context", json={"reset": True})
    assert rst.status_code == 200
    assert rst.get_json()["topology"]["is_relocated"] is False
