"""Tests for SQLite initialization and campus Dijkstra/A* routing engine."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app
from backend.database.db import init_and_seed_db
from backend.services.route_service import optimize_campus_routes


def test_db_init_and_seed(tmp_path):
    db_file = tmp_path / "test_greenroute.db"
    stats = init_and_seed_db(db_path=db_file, force_reseed=True)
    assert stats["roads"] == 17
    assert stats["users"] == 2
    assert stats["traffic_records"] > 0
    assert stats["anomaly_records"] > 0
    assert stats["parking_records"] > 0


def test_dijkstra_and_astar_routes(tmp_path):
    db_file = tmp_path / "route_test.db"
    init_and_seed_db(db_path=db_file, force_reseed=True)
    app = create_app({"TESTING": True, "DATABASE_PATH": db_file})

    with app.app_context():
        dijk = optimize_campus_routes("N1", "N8", preference="balanced", algorithm="dijkstra", hour=9, weather="Clear")
        astar = optimize_campus_routes("N1", "N8", preference="safer", algorithm="astar", hour=9, weather="Heavy Rain")

        assert len(dijk["routes"]) == 3
        keys = {r["route_key"] for r in dijk["routes"]}
        assert keys == {"shortest", "safer", "recommended"}

        shortest = next(r for r in dijk["routes"] if r["route_key"] == "shortest")
        safer = next(r for r in dijk["routes"] if r["route_key"] == "safer")
        assert shortest["distance_m"] <= safer["distance_m"] + 1e-6
        assert len(astar["routes"]) == 3
        assert "A*" in astar["algorithm"]
