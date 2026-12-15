"""
GreenRoute AI - Smart Campus Digital Twin, Schedule Prediction, Events,
Disruptions, Scenario Lab, Pedestrian Safety, Shuttles & Community Reports APIs
"""

from datetime import datetime, timedelta
import json
import urllib.parse
import urllib.request
from flask import Blueprint, jsonify, request

from backend.database.db import get_db
from backend.services.auth_service import get_current_user, login_required
from backend.services.live_engine import (
    get_active_campus_context,
    relocate_campus_context,
    reset_campus_context,
    save_snapped_polylines,
)
from backend.services.ml_service import get_campus_topology_meta, get_latest_campus_road_states, get_predictor
from backend.services.route_service import optimize_campus_routes
from backend.utils.validators import ValidationError, parse_float, parse_int, parse_weather, require_json
from config import Config
from ml.campus_network import (
    ACADEMIC_TIMETABLE,
    CAMPUS_BUILDINGS,
    NODES,
    PARKING_AREAS,
    SHUTTLE_ROUTES,
)

campus_bp = Blueprint("campus_api", __name__, url_prefix="/api/campus")

EVENT_IMPACTS_PRESET = {
    "College Fest": {"ped_mult": 1.65, "veh_mult": 1.45, "parking_boost": 24},
    "Examination": {"ped_mult": 1.45, "veh_mult": 1.25, "parking_boost": 15},
    "Placement Drive": {"ped_mult": 1.25, "veh_mult": 1.30, "parking_boost": 18},
    "Sports Event": {"ped_mult": 1.40, "veh_mult": 1.35, "parking_boost": 20},
    "Cultural Event": {"ped_mult": 1.55, "veh_mult": 1.40, "parking_boost": 22},
    "Graduation": {"ped_mult": 1.60, "veh_mult": 1.55, "parking_boost": 28},
    "Seminar": {"ped_mult": 1.15, "veh_mult": 1.12, "parking_boost": 8},
    "Workshop": {"ped_mult": 1.10, "veh_mult": 1.08, "parking_boost": 6},
}


@campus_bp.route("/digital-twin", methods=["GET"])
@login_required
def get_digital_twin():
    hour_param = request.args.get("hour", type=int)
    hour_val = hour_param if hour_param is not None else datetime.now().hour
    scenario = request.args.get("scenario", "normal").strip().lower()
    db = get_db()

    roads = get_latest_campus_road_states(hour_filter=hour_param, live=(hour_param is None))
    ctx = get_active_campus_context()
    predictor = get_predictor()
    tt = ACADEMIC_TIMETABLE.get(hour_val, ACADEMIC_TIMETABLE[9])

    # Apply optional live scenario modifiers to the digital twin preview
    ped_mult = 1.0
    veh_mult = 1.0
    weather_override = None
    if scenario == "fest":
        ped_mult, veh_mult = 1.6, 1.4
    elif scenario == "rain":
        weather_override = "Heavy Rain"
        veh_mult, ped_mult = 1.15, 0.85
    elif scenario == "exam":
        ped_mult, veh_mult = 1.45, 1.25

    for r in roads:
        st = dict(r["current_state"])
        if weather_override:
            st["weather"] = weather_override
            st["visibility"] = 220.0
        st["pedestrian_count"] = int(min(380, st["pedestrian_count"] * ped_mult))
        st["vehicle_count"] = int(min(220, st["vehicle_count"] * veh_mult))
        if scenario in ("fest", "rain", "exam"):
            st["occupancy"] = round(min(99.0, st["occupancy"] * max(ped_mult, veh_mult) * 0.9), 1)
            t_p = predictor.predict_traffic({"road_id": r["road_id"], **st}, include_shap=False)
            r_p = predictor.predict_risk({"road_id": r["road_id"], **st}, include_shap=False)
            st["congestion_score"] = t_p["congestion_score"]
            st["traffic_level"] = t_p["traffic_level"]
            st["risk_score"] = r_p["risk_score"]
            st["risk_level"] = r_p["risk_level"]

        # Estimate crowd intensity via schedule model
        sched_p = predictor.predict_schedule_mobility(
            {
                "road_id": r["road_id"],
                "hour": hour_val,
                "active_classes": tt["active_classes"],
                "starting_classes": tt["starting"],
                "ending_classes": tt["ending"],
                "enrolled_students_moving": int(tt["students_moving"] * ped_mult),
                "event_attendance": 900 if scenario == "fest" else 0,
                "event_type": "College Fest" if scenario == "fest" else "None",
                "weather": st["weather"],
            },
            include_shap=False,
        )
        r["current_state"] = st
        r["crowd_forecast"] = {
            "expected_pedestrian_demand": sched_p["expected_pedestrian_demand"],
            "crowd_level": sched_p["crowd_level"],
            "capacity_utilization_pct": sched_p["capacity_utilization_pct"],
        }

    events = [dict(r) for r in db.execute("SELECT * FROM campus_events ORDER BY id DESC").fetchall()]
    disruptions = [dict(r) for r in db.execute("SELECT * FROM campus_disruptions WHERE is_active = 1").fetchall()]
    shuttles = [dict(r) for r in db.execute("SELECT * FROM shuttle_status").fetchall()]
    parking_latest = [
        dict(r)
        for r in db.execute(
            """
            SELECT pr.* FROM parking_records pr
            INNER JOIN (SELECT area_id, MAX(id) AS max_id FROM parking_records GROUP BY area_id) m
            ON pr.id = m.max_id
            """
        ).fetchall()
    ]
    pk_map = {p["area_id"]: p for p in parking_latest}
    active_parking = ctx.get("parking_areas", PARKING_AREAS)
    parking = [
        {
            **area,
            "occupied_spaces": pk_map.get(area["area_id"], {}).get("occupied_spaces", area["total_spaces"] // 2),
            "occupancy_pct": pk_map.get(area["area_id"], {}).get("occupancy_pct", 50.0),
            "parking_status": pk_map.get(area["area_id"], {}).get("parking_status", "Moderate Availability"),
        }
        for area in active_parking
    ]

    # Enrich buildings with simulated live occupancy based on timetable
    buildings = []
    for b in ctx.get("buildings", CAMPUS_BUILDINGS):
        occ_ratio = 0.72 if 9 <= hour_val <= 16 else (0.35 if hour_val in (8, 17, 18) else 0.18)
        if b["category"] == "Hostel":
            occ_ratio = 0.85 if (hour_val <= 8 or hour_val >= 19) else 0.25
        if b["category"] == "Cafeteria" and 12 <= hour_val <= 14:
            occ_ratio = 0.92
        buildings.append(
            {
                **b,
                "simulated_occupancy": int(b["capacity"] * occ_ratio),
                "occupancy_pct": round(occ_ratio * 100.0, 1),
            }
        )

    return jsonify(
        {
            "hour": hour_val,
            "scenario": scenario,
            "timetable": tt,
            "roads": roads,
            "buildings": buildings,
            "parking": parking,
            "events": events,
            "disruptions": disruptions,
            "shuttles": shuttles,
            "shuttle_routes": SHUTTLE_ROUTES,
            "topology": get_campus_topology_meta(),
            "simulation_disclosure": "Digital Twin displays simulated campus telemetry and ML estimates.",
        }
    )


@campus_bp.route("/schedule/predict", methods=["POST"])
@login_required
def predict_schedule():
    try:
        raw = require_json(request.get_json(silent=True))
        road_id = str(raw.get("road_id", "R07")).strip()
        hour = parse_int(raw, "hour", default=9, min_val=0, max_val=23)
        dow = parse_int(raw, "day_of_week", default=1, min_val=0, max_val=6)
        active_classes = parse_int(raw, "active_classes", default=26, min_val=0, max_val=60)
        starting_classes = parse_int(raw, "starting_classes", default=18, min_val=0, max_val=40)
        ending_classes = parse_int(raw, "ending_classes", default=14, min_val=0, max_val=40)
        moving = parse_int(raw, "enrolled_students_moving", default=1550, min_val=0, max_val=6000)
        event_att = parse_int(raw, "event_attendance", default=0, min_val=0, max_val=5000)
        event_type = str(raw.get("event_type", "None" if event_att == 0 else "College Fest")).strip()
        weather = parse_weather(raw, "weather", default="Clear")
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    predictor = get_predictor()
    res = predictor.predict_schedule_mobility(
        {
            "road_id": road_id,
            "hour": hour,
            "day_of_week": dow,
            "active_classes": active_classes,
            "starting_classes": starting_classes,
            "ending_classes": ending_classes,
            "enrolled_students_moving": moving,
            "event_attendance": event_att,
            "has_event": 1 if event_att > 0 and event_type != "None" else 0,
            "event_type": event_type if event_att > 0 else "None",
            "weather": weather,
        },
        include_shap=True,
    )

    # Simulated Building-to-Building OD Demand breakdown derived from timetable & enrollment
    od_pairs = [
        {"from": "North Student Hostels", "to": "Academic Block A", "demand": int(moving * 0.28)},
        {"from": "Main Gate Plaza", "to": "Academic Block A", "demand": int(moving * 0.22)},
        {"from": "Academic Block A", "to": "Central Library", "demand": int(moving * 0.19)},
        {"from": "Central Library", "to": "Cafeteria & Union", "demand": int(moving * 0.17)},
        {"from": "Science & Research Wing", "to": "Cafeteria & Union", "demand": int(moving * 0.14)},
    ]
    res["building_od_demand"] = od_pairs
    return jsonify(res)


@campus_bp.route("/events", methods=["GET"])
@login_required
def list_events():
    db = get_db()
    rows = [dict(r) for r in db.execute("SELECT * FROM campus_events ORDER BY id DESC").fetchall()]
    for ev in rows:
        ev["mobility_impact"] = _estimate_event_impact(ev)
    return jsonify({"events": rows, "buildings": CAMPUS_BUILDINGS})


def _estimate_event_impact(ev: dict) -> dict:
    att = int(ev.get("expected_attendance", 300))
    etype = ev.get("event_type", "Seminar")
    node_id = ev.get("node_id", "N9")
    preset = EVENT_IMPACTS_PRESET.get(etype, {"ped_mult": 1.2, "veh_mult": 1.15, "parking_boost": 12})

    roads = get_latest_campus_road_states()
    nearby_roads = [r for r in roads if r["from_node"] == node_id or r["to_node"] == node_id]
    predictor = get_predictor()

    path_impacts = []
    for r in nearby_roads:
        st = r["current_state"]
        base_sched = predictor.predict_schedule_mobility(
            {"road_id": r["road_id"], "hour": 14, "event_attendance": 0, "event_type": "None"},
            include_shap=False,
        )
        ev_sched = predictor.predict_schedule_mobility(
            {
                "road_id": r["road_id"],
                "hour": 14,
                "enrolled_students_moving": 1380 + int(att * 0.65),
                "event_attendance": att,
                "has_event": 1,
                "event_type": etype,
            },
            include_shap=False,
        )
        path_impacts.append(
            {
                "road_id": r["road_id"],
                "road_name": r["road_name"],
                "baseline_demand": base_sched["expected_pedestrian_demand"],
                "event_demand": ev_sched["expected_pedestrian_demand"],
                "crowd_level": ev_sched["crowd_level"],
                "base_congestion": st["congestion_score"],
            }
        )

    gate_surge_pct = min(95, round(15 + (att / 1200.0) * 65 * preset["veh_mult"], 1))
    parking_surge_pct = min(98, round(48 + preset["parking_boost"] + (att / 1400.0) * 24, 1))
    shuttle_load_pct = min(100, round(45 + (att / 1000.0) * 45, 1))

    return {
        "nearby_paths": path_impacts,
        "gate_surge_pct": gate_surge_pct,
        "parking_pressure_pct": parking_surge_pct,
        "shuttle_load_pct": shuttle_load_pct,
    }


@campus_bp.route("/events", methods=["POST"])
@login_required
def create_event():
    try:
        raw = require_json(request.get_json(silent=True))
        event_name = str(raw.get("event_name", "")).strip()
        if not event_name:
            raise ValidationError("Event name is required.")
        event_type = str(raw.get("event_type", "Seminar")).strip()
        building_id = str(raw.get("building_id", "B06")).strip()
        b_obj = next((b for b in CAMPUS_BUILDINGS if b["building_id"] == building_id), CAMPUS_BUILDINGS[5])
        start_time = str(raw.get("start_time", "10:00")).strip()
        end_time = str(raw.get("end_time", "16:00")).strip()
        expected_attendance = parse_int(raw, "expected_attendance", default=400, min_val=20, max_val=5000)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    db = get_db()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur = db.execute(
        """
        INSERT INTO campus_events (
            event_name, event_type, building_id, building_name, node_id,
            start_time, end_time, expected_attendance, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event_name,
            event_type,
            b_obj["building_id"],
            b_obj["name"],
            b_obj["node_id"],
            start_time,
            end_time,
            expected_attendance,
            "Active",
            now_iso,
        ),
    )
    db.commit()
    ev = dict(db.execute("SELECT * FROM campus_events WHERE id = ?", (cur.lastrowid,)).fetchone())
    ev["mobility_impact"] = _estimate_event_impact(ev)
    return jsonify({"event": ev}), 201


@campus_bp.route("/events/<int:event_id>", methods=["DELETE"])
@login_required
def delete_event(event_id: int):
    db = get_db()
    db.execute("DELETE FROM campus_events WHERE id = ?", (event_id,))
    db.commit()
    return jsonify({"deleted": event_id})


@campus_bp.route("/disruptions", methods=["GET"])
@login_required
def list_disruptions():
    db = get_db()
    rows = [dict(r) for r in db.execute("SELECT * FROM campus_disruptions ORDER BY is_active DESC, id DESC").fetchall()]
    return jsonify({"disruptions": rows})


@campus_bp.route("/disruptions", methods=["POST"])
@login_required
def create_disruption():
    try:
        raw = require_json(request.get_json(silent=True))
        road_id = str(raw.get("road_id", "")).strip()
        disruption_type = str(raw.get("disruption_type", "Blocked")).strip()
        severity = str(raw.get("severity", "High")).strip()
        reason = str(raw.get("reason", "Temporary campus disruption")).strip()
        duration_hours = parse_int(raw, "duration_hours", default=4, min_val=1, max_val=72)
        predictor = get_predictor()
        road = predictor.resolve_road(road_id)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    db = get_db()
    user = get_current_user() or {"username": "admin"}
    now_dt = datetime.now()
    now_iso = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    exp_iso = (now_dt + timedelta(hours=duration_hours)).strftime("%Y-%m-%d %H:%M:%S")

    cur = db.execute(
        """
        INSERT INTO campus_disruptions (
            road_id, road_name, disruption_type, severity, reason, expires_at, is_active, created_at, created_by
        ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (road["road_id"], road["road_name"], disruption_type, severity, reason, exp_iso, now_iso, user["username"]),
    )
    db.commit()
    row = dict(db.execute("SELECT * FROM campus_disruptions WHERE id = ?", (cur.lastrowid,)).fetchone())
    return jsonify({"disruption": row}), 201


@campus_bp.route("/disruptions/<int:dis_id>/toggle", methods=["PATCH"])
@login_required
def toggle_disruption(dis_id: int):
    db = get_db()
    row = db.execute("SELECT * FROM campus_disruptions WHERE id = ?", (dis_id,)).fetchone()
    if not row:
        return jsonify({"error": "Disruption not found"}), 404
    new_state = 0 if row["is_active"] == 1 else 1
    db.execute("UPDATE campus_disruptions SET is_active = ? WHERE id = ?", (new_state, dis_id))
    db.commit()
    updated = dict(db.execute("SELECT * FROM campus_disruptions WHERE id = ?", (dis_id,)).fetchone())
    return jsonify({"disruption": updated})


@campus_bp.route("/disruptions/impact", methods=["POST"])
@login_required
def disruption_impact_comparison():
    try:
        raw = require_json(request.get_json(silent=True))
        start_node = str(raw.get("start_node", "N1")).strip()
        end_node = str(raw.get("end_node", "N7")).strip()
        before = optimize_campus_routes(start_node, end_node, preference="balanced", ignore_disruptions=True)
        after = optimize_campus_routes(start_node, end_node, preference="balanced", ignore_disruptions=False)
    except (ValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    b_rec = next((r for r in before["routes"] if r["route_key"] == "recommended"), before["routes"][0])
    a_rec = next((r for r in after["routes"] if r["route_key"] == "recommended"), after["routes"][0])
    return jsonify(
        {
            "before": b_rec,
            "after": a_rec,
            "blocked_roads": after["blocked_road_ids"],
            "active_disruptions": after["active_disruptions"],
            "deltas": {
                "distance_delta_m": round(a_rec["distance_m"] - b_rec["distance_m"], 1),
                "walk_time_delta_min": round(a_rec["walking_time_min"] - b_rec["walking_time_min"], 1),
                "cost_delta": round(a_rec["route_cost"] - b_rec["route_cost"], 4),
                "rerouted": [s["road_id"] for s in b_rec["segments"]] != [s["road_id"] for s in a_rec["segments"]],
            },
        }
    )


@campus_bp.route("/scenario-lab/run", methods=["POST"])
@login_required
def run_scenario_lab():
    try:
        raw = require_json(request.get_json(silent=True))
        preset = str(raw.get("preset", "custom")).strip().lower()
        road_id = str(raw.get("road_id", "R05")).strip()
        hour = parse_int(raw, "hour", default=9, min_val=0, max_val=23)
        ped_mult = float(raw.get("pedestrian_multiplier", 1.0))
        veh_mult = float(raw.get("vehicle_multiplier", 1.0))
        weather = parse_weather(raw, "weather", default="Clear")
        event_attendance = parse_int(raw, "event_attendance", default=0, min_val=0, max_val=5000)
        blocked_roads = set(raw.get("blocked_roads") or [])
    except (ValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    # Apply preset overrides if selected
    scenario_title = "Custom Campus Scenario"
    extra_note = ""
    if preset == "main_gate_closure":
        blocked_roads.update({"R01", "R02"})
        veh_mult = max(veh_mult, 1.35)
        scenario_title = "Main Gate Closure"
        extra_note = "Main Gate arteries blocked; traffic rerouted via South Transit Gate."
    elif preset == "college_fest":
        ped_mult = max(ped_mult, 1.75)
        veh_mult = max(veh_mult, 1.45)
        event_attendance = max(event_attendance, 1100)
        scenario_title = "Annual College Fest"
        extra_note = "Auditorium & Union walkways under festival surge."
    elif preset == "examination_crowd":
        ped_mult = max(ped_mult, 1.55)
        event_attendance = max(event_attendance, 650)
        scenario_title = "Examination Rush"
        extra_note = "Synchronized exam bell releases across Academic Blocks."
    elif preset == "blocked_walkway":
        blocked_roads.add(road_id)
        ped_mult = max(ped_mult, 1.25)
        scenario_title = "Blocked Central Walkway"
        extra_note = f"Corridor {road_id} inaccessible; pedestrian diversion active."
    elif preset == "parking_full":
        veh_mult = max(veh_mult, 1.40)
        scenario_title = "Core Parking Full"
        extra_note = "Main & Library lots saturated; spillover circulating perimeter."
    elif preset == "shuttle_delay":
        ped_mult = max(ped_mult, 1.40)
        scenario_title = "Campus Shuttle Delay (+12m)"
        extra_note = "Students shifting from delayed shuttles to pedestrian walkways."
    elif preset == "rain":
        weather = "Heavy Rain"
        veh_mult = max(veh_mult, 1.25)
        scenario_title = "Heavy Rain & Low Visibility"
        extra_note = "Reduced braking visibility and higher vehicle-pickups."
    elif preset == "pedestrian_surge":
        ped_mult = max(ped_mult, 1.85)
        scenario_title = "Peak Class-Change Pedestrian Surge"
        extra_note = "Overlapping class endings generating dense crosswalk flow."

    predictor = get_predictor()
    roads = get_latest_campus_road_states(hour_filter=hour)
    tt = ACADEMIC_TIMETABLE.get(hour, ACADEMIC_TIMETABLE[9])

    base_congs, mod_congs = [], []
    base_risks, mod_risks = [], []
    base_crowds, mod_crowds = [], []
    affected = []

    for r in roads:
        st = dict(r["current_state"])
        b_t = predictor.predict_traffic({"road_id": r["road_id"], **st}, include_shap=False)
        b_r = predictor.predict_risk({"road_id": r["road_id"], **st}, include_shap=False)
        b_c = predictor.predict_schedule_mobility(
            {"road_id": r["road_id"], "hour": hour, "enrolled_students_moving": tt["students_moving"]},
            include_shap=False,
        )

        mod_veh = int(min(220, st["vehicle_count"] * veh_mult))
        mod_ped = int(min(360, st["pedestrian_count"] * ped_mult))
        mod_occ = float(min(99.0, st["occupancy"] * max(veh_mult, ped_mult * 0.85)))
        mod_spd = float(max(4.5, st["average_speed"] / max(1.0, (veh_mult * 0.9))))
        mod_vis = 220.0 if weather in ("Heavy Rain", "Fog") else st["visibility"]

        m_payload = {
            "road_id": r["road_id"],
            "vehicle_count": mod_veh,
            "pedestrian_count": mod_ped,
            "average_speed": mod_spd,
            "occupancy": mod_occ,
            "weather": weather,
            "visibility": mod_vis,
            "hour": hour,
            "day_of_week": st["day_of_week"],
        }
        m_t = predictor.predict_traffic(m_payload, include_shap=False)
        m_r = predictor.predict_risk(m_payload, include_shap=False)
        m_c = predictor.predict_schedule_mobility(
            {
                "road_id": r["road_id"],
                "hour": hour,
                "enrolled_students_moving": int(tt["students_moving"] * ped_mult),
                "event_attendance": event_attendance,
                "has_event": 1 if event_attendance > 0 else 0,
                "event_type": "College Fest" if event_attendance > 0 else "None",
                "weather": weather,
            },
            include_shap=False,
        )

        base_congs.append(b_t["congestion_score"])
        mod_congs.append(m_t["congestion_score"])
        base_risks.append(b_r["risk_score"])
        mod_risks.append(m_r["risk_score"])
        base_crowds.append(b_c["expected_pedestrian_demand"])
        mod_crowds.append(m_c["expected_pedestrian_demand"])

        affected.append(
            {
                "road_id": r["road_id"],
                "road_name": r["road_name"],
                "is_blocked": r["road_id"] in blocked_roads,
                "base_congestion": b_t["congestion_score"],
                "mod_congestion": m_t["congestion_score"],
                "base_risk": b_r["risk_score"],
                "mod_risk": m_r["risk_score"],
                "crowd_level": m_c["crowd_level"],
                "expected_demand": m_c["expected_pedestrian_demand"],
                "delta_cong": round(m_t["congestion_score"] - b_t["congestion_score"], 1),
            }
        )

    affected.sort(key=lambda x: (x["is_blocked"], abs(x["delta_cong"])), reverse=True)

    # Compute alternative route from N1 (or N10 if N1 blocked) to N7 Hostels
    alt_start = "N10" if "R01" in blocked_roads and "R02" in blocked_roads else "N1"
    try:
        alt_routes = optimize_campus_routes(
            alt_start, "N7", preference="safer", hour=hour, weather=weather, extra_blocked_roads=blocked_roads
        )
        alt_rec = next((rt for rt in alt_routes["routes"] if rt["route_key"] == "safer"), alt_routes["routes"][0])
    except ValueError:
        alt_rec = None

    b_avg_c = round(sum(base_congs) / len(base_congs), 1)
    m_avg_c = round(sum(mod_congs) / len(mod_congs), 1)
    b_avg_r = round(sum(base_risks) / len(base_risks), 1)
    m_avg_r = round(sum(mod_risks) / len(mod_risks), 1)
    b_avg_p = round(sum(base_crowds) / len(base_crowds), 1)
    m_avg_p = round(sum(mod_crowds) / len(mod_crowds), 1)

    recs = []
    if blocked_roads:
        recs.append(f"Activate detour signage bypassing {', '.join(sorted(blocked_roads))}.")
    if m_avg_r >= 45:
        recs.append("Deploy campus safety marshals at Library Promenade and Academic Mall crossings.")
    if m_avg_p >= 140:
        recs.append("Stagger class dismissal by 10 minutes or increase shuttle loop frequency.")
    if not recs:
        recs.append("Campus network remains stable; standard automated monitoring sufficient.")

    return jsonify(
        {
            "scenario_title": scenario_title,
            "is_simulated": True,
            "simulation_note": extra_note or "Simulated using trained XGBoost, RF Risk & Schedule Demand models.",
            "baseline": {"avg_congestion": b_avg_c, "avg_risk": b_avg_r, "avg_ped_demand": b_avg_p},
            "modified": {"avg_congestion": m_avg_c, "avg_risk": m_avg_r, "avg_ped_demand": m_avg_p},
            "deltas": {
                "congestion_delta": round(m_avg_c - b_avg_c, 1),
                "risk_delta": round(m_avg_r - b_avg_r, 1),
                "ped_demand_delta": round(m_avg_p - b_avg_p, 1),
            },
            "affected_pathways": affected[:8],
            "alternative_route": alt_rec,
            "recommendations": recs,
        }
    )


@campus_bp.route("/safety/conflicts", methods=["GET"])
@login_required
def pedestrian_conflict_intelligence():
    hour = request.args.get("hour", type=int)
    roads = get_latest_campus_road_states(hour_filter=hour)
    predictor = get_predictor()

    zones = []
    for r in roads:
        st = r["current_state"]
        r_pred = predictor.predict_risk({"road_id": r["road_id"], **st}, include_shap=False)
        conflict_index = round(
            min(100.0, (st["vehicle_count"] * st["pedestrian_count"]) / 160.0 * (0.5 + 0.5 * r["pedestrian_zone"])),
            1,
        )
        zones.append(
            {
                "road_id": r["road_id"],
                "road_name": r["road_name"],
                "conflict_zone_type": r["conflict_zone_type"],
                "pathway_mode": r["pathway_mode"],
                "vehicle_count": st["vehicle_count"],
                "pedestrian_count": st["pedestrian_count"],
                "average_speed": st["average_speed"],
                "visibility": st["visibility"],
                "weather": st["weather"],
                "conflict_index": conflict_index,
                "risk_score": r_pred["risk_score"],
                "risk_level": r_pred["risk_level"],
                "recommended_action": r_pred["recommended_action"],
                "coordinates": r["coordinates"],
            }
        )
    zones.sort(key=lambda z: z["risk_score"], reverse=True)
    return jsonify(
        {
            "conflict_zones": zones,
            "disclaimer": "Risk scores and conflict indices are ML estimates trained on synthetic campus scenarios, not historical police accident logs.",
        }
    )


@campus_bp.route("/shuttles", methods=["GET"])
@login_required
def list_shuttles():
    db = get_db()
    rows = {r["route_id"]: dict(r) for r in db.execute("SELECT * FROM shuttle_status").fetchall()}
    active_nodes = get_active_campus_context().get("nodes", NODES)
    shuttles = []
    for sr in SHUTTLE_ROUTES:
        st = rows.get(sr["route_id"], {})
        stop_coords = [[active_nodes[nid]["lat"], active_nodes[nid]["lng"]] for nid in sr["stops"]]
        stop_names = [{"node_id": nid, "name": active_nodes[nid]["name"]} for nid in sr["stops"]]
        shuttles.append(
            {
                **sr,
                "stop_coords": stop_coords,
                "stop_details": stop_names,
                "current_stop": st.get("current_stop", active_nodes[sr["stops"][0]]["name"]),
                "delay_min": st.get("delay_min", 0),
                "crowd_level": st.get("crowd_level", "Moderate"),
                "status": st.get("status", "On Time"),
                "next_arrival_min": sr["headway_min"] + int(st.get("delay_min", 0)),
            }
        )
    return jsonify({"shuttles": shuttles})


@campus_bp.route("/shuttles/simulate", methods=["POST"])
@login_required
def simulate_shuttle():
    try:
        raw = require_json(request.get_json(silent=True))
        route_id = str(raw.get("route_id", "SH1")).strip()
        delay_min = parse_int(raw, "delay_min", default=0, min_val=0, max_val=45)
        crowd_level = str(raw.get("crowd_level", "Crowded" if delay_min >= 5 else "Moderate")).strip()
        current_stop = str(raw.get("current_stop", "N4 - Central Library Hub")).strip()
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    status = "On Time" if delay_min <= 2 else (f"Delayed (+{delay_min}m)" if delay_min < 12 else f"Major Delay (+{delay_min}m)")
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db = get_db()
    db.execute(
        "UPDATE shuttle_status SET current_stop = ?, delay_min = ?, crowd_level = ?, status = ?, updated_at = ? WHERE route_id = ?",
        (current_stop, delay_min, crowd_level, status, now_iso, route_id),
    )
    db.commit()
    return list_shuttles()


@campus_bp.route("/reports", methods=["GET"])
@login_required
def list_reports():
    db = get_db()
    status_filter = request.args.get("status", "").strip()
    if status_filter:
        rows = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM community_reports WHERE status = ? ORDER BY id DESC", (status_filter,)
            ).fetchall()
        ]
    else:
        rows = [dict(r) for r in db.execute("SELECT * FROM community_reports ORDER BY id DESC").fetchall()]
    return jsonify({"reports": rows, "privacy_note": "Aggregated campus reports only; zero individual student tracking."})


@campus_bp.route("/reports", methods=["POST"])
@login_required
def submit_report():
    try:
        raw = require_json(request.get_json(silent=True))
        category = str(raw.get("category", "")).strip()
        location_id = str(raw.get("location_id", "R05")).strip()
        description = str(raw.get("description", "")).strip()
        photo_name = raw.get("photo_name")
        photo_preview = raw.get("photo_preview")
        if not category or not description:
            raise ValidationError("Category and description are required.")
        predictor = get_predictor()
        if location_id in NODES:
            loc_name = NODES[location_id]["name"]
        else:
            loc_name = predictor.resolve_road(location_id)["road_name"]
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    now_dt = datetime.now()
    now_iso = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    exp_iso = (now_dt + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S")
    db = get_db()
    cur = db.execute(
        """
        INSERT INTO community_reports (
            category, location_id, location_name, description, photo_name, photo_preview,
            status, reported_at, expires_at, verified_by
        ) VALUES (?, ?, ?, ?, ?, ?, 'Pending', ?, ?, NULL)
        """,
        (category, location_id, loc_name, description, photo_name, photo_preview, now_iso, exp_iso),
    )
    db.commit()
    row = dict(db.execute("SELECT * FROM community_reports WHERE id = ?", (cur.lastrowid,)).fetchone())
    return jsonify({"report": row}), 201


@campus_bp.route("/reports/<int:rep_id>/moderate", methods=["PATCH"])
@login_required
def moderate_report(rep_id: int):
    try:
        raw = require_json(request.get_json(silent=True))
        new_status = str(raw.get("status", "Verified")).strip()
        if new_status not in ("Verified", "Resolved", "Dismissed"):
            raise ValidationError("Status must be Verified, Resolved, or Dismissed.")
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    db = get_db()
    user = get_current_user() or {"username": "admin"}
    db.execute(
        "UPDATE community_reports SET status = ?, verified_by = ? WHERE id = ?",
        (new_status, user["username"], rep_id),
    )
    db.commit()
    row = db.execute("SELECT * FROM community_reports WHERE id = ?", (rep_id,)).fetchone()
    if not row:
        return jsonify({"error": "Report not found"}), 404
    return jsonify({"report": dict(row)})


@campus_bp.route("/context", methods=["GET", "POST"])
@login_required
def campus_context():
    """Get, relocate, snap street polylines, or reset the active live campus digital twin."""
    if request.method == "GET":
        return jsonify(get_campus_topology_meta())

    try:
        raw = require_json(request.get_json(silent=True))
        if raw.get("reset"):
            ctx = reset_campus_context()
            return jsonify({"message": "Campus reset to default network", "topology": get_campus_topology_meta(), "context": ctx})

        if isinstance(raw.get("snapped_polylines"), dict):
            ctx = save_snapped_polylines(raw["snapped_polylines"])
            return jsonify({"message": "Street-snapped polylines persisted", "topology": get_campus_topology_meta()})

        campus_name = str(raw.get("campus_name", "Live Campus")).strip()
        lat = parse_float(raw, "lat", min_val=-90.0, max_val=90.0)
        lng = parse_float(raw, "lng", min_val=-180.0, max_val=180.0)
        places = raw.get("discovered_places") if isinstance(raw.get("discovered_places"), list) else None
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    relocate_campus_context(campus_name=campus_name, new_lat=lat, new_lng=lng, discovered_places=places)
    return jsonify({"message": f"Campus relocated to {campus_name}", "topology": get_campus_topology_meta()})


@campus_bp.route("/geocode", methods=["GET"])
@login_required
def geocode_campus():
    """
    Resolve a university/place query via Google Geocoding API (with automatic
    OpenStreetMap Nominatim fallback if Google Geocoding REST API is not enabled).
    """
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "Query parameter 'q' is required."}), 400

    # 1. Try Google Geocoding REST API if key configured
    if Config.GOOGLE_MAPS_API_KEY:
        try:
            url = (
                "https://maps.googleapis.com/maps/api/geocode/json?"
                + urllib.parse.urlencode({"address": query, "key": Config.GOOGLE_MAPS_API_KEY})
            )
            req = urllib.request.Request(url, headers={"User-Agent": "GreenRouteAI/1.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "OK" and data.get("results"):
                    top = data["results"][0]
                    loc = top["geometry"]["location"]
                    return jsonify(
                        {
                            "source": "google_geocoding",
                            "name": top.get("formatted_address", query),
                            "lat": float(loc["lat"]),
                            "lng": float(loc["lng"]),
                        }
                    )
        except Exception:
            pass

    # 2. Fallback to OpenStreetMap Nominatim
    try:
        nom_url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
            {"q": query, "format": "json", "limit": 3}
        )
        req = urllib.request.Request(nom_url, headers={"User-Agent": "GreenRouteAI-CampusTwin/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            items = json.loads(resp.read().decode("utf-8"))
            if items:
                top = items[0]
                return jsonify(
                    {
                        "source": "nominatim_osm",
                        "name": top.get("display_name", query),
                        "lat": float(top["lat"]),
                        "lng": float(top["lon"]),
                    }
                )
    except Exception as exc:
        return jsonify({"error": f"Geocoding lookup failed: {exc}"}), 502

    return jsonify({"error": f"No campus or location found for '{query}'."}), 404
