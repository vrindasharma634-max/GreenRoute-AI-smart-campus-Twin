"""
GreenRoute AI - Synthetic Campus Mobility Dataset Generator

Generates reproducible, chronologically ordered synthetic datasets for:
1. Campus Traffic & Road Risk (`ml/data/campus_traffic.csv`)
2. Campus Smart Parking (`ml/data/campus_parking.csv`)
3. Dataset Metadata & Disclosure (`ml/data/dataset_metadata.json`)

DISCLOSURE:
All datasets generated here are 100% synthetic (deterministic seed=42) designed
to model realistic university campus traffic dynamics (class-change surges,
weather visibility drops, speed-density relationships, pedestrian conflicts).
No real-world accident or sensor accuracy is claimed.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from ml.campus_network import ACADEMIC_TIMETABLE, PARKING_AREAS, get_campus_roads

DATA_DIR = Path(__file__).resolve().parent / "data"

WEATHER_CONDITIONS = ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"]
WEATHER_PROBS = [0.46, 0.24, 0.14, 0.08, 0.08]
WEATHER_SPEED_FACTOR = {
    "Clear": 1.00,
    "Cloudy": 0.96,
    "Light Rain": 0.84,
    "Heavy Rain": 0.68,
    "Fog": 0.72,
}
WEATHER_VISIBILITY = {
    "Clear": (900, 1000),
    "Cloudy": (700, 900),
    "Light Rain": (400, 680),
    "Heavy Rain": (180, 380),
    "Fog": (100, 300),
}
WEATHER_RISK_PENALTY = {
    "Clear": 0.0,
    "Cloudy": 4.0,
    "Light Rain": 14.0,
    "Heavy Rain": 27.0,
    "Fog": 24.0,
}


def _hour_demand_curve(hour: int, is_weekend: int) -> tuple[float, float]:
    """Return (vehicle_demand_factor, pedestrian_demand_factor) for a campus hour."""
    if is_weekend:
        # Lighter campus activity peaking midday/evening
        v = 0.25 + 0.35 * np.exp(-0.5 * ((hour - 14) / 3.5) ** 2)
        p = 0.20 + 0.35 * np.exp(-0.5 * ((hour - 16) / 3.5) ** 2)
        return float(v), float(p)

    # Weekday: morning arrival (8-10), midday class transition (12-14), evening exit (17-19)
    morning = 0.95 * np.exp(-0.5 * ((hour - 9) / 1.4) ** 2)
    midday = 0.68 * np.exp(-0.5 * ((hour - 13) / 1.5) ** 2)
    evening = 0.90 * np.exp(-0.5 * ((hour - 17.5) / 1.5) ** 2)
    base = 0.12 if 6 <= hour <= 22 else 0.04
    v_factor = base + max(morning, midday, evening)

    ped_morning = 0.82 * np.exp(-0.5 * ((hour - 9.2) / 1.3) ** 2)
    ped_lunch = 1.00 * np.exp(-0.5 * ((hour - 13) / 1.3) ** 2)
    ped_eve = 0.78 * np.exp(-0.5 * ((hour - 17) / 1.6) ** 2)
    p_factor = 0.08 + max(ped_morning, ped_lunch, ped_eve)
    return float(v_factor), float(p_factor)


def generate_traffic_dataset(seed: int = 42, days: int = 21) -> pd.DataFrame:
    """Generate 21 days x 24 hours x 17 campus roads = 8,568 chronological records."""
    rng = np.random.default_rng(seed)
    roads = get_campus_roads()
    start_dt = datetime(2026, 11, 1, 0, 0, 0)

    # Pre-generate hourly campus weather so all roads share coherent weather at timestamp t
    total_hours = days * 24
    hourly_weather = rng.choice(WEATHER_CONDITIONS, size=total_hours, p=WEATHER_PROBS)

    rows = []
    # Track rolling historical occupancy per road for realistic lag feature
    prev_occ = {r["road_id"]: 18.0 for r in roads}

    for h_idx in range(total_hours):
        ts = start_dt + timedelta(hours=h_idx)
        hour = ts.hour
        dow = ts.weekday()  # 0=Mon .. 6=Sun
        is_weekend = 1 if dow >= 5 else 0
        weather = str(hourly_weather[h_idx])
        vis_lo, vis_hi = WEATHER_VISIBILITY[weather]
        base_vis = rng.uniform(vis_lo, vis_hi)
        v_curve, p_curve = _hour_demand_curve(hour, is_weekend)

        for r in roads:
            road_factor = r["base_traffic_factor"]
            ped_zone = r["pedestrian_zone"]
            lanes = r["lanes"]
            speed_limit = r["speed_limit"]

            # Vehicle & pedestrian counts driven by temporal curve + road character
            mean_vehicles = max(3.0, 95.0 * v_curve * road_factor * (0.65 + 0.35 * lanes / 2.0))
            vehicle_count = int(np.clip(rng.normal(mean_vehicles, max(3.0, mean_vehicles * 0.14)), 2, 165))

            mean_peds = max(2.0, 145.0 * p_curve * (0.4 + 0.9 * ped_zone))
            if weather in ("Heavy Rain", "Fog"):
                mean_peds *= 0.65
            pedestrian_count = int(np.clip(rng.normal(mean_peds, max(3.0, mean_peds * 0.16)), 0, 260))

            visibility = float(np.clip(base_vis + rng.normal(0, 25), 60.0, 1000.0))

            # Road occupancy (%) derived from vehicle density per lane + pedestrian friction
            capacity = 75.0 * lanes
            raw_occ = (vehicle_count / capacity) * 100.0 + (pedestrian_count * ped_zone * 0.10)
            occupancy = float(np.clip(raw_occ + rng.normal(0, 3.2), 3.0, 99.0))

            # Greenshields-inspired speed-density relationship + weather impact
            congestion_ratio = occupancy / 100.0
            free_flow = speed_limit * WEATHER_SPEED_FACTOR[weather]
            ped_drag = 1.0 - min(0.32, (pedestrian_count / 260.0) * ped_zone * 0.35)
            avg_speed = free_flow * max(0.18, (1.0 - 0.78 * (congestion_ratio ** 1.25))) * ped_drag
            avg_speed = float(np.clip(avg_speed + rng.normal(0, 1.8), 4.0, speed_limit + 5.0))

            # Inject ~2.5% realistic traffic anomalies (incidents, stalled vehicles, sudden surges)
            is_anomaly = 0
            anomaly_type = "Normal"
            if rng.random() < 0.025:
                is_anomaly = 1
                kind = rng.choice(["Sudden Bottleneck", "Pedestrian Surge", "Speed Drop Incident"])
                anomaly_type = str(kind)
                if kind == "Sudden Bottleneck":
                    vehicle_count = int(np.clip(vehicle_count + rng.integers(55, 95), 70, 185))
                    occupancy = float(np.clip(rng.uniform(82, 99), 80, 99.5))
                    avg_speed = float(np.clip(rng.uniform(3.5, 9.5), 3.0, 11.0))
                elif kind == "Pedestrian Surge":
                    pedestrian_count = int(rng.integers(210, 320))
                    occupancy = float(np.clip(occupancy + 26.0, 55, 97))
                    avg_speed = float(np.clip(avg_speed * 0.52, 4.0, 16.0))
                else:  # Speed Drop Incident
                    avg_speed = float(np.clip(rng.uniform(4.0, 8.5), 3.5, 9.5))
                    occupancy = float(np.clip(occupancy + 32.0, 68, 98))

            # Ground-truth congestion score (0-100) from physical traffic state
            speed_deficit = max(0.0, (speed_limit - avg_speed) / speed_limit) * 100.0
            vol_ratio = min(100.0, (vehicle_count / (80.0 * lanes)) * 100.0)
            ped_pressure = min(100.0, (pedestrian_count / 240.0) * 100.0 * (0.4 + 0.6 * ped_zone))
            congestion_score = float(
                np.clip(
                    0.42 * occupancy
                    + 0.28 * speed_deficit
                    + 0.20 * vol_ratio
                    + 0.10 * ped_pressure
                    + rng.normal(0, 1.8),
                    0.0,
                    100.0,
                )
            )

            if congestion_score < 32:
                traffic_level = "Low"
            elif congestion_score < 58:
                traffic_level = "Medium"
            elif congestion_score < 78:
                traffic_level = "High"
            else:
                traffic_level = "Severe"

            # Ground-truth road risk score (0-100) driven by pedestrian-vehicle conflict,
            # low visibility, weather, speed mismatch, narrow road width, historical incident rate
            ped_conflict = min(1.0, (vehicle_count * pedestrian_count) / 14000.0) * (0.45 + 0.55 * ped_zone)
            vis_hazard = max(0.0, (550.0 - visibility) / 550.0)
            speed_risk = min(1.0, (avg_speed / max(15.0, speed_limit)) * (pedestrian_count / 180.0))
            width_penalty = max(0.0, (8.5 - r["width_m"]) / 4.0)

            risk_score = float(
                np.clip(
                    28.0 * ped_conflict
                    + 22.0 * vis_hazard
                    + WEATHER_RISK_PENALTY[weather]
                    + 16.0 * speed_risk
                    + 14.0 * (occupancy / 100.0)
                    + 18.0 * r["historical_incident_rate"]
                    + 8.0 * width_penalty
                    + (12.0 if is_anomaly else 0.0)
                    + rng.normal(0, 2.0),
                    0.0,
                    100.0,
                )
            )

            if risk_score < 24:
                risk_level = "Low Risk"
            elif risk_score < 42:
                risk_level = "Moderate Risk"
            elif risk_score < 60:
                risk_level = "High Risk"
            else:
                risk_level = "Critical Risk"

            hist_occ = round(prev_occ[r["road_id"]], 2)
            prev_occ[r["road_id"]] = 0.65 * occupancy + 0.35 * prev_occ[r["road_id"]]

            rows.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "road_id": r["road_id"],
                    "road_name": r["road_name"],
                    "road_type": r["road_type"],
                    "speed_limit": speed_limit,
                    "lanes": lanes,
                    "pedestrian_zone": ped_zone,
                    "historical_incident_rate": r["historical_incident_rate"],
                    "hour": hour,
                    "day_of_week": dow,
                    "is_weekend": is_weekend,
                    "weather": weather,
                    "visibility": round(visibility, 1),
                    "vehicle_count": vehicle_count,
                    "pedestrian_count": pedestrian_count,
                    "average_speed": round(avg_speed, 2),
                    "occupancy": round(occupancy, 2),
                    "historical_avg_occupancy": hist_occ,
                    "congestion_score": round(congestion_score, 2),
                    "traffic_level": traffic_level,
                    "risk_score": round(risk_score, 2),
                    "risk_level": risk_level,
                    "is_anomaly": is_anomaly,
                    "anomaly_type": anomaly_type,
                }
            )

    return pd.DataFrame(rows)


def generate_parking_dataset(seed: int = 42, days: int = 21) -> pd.DataFrame:
    """Generate 21 days x 24 hours x 5 parking zones = 2,520 chronological records."""
    rng = np.random.default_rng(seed + 101)
    start_dt = datetime(2026, 11, 1, 0, 0, 0)
    total_hours = days * 24

    rows = []
    for area in PARKING_AREAS:
        cap = area["total_spaces"]
        mult = area["peak_multiplier"]
        prev_pct = 15.0

        # Build hourly trajectory first so future_occupied (t+1h) is genuinely temporal
        hourly_occ = []
        hourly_meta = []
        for h_idx in range(total_hours + 1):
            ts = start_dt + timedelta(hours=h_idx)
            hour = ts.hour
            dow = ts.weekday()
            is_weekend = 1 if dow >= 5 else 0
            weather = str(rng.choice(WEATHER_CONDITIONS, p=[0.48, 0.24, 0.14, 0.07, 0.07]))

            if is_weekend:
                demand = 0.18 + 0.30 * np.exp(-0.5 * ((hour - 15) / 3.5) ** 2)
            else:
                if "Hostel" in area["area_name"]:
                    # Residential parking fills overnight and empties midday
                    demand = 0.72 - 0.35 * np.exp(-0.5 * ((hour - 13) / 3.2) ** 2)
                else:
                    demand = 0.12 + 0.78 * np.exp(-0.5 * ((hour - 12.5) / 3.3) ** 2)

            if weather in ("Light Rain", "Heavy Rain"):
                demand *= 1.08  # More people drive when raining

            target_pct = np.clip(demand * mult * 100.0 + rng.normal(0, 4.5), 5.0, 98.0)
            smoothed_pct = float(np.clip(0.68 * target_pct + 0.32 * prev_pct, 4.0, 99.0))
            occupied = int(round((smoothed_pct / 100.0) * cap))
            hourly_occ.append((occupied, round((occupied / cap) * 100.0, 2), round(prev_pct, 2)))
            hourly_meta.append((ts, hour, dow, is_weekend, weather))
            prev_pct = smoothed_pct

        for h_idx in range(total_hours):
            ts, hour, dow, is_weekend, weather = hourly_meta[h_idx]
            curr_occ, curr_pct, hist_pct = hourly_occ[h_idx]
            fut_occ, fut_pct, _ = hourly_occ[h_idx + 1]
            rows.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "area_id": area["area_id"],
                    "area_name": area["area_name"],
                    "total_spaces": cap,
                    "hour": hour,
                    "day_of_week": dow,
                    "is_weekend": is_weekend,
                    "weather": weather,
                    "current_occupied": curr_occ,
                    "current_occupancy_pct": curr_pct,
                    "historical_occupancy_pct": hist_pct,
                    "future_occupied": fut_occ,
                    "future_occupancy_pct": fut_pct,
                }
            )

    df = pd.DataFrame(rows).sort_values(["timestamp", "area_id"]).reset_index(drop=True)
    return df


EVENT_TYPES = ["None", "College Fest", "Examination", "Seminar", "Placement Drive", "Sports Event", "Cultural Event", "Workshop"]
EVENT_ATTENDANCE_RANGE = {
    "None": (0, 0),
    "College Fest": (650, 1400),
    "Examination": (450, 950),
    "Seminar": (120, 320),
    "Placement Drive": (220, 520),
    "Sports Event": (350, 850),
    "Cultural Event": (400, 1000),
    "Workshop": (80, 220),
}


def generate_schedule_mobility_dataset(seed: int = 42, days: int = 16) -> pd.DataFrame:
    """
    Generate academic schedule-aware campus crowd & pedestrian demand dataset
    with 5-min, 15-min, and 30-min forecast horizons (16 days x 16 hours x 17 roads x 3 horizons = 13,056 rows).
    """
    rng = np.random.default_rng(seed + 202)
    roads = get_campus_roads()
    start_dt = datetime(2026, 11, 1, 7, 0, 0)
    rows = []

    for d_idx in range(days):
        day_dt = start_dt + timedelta(days=d_idx)
        dow = day_dt.weekday()
        is_weekend = 1 if dow >= 5 else 0

        # Sample whether this day has a campus event
        day_event = "None" if rng.random() < 0.62 else str(rng.choice(EVENT_TYPES[1:]))
        ev_lo, ev_hi = EVENT_ATTENDANCE_RANGE[day_event]
        day_attendance = int(rng.integers(ev_lo, ev_hi + 1)) if day_event != "None" else 0

        for hour in range(7, 22):
            ts = day_dt.replace(hour=hour, minute=0, second=0)
            weather = str(rng.choice(WEATHER_CONDITIONS, p=[0.48, 0.24, 0.14, 0.07, 0.07]))
            tt = ACADEMIC_TIMETABLE.get(hour, {"active_classes": 2, "starting": 0, "ending": 0, "students_moving": 160})

            if is_weekend:
                active_cls = int(max(0, tt["active_classes"] * 0.15))
                start_cls = int(max(0, tt["starting"] * 0.15))
                end_cls = int(max(0, tt["ending"] * 0.15))
                moving = int(tt["students_moving"] * 0.28 + rng.normal(0, 20))
            else:
                active_cls = int(max(0, tt["active_classes"] + rng.integers(-2, 3)))
                start_cls = int(max(0, tt["starting"] + rng.integers(-2, 3)))
                end_cls = int(max(0, tt["ending"] + rng.integers(-2, 3)))
                moving = int(max(60, tt["students_moving"] + rng.normal(0, 85)))

            has_event = 1 if (day_event != "None" and 10 <= hour <= 19) else 0
            ev_att = day_attendance if has_event else 0
            ev_type = day_event if has_event else "None"

            for r in roads:
                cap = r["path_capacity"]
                ped_zone = r["pedestrian_zone"]
                base_crowd = max(
                    8.0,
                    (moving * (0.04 + 0.14 * ped_zone))
                    + (end_cls * 4.2 + start_cls * 3.1) * (0.5 + ped_zone)
                    + (ev_att * 0.08 * (0.4 + 0.6 * ped_zone)),
                )
                if weather in ("Heavy Rain", "Fog"):
                    base_crowd *= 0.78

                hist_demand = float(np.clip(base_crowd + rng.normal(0, 10.0), 5.0, 420.0))

                for horizon in (5, 15, 30):
                    # 5-min captures immediate class-bell pulse; 15-min peaks mid-transition; 30-min smooths toward baseline
                    if horizon == 5:
                        h_mult = 1.0 + 0.12 * (end_cls / 20.0)
                    elif horizon == 15:
                        h_mult = 1.06 + 0.18 * ((start_cls + end_cls) / 36.0)
                    else:
                        h_mult = 0.88 + 0.08 * (active_cls / 32.0)

                    expected_demand = float(
                        np.clip(
                            hist_demand * h_mult
                            + (ev_att * 0.025 if has_event else 0.0)
                            + rng.normal(0, 6.5),
                            4.0,
                            450.0,
                        )
                    )
                    load_ratio = expected_demand / max(40.0, cap)
                    if load_ratio < 0.42:
                        crowd_level = "Low"
                    elif load_ratio < 0.75:
                        crowd_level = "Moderate"
                    elif load_ratio < 1.05:
                        crowd_level = "Crowded"
                    else:
                        crowd_level = "Overcrowded"

                    rows.append(
                        {
                            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                            "road_id": r["road_id"],
                            "road_name": r["road_name"],
                            "pathway_mode": r["pathway_mode"],
                            "hour": hour,
                            "minute_slot": int(rng.choice([0, 15, 30, 45])),
                            "day_of_week": dow,
                            "is_weekend": is_weekend,
                            "horizon_min": horizon,
                            "active_classes": active_cls,
                            "starting_classes": start_cls,
                            "ending_classes": end_cls,
                            "enrolled_students_moving": moving,
                            "event_attendance": ev_att,
                            "has_event": has_event,
                            "event_type": ev_type,
                            "path_capacity": cap,
                            "pedestrian_zone": ped_zone,
                            "weather": weather,
                            "historical_crowd_demand": round(hist_demand, 2),
                            "expected_pedestrian_demand": round(expected_demand, 2),
                            "crowd_level": crowd_level,
                        }
                    )

    return pd.DataFrame(rows).sort_values(["timestamp", "road_id", "horizon_min"]).reset_index(drop=True)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    traffic_df = generate_traffic_dataset(seed=42, days=21)
    parking_df = generate_parking_dataset(seed=42, days=21)
    schedule_df = generate_schedule_mobility_dataset(seed=42, days=16)

    traffic_path = DATA_DIR / "campus_traffic.csv"
    parking_path = DATA_DIR / "campus_parking.csv"
    schedule_path = DATA_DIR / "campus_schedule_mobility.csv"
    meta_path = DATA_DIR / "dataset_metadata.json"

    traffic_df.to_csv(traffic_path, index=False)
    parking_df.to_csv(parking_path, index=False)
    schedule_df.to_csv(schedule_path, index=False)

    metadata = {
        "generated_at": datetime.now().isoformat(),
        "random_seed": 42,
        "synthetic_disclosure": (
            "Synthetic campus mobility dataset generated mathematically for academic "
            "demonstration. Does not represent real sensor or police accident data."
        ),
        "traffic_rows": int(len(traffic_df)),
        "parking_rows": int(len(parking_df)),
        "schedule_rows": int(len(schedule_df)),
        "roads_count": int(traffic_df["road_id"].nunique()),
        "parking_areas_count": int(parking_df["area_id"].nunique()),
        "traffic_level_distribution": traffic_df["traffic_level"].value_counts().to_dict(),
        "risk_level_distribution": traffic_df["risk_level"].value_counts().to_dict(),
        "crowd_level_distribution": schedule_df["crowd_level"].value_counts().to_dict(),
        "injected_anomalies_count": int(traffic_df["is_anomaly"].sum()),
        "date_range": {
            "start": str(traffic_df["timestamp"].min()),
            "end": str(traffic_df["timestamp"].max()),
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(f"Generated traffic dataset: {traffic_path} ({len(traffic_df)} rows)")
    print(f"Generated parking dataset: {parking_path} ({len(parking_df)} rows)")
    print(f"Generated schedule dataset: {schedule_path} ({len(schedule_df)} rows)")
    print("Traffic levels:", metadata["traffic_level_distribution"])
    print("Risk levels:", metadata["risk_level_distribution"])
    print("Crowd levels:", metadata["crowd_level_distribution"])
    print("Anomalies:", metadata["injected_anomalies_count"])


if __name__ == "__main__":
    main()
