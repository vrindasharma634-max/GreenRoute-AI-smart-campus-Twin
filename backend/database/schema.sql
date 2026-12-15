-- GreenRoute AI SQLite Schema

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'analyst',
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS roads (
    road_id TEXT PRIMARY KEY,
    road_name TEXT NOT NULL,
    from_node TEXT NOT NULL,
    to_node TEXT NOT NULL,
    from_name TEXT NOT NULL,
    to_name TEXT NOT NULL,
    road_type TEXT NOT NULL,
    speed_limit INTEGER NOT NULL,
    lanes INTEGER NOT NULL,
    width_m REAL NOT NULL,
    distance_m REAL NOT NULL,
    pedestrian_zone REAL NOT NULL,
    accessibility_score REAL NOT NULL,
    historical_incident_rate REAL NOT NULL,
    coordinates_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traffic_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    road_id TEXT NOT NULL,
    road_name TEXT NOT NULL,
    vehicle_count INTEGER NOT NULL,
    pedestrian_count INTEGER NOT NULL,
    average_speed REAL NOT NULL,
    occupancy REAL NOT NULL,
    weather TEXT NOT NULL,
    visibility REAL NOT NULL,
    hour INTEGER NOT NULL,
    day_of_week INTEGER NOT NULL,
    congestion_score REAL NOT NULL,
    traffic_level TEXT NOT NULL,
    risk_score REAL NOT NULL,
    risk_level TEXT NOT NULL,
    is_anomaly INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (road_id) REFERENCES roads(road_id)
);

CREATE INDEX IF NOT EXISTS idx_traffic_ts ON traffic_records(timestamp);
CREATE INDEX IF NOT EXISTS idx_traffic_road ON traffic_records(road_id);

CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    username TEXT NOT NULL,
    road_id TEXT NOT NULL,
    road_name TEXT NOT NULL,
    vehicle_count INTEGER NOT NULL,
    pedestrian_count INTEGER NOT NULL,
    average_speed REAL NOT NULL,
    occupancy REAL NOT NULL,
    weather TEXT NOT NULL,
    visibility REAL NOT NULL,
    hour INTEGER NOT NULL,
    day_of_week INTEGER NOT NULL,
    traffic_level TEXT NOT NULL,
    congestion_score REAL NOT NULL,
    confidence REAL NOT NULL,
    recommended_action TEXT NOT NULL,
    explanation_summary TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    username TEXT NOT NULL,
    road_id TEXT NOT NULL,
    road_name TEXT NOT NULL,
    vehicle_count INTEGER NOT NULL,
    pedestrian_count INTEGER NOT NULL,
    average_speed REAL NOT NULL,
    occupancy REAL NOT NULL,
    weather TEXT NOT NULL,
    visibility REAL NOT NULL,
    road_type TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    risk_score REAL NOT NULL,
    confidence REAL NOT NULL,
    recommended_action TEXT NOT NULL,
    explanation_summary TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS anomaly_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    road_id TEXT NOT NULL,
    road_name TEXT NOT NULL,
    vehicle_count INTEGER NOT NULL,
    pedestrian_count INTEGER NOT NULL,
    average_speed REAL NOT NULL,
    occupancy REAL NOT NULL,
    anomaly_score REAL NOT NULL,
    anomaly_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    is_anomaly INTEGER NOT NULL,
    explanation TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'seed'
);

CREATE INDEX IF NOT EXISTS idx_anomaly_road ON anomaly_records(road_id);

CREATE TABLE IF NOT EXISTS parking_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    area_id TEXT NOT NULL,
    area_name TEXT NOT NULL,
    total_spaces INTEGER NOT NULL,
    occupied_spaces INTEGER NOT NULL,
    occupancy_pct REAL NOT NULL,
    predicted_future_pct REAL NOT NULL,
    predicted_future_occupied INTEGER NOT NULL,
    parking_status TEXT NOT NULL,
    weather TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'seed'
);

CREATE TABLE IF NOT EXISTS route_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    username TEXT NOT NULL,
    start_node TEXT NOT NULL,
    end_node TEXT NOT NULL,
    preference TEXT NOT NULL,
    recommended_route_name TEXT NOT NULL,
    distance_m REAL NOT NULL,
    estimated_time_min REAL NOT NULL,
    risk_score REAL NOT NULL,
    congestion_score REAL NOT NULL,
    route_cost REAL NOT NULL,
    path_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS simulation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    username TEXT NOT NULL,
    road_id TEXT NOT NULL,
    road_name TEXT NOT NULL,
    baseline_traffic_level TEXT NOT NULL,
    modified_traffic_level TEXT NOT NULL,
    baseline_congestion REAL NOT NULL,
    modified_congestion REAL NOT NULL,
    baseline_risk TEXT NOT NULL,
    modified_risk TEXT NOT NULL,
    delta_congestion REAL NOT NULL,
    delta_risk REAL NOT NULL,
    scenario_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS campus_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_name TEXT NOT NULL,
    event_type TEXT NOT NULL,
    building_id TEXT NOT NULL,
    building_name TEXT NOT NULL,
    node_id TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    expected_attendance INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'Scheduled',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS campus_disruptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    road_id TEXT NOT NULL,
    road_name TEXT NOT NULL,
    disruption_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    reason TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS community_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    location_id TEXT NOT NULL,
    location_name TEXT NOT NULL,
    description TEXT NOT NULL,
    photo_name TEXT,
    photo_preview TEXT,
    status TEXT NOT NULL DEFAULT 'Pending',
    reported_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    verified_by TEXT
);

CREATE TABLE IF NOT EXISTS shuttle_status (
    route_id TEXT PRIMARY KEY,
    route_name TEXT NOT NULL,
    current_stop TEXT NOT NULL,
    delay_min INTEGER NOT NULL DEFAULT 0,
    crowd_level TEXT NOT NULL DEFAULT 'Moderate',
    status TEXT NOT NULL DEFAULT 'On Time',
    updated_at TEXT NOT NULL
);
