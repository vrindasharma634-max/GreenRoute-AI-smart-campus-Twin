"""
GreenRoute AI - Feature Preprocessing Pipelines

Defines explicit numeric and categorical feature lists and scikit-learn
ColumnTransformers with missing-value imputation, scaling, and one-hot encoding
so preprocessing is identical during training and inference with zero data leakage.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TRAFFIC_CLASSES = ["Low", "Medium", "High", "Severe"]
RISK_CLASSES = ["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"]
CROWD_CLASSES = ["Low", "Moderate", "Crowded", "Overcrowded"]

TRAFFIC_NUMERIC_FEATURES = [
    "vehicle_count",
    "pedestrian_count",
    "average_speed",
    "occupancy",
    "visibility",
    "hour",
    "day_of_week",
    "is_weekend",
    "speed_limit",
    "lanes",
    "pedestrian_zone",
    "historical_avg_occupancy",
]
TRAFFIC_CATEGORICAL_FEATURES = ["weather", "road_type"]
TRAFFIC_ALL_FEATURES = TRAFFIC_NUMERIC_FEATURES + TRAFFIC_CATEGORICAL_FEATURES

RISK_NUMERIC_FEATURES = [
    "vehicle_count",
    "pedestrian_count",
    "average_speed",
    "occupancy",
    "visibility",
    "hour",
    "day_of_week",
    "is_weekend",
    "speed_limit",
    "lanes",
    "pedestrian_zone",
    "historical_incident_rate",
]
RISK_CATEGORICAL_FEATURES = ["weather", "road_type"]
RISK_ALL_FEATURES = RISK_NUMERIC_FEATURES + RISK_CATEGORICAL_FEATURES

ANOMALY_FEATURES = [
    "vehicle_count",
    "pedestrian_count",
    "average_speed",
    "occupancy",
    "visibility",
    "hour",
    "pedestrian_zone",
    "historical_avg_occupancy",
]

PARKING_NUMERIC_FEATURES = [
    "total_spaces",
    "current_occupied",
    "current_occupancy_pct",
    "historical_occupancy_pct",
    "hour",
    "day_of_week",
    "is_weekend",
]
PARKING_CATEGORICAL_FEATURES = ["area_id", "weather"]
PARKING_ALL_FEATURES = PARKING_NUMERIC_FEATURES + PARKING_CATEGORICAL_FEATURES

SCHEDULE_NUMERIC_FEATURES = [
    "hour",
    "minute_slot",
    "day_of_week",
    "is_weekend",
    "horizon_min",
    "active_classes",
    "starting_classes",
    "ending_classes",
    "enrolled_students_moving",
    "event_attendance",
    "has_event",
    "path_capacity",
    "pedestrian_zone",
    "historical_crowd_demand",
]
SCHEDULE_CATEGORICAL_FEATURES = ["pathway_mode", "weather", "event_type"]
SCHEDULE_ALL_FEATURES = SCHEDULE_NUMERIC_FEATURES + SCHEDULE_CATEGORICAL_FEATURES

FEATURE_DISPLAY_NAMES = {
    "vehicle_count": "Vehicle Count",
    "pedestrian_count": "Pedestrian Count",
    "average_speed": "Average Speed (km/h)",
    "occupancy": "Road Occupancy (%)",
    "visibility": "Visibility (m)",
    "hour": "Hour of Day",
    "day_of_week": "Day of Week",
    "is_weekend": "Weekend Indicator",
    "speed_limit": "Road Speed Limit (km/h)",
    "lanes": "Number of Lanes",
    "pedestrian_zone": "Pedestrian Zone Density",
    "historical_avg_occupancy": "Historical Avg Occupancy (%)",
    "historical_incident_rate": "Historical Incident Rate",
    "weather": "Weather Condition",
    "road_type": "Road Type",
    "total_spaces": "Total Spaces",
    "current_occupied": "Currently Occupied",
    "current_occupancy_pct": "Current Occupancy (%)",
    "historical_occupancy_pct": "Historical Occupancy (%)",
    "area_id": "Parking Zone",
    "minute_slot": "Minute Slot",
    "horizon_min": "Forecast Horizon (min)",
    "active_classes": "Active Classes Count",
    "starting_classes": "Classes Starting",
    "ending_classes": "Classes Ending",
    "enrolled_students_moving": "Enrolled Students Moving",
    "event_attendance": "Campus Event Attendance",
    "has_event": "Active Campus Event",
    "path_capacity": "Pathway Capacity",
    "historical_crowd_demand": "Baseline Crowd Demand",
    "pathway_mode": "Pathway Type",
    "event_type": "Campus Event Category",
}


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer returning dense float arrays."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers = [("num", num_pipe, numeric_features)]

    if categorical_features:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def get_feature_group_map(
    preprocessor: ColumnTransformer,
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[tuple[str, str]]:
    """
    Map each transformed output column name to its original logical feature name.
    Returns list of (transformed_col_name, original_feature_name).
    """
    out_names = list(preprocessor.get_feature_names_out())
    mapping = []
    for col in out_names:
        if col in numeric_features:
            mapping.append((col, col))
        else:
            matched = None
            for cat in categorical_features:
                if col.startswith(f"{cat}_"):
                    matched = cat
                    break
            mapping.append((col, matched or col))
    return mapping
