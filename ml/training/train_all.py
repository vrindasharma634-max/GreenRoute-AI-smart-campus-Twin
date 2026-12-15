"""
GreenRoute AI - End-to-End Machine Learning Training & Evaluation Pipeline

Performs temporal train/test splitting (chronological 80/20 split by timestamp
to prevent future data leakage), fits preprocessing + ML estimators, computes
comprehensive evaluation metrics and global SHAP feature importances, and
persists artifacts with joblib to `ml/models/`.
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.preprocessing.pipelines import (
    ANOMALY_FEATURES,
    CROWD_CLASSES,
    FEATURE_DISPLAY_NAMES,
    PARKING_ALL_FEATURES,
    PARKING_CATEGORICAL_FEATURES,
    PARKING_NUMERIC_FEATURES,
    RISK_ALL_FEATURES,
    RISK_CATEGORICAL_FEATURES,
    RISK_CLASSES,
    RISK_NUMERIC_FEATURES,
    SCHEDULE_ALL_FEATURES,
    SCHEDULE_CATEGORICAL_FEATURES,
    SCHEDULE_NUMERIC_FEATURES,
    TRAFFIC_ALL_FEATURES,
    TRAFFIC_CATEGORICAL_FEATURES,
    TRAFFIC_CLASSES,
    TRAFFIC_NUMERIC_FEATURES,
    build_preprocessor,
    get_feature_group_map,
)

BASE_ML_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_ML_DIR / "data"
MODEL_DIR = BASE_ML_DIR / "models"
RANDOM_SEED = 42


def _temporal_split(df: pd.DataFrame, train_ratio: float = 0.80) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split DataFrame chronologically by unique timestamps to prevent leakage."""
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    unique_ts = df_sorted["timestamp"].unique()
    split_idx = int(len(unique_ts) * train_ratio)
    cutoff_ts = unique_ts[split_idx]
    train_df = df_sorted[df_sorted["timestamp"] < cutoff_ts].copy()
    test_df = df_sorted[df_sorted["timestamp"] >= cutoff_ts].copy()
    return train_df, test_df, str(cutoff_ts)


def _aggregate_global_shap(
    shap_vals: np.ndarray,
    group_map: list[tuple[str, str]],
) -> list[dict]:
    """
    Aggregate mean(|SHAP|) across one-hot encoded groups back to logical input features.
    Handles both 2D (n_samples, n_features) and 3D (n_samples, n_features, n_classes) arrays.
    """
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        # Mean absolute SHAP across samples and classes
        per_col = np.mean(np.abs(arr), axis=(0, 2))
    else:
        per_col = np.mean(np.abs(arr), axis=0)

    grouped: dict[str, float] = {}
    for idx, (_, orig_feat) in enumerate(group_map):
        grouped[orig_feat] = grouped.get(orig_feat, 0.0) + float(per_col[idx])

    total = sum(grouped.values()) or 1.0
    items = [
        {
            "feature": k,
            "label": FEATURE_DISPLAY_NAMES.get(k, k),
            "importance": round(v, 5),
            "share_pct": round((v / total) * 100.0, 2),
        }
        for k, v in grouped.items()
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, labels: list[str]) -> dict:
    """Compute multiclass classification metrics safely."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist()
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
    except ValueError:
        roc_auc = None

    return {
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1_w, 4),
        "f1_macro": round(f1_m, 4),
        "roc_auc_ovr_weighted": round(roc_auc, 4) if roc_auc is not None else None,
        "labels": labels,
        "confusion_matrix": cm,
    }


def train_all_models() -> dict:
    """Train all GreenRoute AI models, evaluate on temporal holdout, and save artifacts."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    traffic_csv = DATA_DIR / "campus_traffic.csv"
    parking_csv = DATA_DIR / "campus_parking.csv"

    if not traffic_csv.exists() or not parking_csv.exists():
        raise FileNotFoundError(
            "Dataset files not found in ml/data/. Run `python -m ml.generate_dataset` first."
        )

    traffic_df = pd.read_csv(traffic_csv)
    parking_df = pd.read_csv(parking_csv)

    train_df, test_df, traffic_cutoff = _temporal_split(traffic_df, train_ratio=0.80)
    p_train_df, p_test_df, parking_cutoff = _temporal_split(parking_df, train_ratio=0.80)

    # ------------------------------------------------------------------
    # 1. Traffic Level Classifier (XGBoost + RF benchmark)
    # ------------------------------------------------------------------
    traffic_label_to_idx = {lbl: idx for idx, lbl in enumerate(TRAFFIC_CLASSES)}
    y_traf_train = train_df["traffic_level"].map(traffic_label_to_idx).to_numpy()
    y_traf_test = test_df["traffic_level"].map(traffic_label_to_idx).to_numpy()

    traf_preproc = build_preprocessor(TRAFFIC_NUMERIC_FEATURES, TRAFFIC_CATEGORICAL_FEATURES)
    X_traf_train = traf_preproc.fit_transform(train_df[TRAFFIC_ALL_FEATURES])
    X_traf_test = traf_preproc.transform(test_df[TRAFFIC_ALL_FEATURES])
    traf_feature_names = list(traf_preproc.get_feature_names_out())
    traf_group_map = get_feature_group_map(traf_preproc, TRAFFIC_NUMERIC_FEATURES, TRAFFIC_CATEGORICAL_FEATURES)

    xgb_traffic = XGBClassifier(
        n_estimators=180,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.88,
        colsample_bytree=0.88,
        objective="multi:softprob",
        num_class=len(TRAFFIC_CLASSES),
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    xgb_traffic.fit(X_traf_train, y_traf_train)

    y_traf_pred = xgb_traffic.predict(X_traf_test)
    y_traf_prob = xgb_traffic.predict_proba(X_traf_test)
    xgb_traf_metrics = _classification_metrics(y_traf_test, y_traf_pred, y_traf_prob, TRAFFIC_CLASSES)

    # Benchmark Random Forest on identical split for comparison
    rf_traffic_bench = RandomForestClassifier(
        n_estimators=160,
        max_depth=14,
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    rf_traffic_bench.fit(X_traf_train, y_traf_train)
    rf_traf_metrics = _classification_metrics(
        y_traf_test,
        rf_traffic_bench.predict(X_traf_test),
        rf_traffic_bench.predict_proba(X_traf_test),
        TRAFFIC_CLASSES,
    )

    # Global SHAP for Traffic Classifier
    sample_n = min(240, X_traf_test.shape[0])
    traf_explainer = shap.TreeExplainer(xgb_traffic)
    traf_shap_sample = traf_explainer.shap_values(X_traf_test[:sample_n])
    traf_global_shap = _aggregate_global_shap(traf_shap_sample, traf_group_map)

    joblib.dump(
        {
            "model": xgb_traffic,
            "preprocessor": traf_preproc,
            "classes": TRAFFIC_CLASSES,
            "numeric_features": TRAFFIC_NUMERIC_FEATURES,
            "categorical_features": TRAFFIC_CATEGORICAL_FEATURES,
            "all_features": TRAFFIC_ALL_FEATURES,
            "transformed_feature_names": traf_feature_names,
            "group_map": traf_group_map,
            "global_shap": traf_global_shap,
            "model_name": "XGBoost Classifier",
        },
        MODEL_DIR / "traffic_classifier.joblib",
    )

    # ------------------------------------------------------------------
    # 2. Congestion Score Regressor (Random Forest Regressor)
    # ------------------------------------------------------------------
    y_cong_train = train_df["congestion_score"].to_numpy()
    y_cong_test = test_df["congestion_score"].to_numpy()

    cong_regressor = RandomForestRegressor(
        n_estimators=160,
        max_depth=16,
        min_samples_leaf=3,
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    cong_regressor.fit(X_traf_train, y_cong_train)
    y_cong_pred = cong_regressor.predict(X_traf_test)

    cong_metrics = {
        "mae": round(float(mean_absolute_error(y_cong_test, y_cong_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_cong_test, y_cong_pred)), 3),
        "r2": round(float(r2_score(y_cong_test, y_cong_pred)), 4),
    }

    cong_explainer = shap.TreeExplainer(cong_regressor)
    cong_shap_sample = cong_explainer.shap_values(X_traf_test[:sample_n])
    cong_global_shap = _aggregate_global_shap(cong_shap_sample, traf_group_map)

    joblib.dump(
        {
            "model": cong_regressor,
            "preprocessor": traf_preproc,
            "numeric_features": TRAFFIC_NUMERIC_FEATURES,
            "categorical_features": TRAFFIC_CATEGORICAL_FEATURES,
            "all_features": TRAFFIC_ALL_FEATURES,
            "transformed_feature_names": traf_feature_names,
            "group_map": traf_group_map,
            "global_shap": cong_global_shap,
            "model_name": "Random Forest Regressor",
        },
        MODEL_DIR / "congestion_regressor.joblib",
    )

    # ------------------------------------------------------------------
    # 3. Road Risk Classifier (Random Forest Classifier)
    # ------------------------------------------------------------------
    risk_label_to_idx = {lbl: idx for idx, lbl in enumerate(RISK_CLASSES)}
    y_risk_train = train_df["risk_level"].map(risk_label_to_idx).to_numpy()
    y_risk_test = test_df["risk_level"].map(risk_label_to_idx).to_numpy()

    risk_preproc = build_preprocessor(RISK_NUMERIC_FEATURES, RISK_CATEGORICAL_FEATURES)
    X_risk_train = risk_preproc.fit_transform(train_df[RISK_ALL_FEATURES])
    X_risk_test = risk_preproc.transform(test_df[RISK_ALL_FEATURES])
    risk_feature_names = list(risk_preproc.get_feature_names_out())
    risk_group_map = get_feature_group_map(risk_preproc, RISK_NUMERIC_FEATURES, RISK_CATEGORICAL_FEATURES)

    risk_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    risk_clf.fit(X_risk_train, y_risk_train)

    y_risk_pred = risk_clf.predict(X_risk_test)
    y_risk_prob = risk_clf.predict_proba(X_risk_test)
    risk_metrics = _classification_metrics(y_risk_test, y_risk_pred, y_risk_prob, RISK_CLASSES)

    risk_explainer = shap.TreeExplainer(risk_clf)
    risk_shap_sample = risk_explainer.shap_values(X_risk_test[:sample_n])
    risk_global_shap = _aggregate_global_shap(risk_shap_sample, risk_group_map)

    joblib.dump(
        {
            "model": risk_clf,
            "preprocessor": risk_preproc,
            "classes": RISK_CLASSES,
            "numeric_features": RISK_NUMERIC_FEATURES,
            "categorical_features": RISK_CATEGORICAL_FEATURES,
            "all_features": RISK_ALL_FEATURES,
            "transformed_feature_names": risk_feature_names,
            "group_map": risk_group_map,
            "global_shap": risk_global_shap,
            "model_name": "Random Forest Risk Classifier",
        },
        MODEL_DIR / "risk_classifier.joblib",
    )

    # ------------------------------------------------------------------
    # 4. Traffic Anomaly Detector (Isolation Forest - Unsupervised)
    # ------------------------------------------------------------------
    anom_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_anom_train = anom_pipe.fit_transform(train_df[ANOMALY_FEATURES])
    X_anom_test = anom_pipe.transform(test_df[ANOMALY_FEATURES])

    iso_forest = IsolationForest(
        n_estimators=180,
        contamination=0.026,
        max_samples="auto",
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    iso_forest.fit(X_anom_train)

    # Predict on temporal test split: IsolationForest outputs -1 for anomaly, 1 for normal
    raw_anom_pred = iso_forest.predict(X_anom_test)
    y_anom_pred = (raw_anom_pred == -1).astype(int)
    y_anom_true = test_df["is_anomaly"].to_numpy().astype(int)
    # Higher score = more anomalous
    anom_scores = -iso_forest.decision_function(X_anom_test)

    try:
        anom_roc = float(roc_auc_score(y_anom_true, anom_scores))
    except ValueError:
        anom_roc = None

    anom_metrics = {
        "precision": round(float(precision_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
        "roc_auc": round(anom_roc, 4) if anom_roc is not None else None,
        "test_true_anomalies": int(y_anom_true.sum()),
        "test_detected_anomalies": int(y_anom_pred.sum()),
        "contamination": 0.026,
    }

    # Save training feature stats for transparent root-cause explanation of detected anomalies
    feature_stats = {}
    for col in ANOMALY_FEATURES:
        feature_stats[col] = {
            "mean": float(train_df[col].mean()),
            "std": float(max(train_df[col].std(), 1e-6)),
            "p05": float(train_df[col].quantile(0.05)),
            "p95": float(train_df[col].quantile(0.95)),
        }

    joblib.dump(
        {
            "model": iso_forest,
            "preprocessor": anom_pipe,
            "features": ANOMALY_FEATURES,
            "feature_stats": feature_stats,
            "model_name": "Isolation Forest",
        },
        MODEL_DIR / "anomaly_detector.joblib",
    )

    # ------------------------------------------------------------------
    # 5. Smart Parking Occupancy Regressor (Random Forest Regressor)
    # ------------------------------------------------------------------
    park_preproc = build_preprocessor(PARKING_NUMERIC_FEATURES, PARKING_CATEGORICAL_FEATURES)
    X_park_train = park_preproc.fit_transform(p_train_df[PARKING_ALL_FEATURES])
    X_park_test = park_preproc.transform(p_test_df[PARKING_ALL_FEATURES])

    y_park_train = p_train_df["future_occupancy_pct"].to_numpy()
    y_park_test = p_test_df["future_occupancy_pct"].to_numpy()

    park_reg = RandomForestRegressor(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=3,
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    park_reg.fit(X_park_train, y_park_train)
    y_park_pred = park_reg.predict(X_park_test)

    park_metrics = {
        "mae_pct": round(float(mean_absolute_error(y_park_test, y_park_pred)), 3),
        "rmse_pct": round(float(root_mean_squared_error(y_park_test, y_park_pred)), 3),
        "r2": round(float(r2_score(y_park_test, y_park_pred)), 4),
    }

    joblib.dump(
        {
            "model": park_reg,
            "preprocessor": park_preproc,
            "numeric_features": PARKING_NUMERIC_FEATURES,
            "categorical_features": PARKING_CATEGORICAL_FEATURES,
            "all_features": PARKING_ALL_FEATURES,
            "model_name": "Random Forest Parking Regressor",
        },
        MODEL_DIR / "parking_regressor.joblib",
    )

    # ------------------------------------------------------------------
    # 6. Academic Schedule-Aware Pedestrian Demand & Crowd Level Models
    # ------------------------------------------------------------------
    schedule_csv = DATA_DIR / "campus_schedule_mobility.csv"
    sched_report = {}
    if schedule_csv.exists():
        sched_df = pd.read_csv(schedule_csv)
        s_train_df, s_test_df, sched_cutoff = _temporal_split(sched_df, train_ratio=0.80)

        sched_preproc = build_preprocessor(SCHEDULE_NUMERIC_FEATURES, SCHEDULE_CATEGORICAL_FEATURES)
        X_sched_train = sched_preproc.fit_transform(s_train_df[SCHEDULE_ALL_FEATURES])
        X_sched_test = sched_preproc.transform(s_test_df[SCHEDULE_ALL_FEATURES])
        sched_feat_names = list(sched_preproc.get_feature_names_out())
        sched_group_map = get_feature_group_map(sched_preproc, SCHEDULE_NUMERIC_FEATURES, SCHEDULE_CATEGORICAL_FEATURES)

        # 6a. Pedestrian Demand Regressor
        y_dem_train = s_train_df["expected_pedestrian_demand"].to_numpy()
        y_dem_test = s_test_df["expected_pedestrian_demand"].to_numpy()
        sched_reg = RandomForestRegressor(
            n_estimators=140,
            max_depth=16,
            min_samples_leaf=3,
            random_state=RANDOM_SEED,
            n_jobs=4,
        )
        sched_reg.fit(X_sched_train, y_dem_train)
        y_dem_pred = sched_reg.predict(X_sched_test)
        dem_metrics = {
            "mae": round(float(mean_absolute_error(y_dem_test, y_dem_pred)), 3),
            "rmse": round(float(root_mean_squared_error(y_dem_test, y_dem_pred)), 3),
            "r2": round(float(r2_score(y_dem_test, y_dem_pred)), 4),
        }

        sched_explainer = shap.TreeExplainer(sched_reg)
        sched_shap_sample = sched_explainer.shap_values(X_sched_test[:min(200, X_sched_test.shape[0])])
        sched_global_shap = _aggregate_global_shap(sched_shap_sample, sched_group_map)

        joblib.dump(
            {
                "model": sched_reg,
                "preprocessor": sched_preproc,
                "numeric_features": SCHEDULE_NUMERIC_FEATURES,
                "categorical_features": SCHEDULE_CATEGORICAL_FEATURES,
                "all_features": SCHEDULE_ALL_FEATURES,
                "transformed_feature_names": sched_feat_names,
                "group_map": sched_group_map,
                "global_shap": sched_global_shap,
                "model_name": "Random Forest Schedule Demand Regressor",
            },
            MODEL_DIR / "schedule_demand_regressor.joblib",
        )

        # 6b. Crowd Level Classifier (XGBoost)
        crowd_to_idx = {c: i for i, c in enumerate(CROWD_CLASSES)}
        y_crd_train = s_train_df["crowd_level"].map(crowd_to_idx).to_numpy()
        y_crd_test = s_test_df["crowd_level"].map(crowd_to_idx).to_numpy()

        crowd_clf = XGBClassifier(
            n_estimators=160,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.88,
            colsample_bytree=0.88,
            objective="multi:softprob",
            num_class=len(CROWD_CLASSES),
            eval_metric="mlogloss",
            random_state=RANDOM_SEED,
            n_jobs=4,
        )
        crowd_clf.fit(X_sched_train, y_crd_train)
        crowd_metrics = _classification_metrics(
            y_crd_test,
            crowd_clf.predict(X_sched_test),
            crowd_clf.predict_proba(X_sched_test),
            CROWD_CLASSES,
        )

        joblib.dump(
            {
                "model": crowd_clf,
                "preprocessor": sched_preproc,
                "classes": CROWD_CLASSES,
                "numeric_features": SCHEDULE_NUMERIC_FEATURES,
                "categorical_features": SCHEDULE_CATEGORICAL_FEATURES,
                "all_features": SCHEDULE_ALL_FEATURES,
                "transformed_feature_names": sched_feat_names,
                "group_map": sched_group_map,
                "global_shap": sched_global_shap,
                "model_name": "XGBoost Schedule Crowd Classifier",
            },
            MODEL_DIR / "schedule_crowd_classifier.joblib",
        )

        sched_report = {
            "schedule_demand_regressor": {
                "algorithm": "Random Forest Regressor (5/15/30-min Horizon)",
                "metrics": dem_metrics,
                "global_shap_importance": sched_global_shap,
            },
            "schedule_crowd_classifier": {
                "algorithm": "XGBoost Crowd Classifier",
                "metrics": crowd_metrics,
            },
        }

    # ------------------------------------------------------------------
    # Persist comprehensive evaluation report
    # ------------------------------------------------------------------
    report = {
        "trained_at": datetime.now().isoformat(),
        "random_seed": RANDOM_SEED,
        "validation_strategy": "Chronological Temporal Split (80% earliest timestamps train / 20% latest timestamps test)",
        "dataset_disclosure": (
            "Trained on synthetic campus mobility dataset (seed=42). Metrics reflect "
            "holdout performance on simulated temporal test data, not real-world accident logs."
        ),
        "split_info": {
            "traffic_train_rows": int(len(train_df)),
            "traffic_test_rows": int(len(test_df)),
            "traffic_cutoff_timestamp": traffic_cutoff,
            "parking_train_rows": int(len(p_train_df)),
            "parking_test_rows": int(len(p_test_df)),
            "parking_cutoff_timestamp": parking_cutoff,
        },
        "models": {
            "traffic_classifier": {
                "algorithm": "XGBoost Classifier (multi:softprob)",
                "benchmark_comparison": {
                    "xgboost_f1_weighted": xgb_traf_metrics["f1_weighted"],
                    "random_forest_f1_weighted": rf_traf_metrics["f1_weighted"],
                    "xgboost_accuracy": xgb_traf_metrics["accuracy"],
                    "random_forest_accuracy": rf_traf_metrics["accuracy"],
                },
                "metrics": xgb_traf_metrics,
                "global_shap_importance": traf_global_shap,
            },
            "congestion_regressor": {
                "algorithm": "Random Forest Regressor",
                "metrics": cong_metrics,
                "global_shap_importance": cong_global_shap,
            },
            "risk_classifier": {
                "algorithm": "Random Forest Classifier (balanced_subsample)",
                "metrics": risk_metrics,
                "global_shap_importance": risk_global_shap,
            },
            "anomaly_detector": {
                "algorithm": "Isolation Forest (unsupervised)",
                "metrics": anom_metrics,
            },
            "parking_regressor": {
                "algorithm": "Random Forest Regressor",
                "metrics": park_metrics,
            },
            **sched_report,
        },
    }

    report_path = MODEL_DIR / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    summary = train_all_models()
    print("Training complete! Summary metrics:")
    print("  Traffic Classifier (XGB):", summary["models"]["traffic_classifier"]["metrics"]["accuracy"], "F1:", summary["models"]["traffic_classifier"]["metrics"]["f1_weighted"])
    print("  Congestion Regressor (RF):", summary["models"]["congestion_regressor"]["metrics"])
    print("  Risk Classifier (RF):", summary["models"]["risk_classifier"]["metrics"]["accuracy"], "F1:", summary["models"]["risk_classifier"]["metrics"]["f1_weighted"])
    print("  Anomaly Detector (IF):", summary["models"]["anomaly_detector"]["metrics"])
    print("  Parking Regressor (RF):", summary["models"]["parking_regressor"]["metrics"])
