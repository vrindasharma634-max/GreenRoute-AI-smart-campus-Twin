"""
GreenRoute AI - Real SHAP Explainable AI Engine

Computes local SHAP values using `shap.TreeExplainer` on the actual trained
XGBoost and Random Forest estimators, aggregates one-hot categorical SHAP
contributions back to original human-readable input factors (using SHAP's
exact additivity property), and produces dynamic natural-language explanations.
"""

from typing import Any
import numpy as np
import pandas as pd
import shap

from ml.preprocessing.pipelines import FEATURE_DISPLAY_NAMES


def _extract_class_shap_vector(shap_vals: Any, class_idx: int, n_features: int) -> np.ndarray:
    """
    Normalize SHAP TreeExplainer outputs across SHAP versions & model types
    to a 1D array of shape (n_features,) for a single sample and target class.
    """
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[class_idx])
        return arr[0].reshape(-1)[:n_features]

    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        # shape: (1, n_features, n_classes)
        return arr[0, :, class_idx].reshape(-1)
    if arr.ndim == 2:
        # shape: (1, n_features) for regressors
        return arr[0, :].reshape(-1)
    return arr.reshape(-1)[:n_features]


def _format_input_value(feature: str, value: Any) -> str:
    """Format raw feature values cleanly for the Explainable AI table."""
    if feature == "is_weekend":
        return "Weekend" if int(value) == 1 else "Weekday"
    if feature == "hour":
        return f"{int(value):02d}:00"
    if feature == "day_of_week":
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        idx = int(value)
        return days[idx] if 0 <= idx < 7 else str(value)
    if feature in ("occupancy", "historical_avg_occupancy"):
        return f"{float(value):.1f}%"
    if feature == "average_speed":
        return f"{float(value):.1f} km/h"
    if feature == "visibility":
        return f"{float(value):.0f} m"
    if feature == "pedestrian_zone":
        return f"{float(value):.2f} index"
    if feature == "historical_incident_rate":
        return f"{float(value):.2f} rate"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _generate_narrative(
    target_label: str,
    predicted_label: str,
    factors: list[dict],
    domain: str = "traffic",
) -> str:
    """
    Construct a natural-language explanation strictly from the actual top
    SHAP positive and negative contributing factors.
    """
    pos = [f for f in factors if f["shap_value"] > 0.001][:3]
    neg = [f for f in factors if f["shap_value"] < -0.001][:2]

    metric_noun = "traffic congestion" if domain == "traffic" else "road safety risk"
    if pos:
        pos_phrases = [f"{f['label'].lower()} ({f['input_value']})" for f in pos]
        if len(pos_phrases) == 1:
            drivers_text = pos_phrases[0]
        elif len(pos_phrases) == 2:
            drivers_text = f"{pos_phrases[0]} and {pos_phrases[1]}"
        else:
            drivers_text = f"{pos_phrases[0]}, {pos_phrases[1]}, and {pos_phrases[2]}"
        sentence = (
            f"The model predicts {predicted_label} {metric_noun} primarily driven by "
            f"{drivers_text}."
        )
    else:
        sentence = (
            f"The model predicts {predicted_label} {metric_noun} with balanced baseline "
            f"inputs showing minimal upward pressure."
        )

    if neg:
        mit_phrases = [f"{f['label'].lower()} ({f['input_value']})" for f in neg]
        mit_text = " and ".join(mit_phrases)
        sentence += f" Mitigating downward influence comes from {mit_text}."

    return sentence


class ShapExplanationEngine:
    """Caches TreeExplainers for loaded joblib model bundles."""

    def __init__(self):
        self._explainers: dict[str, shap.TreeExplainer] = {}

    def _get_explainer(self, key: str, model: Any) -> shap.TreeExplainer:
        if key not in self._explainers:
            self._explainers[key] = shap.TreeExplainer(model)
        return self._explainers[key]

    def explain_prediction(
        self,
        bundle_key: str,
        bundle: dict,
        raw_input: dict,
        target_class_idx: int | None = None,
        predicted_label: str = "",
        domain: str = "traffic",
    ) -> dict:
        """
        Compute real local SHAP values for `raw_input` against `bundle`.
        Falls back transparently to model feature importances only if TreeExplainer fails.
        """
        all_features = bundle["all_features"]
        df_row = pd.DataFrame([{f: raw_input[f] for f in all_features}])
        X_trans = bundle["preprocessor"].transform(df_row)
        group_map = bundle["group_map"]
        n_trans = X_trans.shape[1]

        method = "SHAP TreeExplainer"
        base_value = 0.0

        try:
            explainer = self._get_explainer(bundle_key, bundle["model"])
            shap_vals = explainer.shap_values(X_trans)
            cls_idx = target_class_idx if target_class_idx is not None else 0
            vec = _extract_class_shap_vector(shap_vals, cls_idx, n_trans)

            ev = explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                ev_arr = np.asarray(ev).reshape(-1)
                base_value = float(ev_arr[cls_idx]) if cls_idx < len(ev_arr) else float(ev_arr[0])
            else:
                base_value = float(ev)
        except Exception as exc:
            # Explicit documented fallback using trained model feature_importances_
            method = f"Model Feature Importance Fallback ({type(exc).__name__})"
            importances = getattr(bundle["model"], "feature_importances_", np.ones(n_trans) / n_trans)
            # Signed heuristic direction only as emergency fallback
            vec = np.asarray(importances, dtype=float) * np.sign(X_trans[0] + 1e-9)

        # Aggregate SHAP values across one-hot columns back to original input factors
        grouped_shap: dict[str, float] = {}
        for idx, (_, orig_feat) in enumerate(group_map):
            grouped_shap[orig_feat] = grouped_shap.get(orig_feat, 0.0) + float(vec[idx])

        total_abs = sum(abs(v) for v in grouped_shap.values()) or 1.0
        factors = []
        for feat, val in grouped_shap.items():
            direction = "increases" if val > 0.0005 else ("decreases" if val < -0.0005 else "neutral")
            factors.append(
                {
                    "feature": feat,
                    "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
                    "input_value": _format_input_value(feat, raw_input.get(feat)),
                    "raw_value": raw_input.get(feat),
                    "shap_value": round(val, 4),
                    "relative_influence_pct": round((abs(val) / total_abs) * 100.0, 2),
                    "direction": direction,
                }
            )

        factors.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        narrative = _generate_narrative(
            target_label=bundle_key,
            predicted_label=predicted_label,
            factors=factors,
            domain=domain,
        )

        return {
            "explanation_method": method,
            "is_real_shap": method == "SHAP TreeExplainer",
            "base_value": round(base_value, 4),
            "predicted_label": predicted_label,
            "narrative": narrative,
            "factors": factors,
            "top_positive": [f for f in factors if f["shap_value"] > 0][:4],
            "top_negative": [f for f in factors if f["shap_value"] < 0][:4],
            "global_importance": bundle.get("global_shap", []),
        }
