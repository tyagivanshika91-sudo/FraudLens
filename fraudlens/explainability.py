"""Transaction-level explanations with SHAP and a clearly identified fallback."""

from __future__ import annotations

import pandas as pd

from fraudlens.detection import TrainedDetector
from fraudlens.features import FEATURE_COLUMNS, model_features


def explain_transaction(row: pd.Series, detector: TrainedDetector, top_n: int = 5) -> dict:
    """Return positive/negative feature contributions, preferring SHAP."""
    one = pd.DataFrame([row])
    features = model_features(one)
    try:
        import shap

        explainer = shap.TreeExplainer(detector.model)
        values = explainer.shap_values(features)
        if isinstance(values, list):
            contributions = values[1][0]
        else:
            array = values
            if getattr(array, "ndim", 0) == 3:
                array = array[:, :, 1]
            contributions = array[0]
        base_values = explainer.expected_value
        if hasattr(base_values, "__len__") and not isinstance(base_values, str):
            base_value = float(base_values[1])
        else:
            base_value = float(base_values)
        ranked = sorted(
            zip(FEATURE_COLUMNS, map(float, contributions)),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_n]
        return {
            "method": "SHAP",
            "base_value": base_value,
            "contributions": [{"feature": name, "impact": impact} for name, impact in ranked],
        }
    except (ImportError, AttributeError, IndexError, TypeError, ValueError, RuntimeError) as error:
        importances = detector.model.feature_importances_
        ranked = sorted(
            zip(FEATURE_COLUMNS, map(float, importances)),
            key=lambda item: item[1],
            reverse=True,
        )[:top_n]
        return {
            "method": "Model feature-importance fallback",
            "base_value": None,
            "contributions": [
                {"feature": name, "impact": importance, "observed_value": float(row[name])}
                for name, importance in ranked
            ],
            "note": f"SHAP explanation unavailable ({type(error).__name__}); importances are not local SHAP values.",
        }
