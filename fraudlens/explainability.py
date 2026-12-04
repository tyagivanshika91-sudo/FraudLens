"""Local and global model explanations with explicit SHAP/fallback labelling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudlens.detection import TrainedDetector
from fraudlens.features import FEATURE_COLUMNS, model_features


def _positive_class_shap_values(values, n_samples: int, n_features: int, n_classes: int) -> np.ndarray:
    """Normalize common SHAP return layouts to (samples, features)."""
    if isinstance(values, list):
        if len(values) > 1:
            selected = np.asarray(values[1])
        else:
            selected = np.asarray(values[0])
    else:
        selected = np.asarray(values)

    if selected.ndim == 1:
        if n_samples != 1 or selected.shape[0] != n_features:
            raise ValueError("Unexpected one-dimensional SHAP output shape.")
        return selected.reshape(1, n_features)

    if selected.ndim == 2:
        if selected.shape == (n_samples, n_features):
            return selected
        if selected.shape == (n_features, n_samples) and n_samples == 1:
            return selected.T
        raise ValueError(f"Unsupported SHAP matrix shape: {selected.shape}")

    if selected.ndim == 3:
        # Recent SHAP: samples x features x classes.
        if selected.shape[0] == n_samples and selected.shape[1] == n_features:
            class_index = 1 if selected.shape[2] > 1 else 0
            return selected[:, :, class_index]
        # Some versions: classes x samples x features.
        if selected.shape[1] == n_samples and selected.shape[2] == n_features:
            class_index = 1 if selected.shape[0] > 1 else 0
            return selected[class_index, :, :]
        raise ValueError(f"Unsupported three-dimensional SHAP shape: {selected.shape}")

    raise ValueError(f"Unsupported SHAP output dimensions: {selected.ndim}")


def _positive_class_base_value(base_values, n_samples: int, n_classes: int) -> float:
    """Extract the positive-class base value from SHAP's version-dependent shapes."""
    base = np.asarray(base_values)
    if base.ndim == 0:
        return float(base)
    if base.ndim == 1:
        if base.size == n_classes and n_classes > 1:
            return float(base[1])
        if base.size == n_samples:
            return float(base[0])
        if base.size == 1:
            return float(base[0])
    if base.ndim >= 2:
        flattened = base.reshape(n_samples, -1)
        if flattened.shape[1] > 1:
            return float(flattened[0, 1])
        return float(flattened[0, 0])
    raise ValueError("Unable to interpret SHAP base value.")


def _shap_explanation(detector: TrainedDetector, features: pd.DataFrame):
    import shap

    explainer = shap.TreeExplainer(detector.model)
    try:
        explanation = explainer(features)
        raw_values = explanation.values
        base_values = explanation.base_values
    except (TypeError, AttributeError):
        raw_values = explainer.shap_values(features)
        base_values = explainer.expected_value

    contributions = _positive_class_shap_values(
        raw_values,
        n_samples=len(features),
        n_features=features.shape[1],
        n_classes=len(detector.model.classes_),
    )
    base = _positive_class_base_value(
        base_values,
        n_samples=len(features),
        n_classes=len(detector.model.classes_),
    )
    return contributions, base


def explain_transaction(
    row: pd.Series,
    detector: TrainedDetector,
    top_n: int = 8,
) -> dict:
    """Return positive/negative local contributions for the fraud class."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    features = model_features(pd.DataFrame([row]))
    predicted_probability = float(detector.model.predict_proba(features)[0, 1])

    try:
        contributions, base_value = _shap_explanation(detector, features)
        ranked_indices = np.argsort(np.abs(contributions[0]))[::-1][:top_n]
        ranked = [
            {
                "feature": FEATURE_COLUMNS[index],
                "impact": float(contributions[0, index]),
                "observed_value": float(features.iloc[0, index]),
            }
            for index in ranked_indices
        ]
        return {
            "method": "SHAP",
            "base_value": base_value,
            "prediction_value": predicted_probability,
            "contributions": ranked,
            "note": (
                "Positive SHAP contributions increase the model output for the "
                "fraud class; negative contributions decrease it."
            ),
        }
    except Exception as error:
        importances = np.asarray(detector.model.feature_importances_, dtype=float)
        ranked_indices = np.argsort(importances)[::-1][:top_n]
        ranked = [
            {
                "feature": FEATURE_COLUMNS[index],
                "impact": float(importances[index]),
                "observed_value": float(features.iloc[0, index]),
            }
            for index in ranked_indices
        ]
        return {
            "method": "Model feature-importance fallback",
            "base_value": None,
            "prediction_value": predicted_probability,
            "contributions": ranked,
            "note": (
                f"SHAP explanation unavailable ({type(error).__name__}: {error}). "
                "The displayed values are global model feature importances, "
                "not local SHAP contributions."
            ),
        }


def explain_global(
    detector: TrainedDetector,
    transactions: pd.DataFrame,
    *,
    max_samples: int = 500,
    top_n: int | None = None,
    random_state: int = 42,
) -> dict:
    """Calculate global mean-absolute-SHAP importance on a reproducible sample."""
    if max_samples < 1:
        raise ValueError("max_samples must be at least 1.")
    if transactions.empty:
        return {"method": "Unavailable", "importance": pd.DataFrame(), "sample_rows": 0}

    sample = transactions.sample(
        n=min(len(transactions), max_samples),
        random_state=random_state,
    )
    features = model_features(sample)
    try:
        values, _ = _shap_explanation(detector, features)
        importance = np.mean(np.abs(values), axis=0)
        method = "Global SHAP (mean absolute contribution)"
        value_label = "Mean absolute SHAP contribution"
    except Exception as error:
        importance = np.asarray(detector.model.feature_importances_, dtype=float)
        method = f"Model feature-importance fallback ({type(error).__name__})"
        value_label = "Random Forest feature importance"

    result = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": importance,
    }).sort_values("importance", ascending=False, ignore_index=True)
    if top_n is not None:
        result = result.head(top_n)
    return {
        "method": method,
        "importance": result,
        "value_label": value_label,
        "sample_rows": len(sample),
        "note": (
            "Global importance shows magnitude, not direction. "
            "Only the SHAP method represents mean absolute SHAP contributions; "
            "the fallback is model-level feature importance."
        ),
    }
