"""Behavioural fraud screening and leakage-resistant chronological evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraudlens.features import model_features


LOW_MAX = 34.9
REVIEW_MAX = 69.9
DEFAULT_RANDOM_STATE = 42
DEFAULT_MODEL_PARAMS = {
    "n_estimators": 120,
    "min_samples_leaf": 3,
    "class_weight": "balanced_subsample",
    "random_state": DEFAULT_RANDOM_STATE,
    "n_jobs": -1,
}


def calculate_risk_band(risk_score):
    """Map a 0-100 risk score to Low, Review, or High."""
    if isinstance(risk_score, pd.Series):
        values = pd.to_numeric(risk_score, errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 100)).any():
            raise ValueError("Risk scores must be finite values from 0 to 100.")
        bands = np.select(
            [values <= LOW_MAX, values <= REVIEW_MAX],
            ["Low", "Review"],
            default="High",
        )
        return pd.Series(bands, index=risk_score.index, name="risk_band")

    value = float(risk_score)
    if not np.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Risk score must be a finite value from 0 to 100.")
    if value <= LOW_MAX:
        return "Low"
    if value <= REVIEW_MAX:
        return "Review"
    return "High"


@dataclass
class TrainedDetector:
    """Trained classifier plus validation-selected threshold and held-out results."""

    model: RandomForestClassifier
    metrics: dict[str, float]
    train_rows: int
    test_rows: int
    y_test: np.ndarray
    probabilities: np.ndarray
    validation_rows: int = 0
    y_validation: np.ndarray | None = None
    validation_probabilities: np.ndarray | None = None
    selected_threshold: float = 0.5
    threshold_selection_metric: str = "validation_f1"
    feature_names: tuple[str, ...] = ()
    random_state: int = DEFAULT_RANDOM_STATE

    @property
    def test_probabilities(self) -> np.ndarray:
        """Explicit alias for clarity in reporting code."""
        return self.probabilities


def behavioural_signals(transactions: pd.DataFrame) -> pd.DataFrame:
    """Identify observable suspicious behavioural patterns."""
    required = [
        "amount", "amount_ratio", "distance_from_home_km", "new_device",
        "failed_attempts_24h", "txns_last_24h", "hour",
    ]
    missing = [column for column in required if column not in transactions]
    if missing:
        raise ValueError(f"Missing behavioural fields: {missing}")

    result = pd.DataFrame(index=transactions.index)
    result["velocity_anomaly"] = pd.to_numeric(
        transactions["txns_last_24h"], errors="raise"
    ) >= 7
    result["repeated_failures"] = pd.to_numeric(
        transactions["failed_attempts_24h"], errors="raise"
    ) >= 2
    result["new_device_activity"] = pd.to_numeric(
        transactions["new_device"], errors="raise"
    ) == 1
    result["unusual_amount"] = pd.to_numeric(
        transactions["amount_ratio"], errors="raise"
    ) >= 4
    result["geographic_anomaly"] = pd.to_numeric(
        transactions["distance_from_home_km"], errors="raise"
    ) >= 500
    result["late_night_activity"] = pd.to_numeric(
        transactions["hour"], errors="raise"
    ).isin([0, 1, 2, 3, 4])
    result["high_value_transaction"] = pd.to_numeric(
        transactions["amount"], errors="raise"
    ) >= 500
    return result


def behavioural_profiles(transactions: pd.DataFrame) -> pd.DataFrame:
    """Summarise behavioural signals into explainable investigation indicators."""
    signals = behavioural_signals(transactions)
    result = pd.DataFrame(index=transactions.index)
    result["behavioural_signal_count"] = signals.sum(axis=1).astype(int)
    result["behavioural_risk"] = (
        result["behavioural_signal_count"] / len(signals.columns) * 100
    ).round(1)
    result["behavioural_profile"] = np.select(
        [
            result["behavioural_signal_count"] >= 5,
            result["behavioural_signal_count"] >= 3,
            result["behavioural_signal_count"] >= 1,
        ],
        ["Multiple anomalies", "Elevated activity", "Isolated anomaly"],
        default="No flagged pattern",
    )
    result["behavioural_reasons"] = signals.apply(
        lambda row: ", ".join(
            column.replace("_", " ").title()
            for column, active in row.items() if active
        ) or "No flagged behavioural signals",
        axis=1,
    )
    return result


def rule_scores(transactions: pd.DataFrame) -> pd.Series:
    """Score observable transaction signals from 0 to 100."""
    signals = behavioural_signals(transactions)
    weights = {
        "unusual_amount": 18,
        "geographic_anomaly": 14,
        "new_device_activity": 14,
        "repeated_failures": 12,
        "velocity_anomaly": 12,
        "late_night_activity": 10,
        "high_value_transaction": 10,
    }
    score = sum(signals[column].astype(int) * weight for column, weight in weights.items())
    return pd.Series(
        np.clip(score, 0, 100), index=transactions.index, name="rule_score"
    )


def _validate_binary_partition(labels: pd.Series, partition_name: str) -> None:
    if labels.nunique() != 2:
        raise ValueError(
            f"The chronological {partition_name} partition must contain "
            "both positive and negative labels."
        )


def evaluate_threshold(y_true, probabilities, threshold=0.5) -> dict[str, float]:
    """Evaluate binary fraud predictions at a probability threshold."""
    if not 0 < float(threshold) < 1:
        raise ValueError("Threshold must be between 0 and 1.")
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y_true) != len(probabilities) or len(y_true) == 0:
        raise ValueError("Labels and probabilities must have equal non-zero length.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def select_threshold(
    y_validation,
    probabilities,
    *,
    metric: str = "f1",
    default_threshold: float = 0.5,
) -> float:
    """Choose a decision threshold on validation data only.

    Candidate thresholds are drawn from validation probabilities. Ties are
    resolved by choosing the threshold closest to the documented 0.5 baseline.
    The final test partition must not be used for threshold selection.
    """
    if metric != "f1":
        raise ValueError("Currently supported threshold-selection metric: 'f1'.")
    if not 0 < default_threshold < 1:
        raise ValueError("default_threshold must be between 0 and 1.")

    y = np.asarray(y_validation, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Validation labels and probabilities must have equal non-zero length.")
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Validation labels must contain both binary classes.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Validation probabilities must be finite values from 0 to 1.")

    candidates = np.unique(np.r_[p, default_threshold])
    candidates = candidates[(candidates > 0) & (candidates < 1)]
    scores = np.array([
        f1_score(y, p >= candidate, zero_division=0)
        for candidate in candidates
    ])
    best_score = scores.max()
    best_candidates = candidates[np.isclose(scores, best_score)]
    return float(min(best_candidates, key=lambda value: abs(value - default_threshold)))


def train_detector(
    transactions: pd.DataFrame,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.2,
) -> TrainedDetector:
    """Fit on earliest data, select threshold on validation, report on latest test.

    The fractions are chronological shares of the full dataset. Defaults create
    60% train, 20% validation and 20% final test partitions.
    """
    if "synthetic_label" not in transactions:
        raise ValueError("A training label named synthetic_label is required.")
    if not 0.1 <= test_fraction <= 0.4:
        raise ValueError("test_fraction must be between 0.1 and 0.4.")
    if not 0.1 <= validation_fraction <= 0.3:
        raise ValueError("validation_fraction must be between 0.1 and 0.3.")
    if test_fraction + validation_fraction >= 0.6:
        raise ValueError("Combined validation and test fractions must be below 0.6.")
    if "timestamp" not in transactions:
        raise ValueError("A timestamp column is required for chronological splitting.")

    ordered = transactions.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n_rows = len(ordered)
    test_start = int(n_rows * (1 - test_fraction))
    validation_start = int(n_rows * (1 - test_fraction - validation_fraction))
    if validation_start < 50 or test_start - validation_start < 20 or n_rows - test_start < 20:
        raise ValueError("Not enough rows for chronological train/validation/test evaluation.")

    X = model_features(ordered)
    y = pd.to_numeric(ordered["synthetic_label"], errors="raise").astype(int)
    if not y.isin([0, 1]).all():
        raise ValueError("synthetic_label must contain only 0 and 1.")

    X_train, X_validation, X_test = (
        X.iloc[:validation_start],
        X.iloc[validation_start:test_start],
        X.iloc[test_start:],
    )
    y_train, y_validation, y_test = (
        y.iloc[:validation_start],
        y.iloc[validation_start:test_start],
        y.iloc[test_start:],
    )
    for name, labels in (
        ("training", y_train),
        ("validation", y_validation),
        ("test", y_test),
    ):
        _validate_binary_partition(labels, name)

    model = RandomForestClassifier(**DEFAULT_MODEL_PARAMS)
    model.fit(X_train, y_train)

    validation_probabilities = model.predict_proba(X_validation)[:, 1]
    selected_threshold = select_threshold(y_validation, validation_probabilities)

    test_probabilities = model.predict_proba(X_test)[:, 1]
    selected_metrics = evaluate_threshold(y_test, test_probabilities, selected_threshold)
    baseline_metrics = evaluate_threshold(y_test, test_probabilities, 0.5)

    metrics: dict[str, float] = {
        "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "average_precision": float(average_precision_score(y_test, test_probabilities)),
        "selected_threshold": selected_threshold,
        "precision": selected_metrics["precision"],
        "recall": selected_metrics["recall"],
        "f1_score": selected_metrics["f1_score"],
        "specificity": selected_metrics["specificity"],
        "precision_at_0_5": baseline_metrics["precision"],
        "recall_at_0_5": baseline_metrics["recall"],
        "f1_at_0_5": baseline_metrics["f1_score"],
        "specificity_at_0_5": baseline_metrics["specificity"],
        "true_negatives": selected_metrics["true_negatives"],
        "false_positives": selected_metrics["false_positives"],
        "false_negatives": selected_metrics["false_negatives"],
        "true_positives": selected_metrics["true_positives"],
    }

    return TrainedDetector(
        model=model,
        metrics=metrics,
        train_rows=len(X_train),
        test_rows=len(X_test),
        y_test=y_test.to_numpy(),
        probabilities=test_probabilities,
        validation_rows=len(X_validation),
        y_validation=y_validation.to_numpy(),
        validation_probabilities=validation_probabilities,
        selected_threshold=selected_threshold,
        threshold_selection_metric="validation_f1",
        feature_names=tuple(X.columns),
    )


def score_transactions(
    transactions: pd.DataFrame,
    detector: TrainedDetector,
) -> pd.DataFrame:
    """Add behavioural, model and combined investigation-priority signals."""
    result = transactions.copy()
    profiles = behavioural_profiles(result)
    result = pd.concat([result, profiles], axis=1)
    result["rule_score"] = rule_scores(result)
    result["model_score"] = (
        detector.model.predict_proba(model_features(result))[:, 1] * 100
    )
    result["risk_score"] = (
        0.65 * result["model_score"] + 0.35 * result["rule_score"]
    ).round(1)
    result["risk_band"] = calculate_risk_band(result["risk_score"])
    return result
