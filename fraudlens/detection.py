
"""Behavioural fraud screening and chronological model evaluation."""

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
    model: RandomForestClassifier
    metrics: dict[str, float]
    train_rows: int
    test_rows: int
    y_test: np.ndarray
    probabilities: np.ndarray


def behavioural_signals(transactions: pd.DataFrame) -> pd.DataFrame:
    """Identify observable suspicious behavioural patterns."""
    required = [
        "amount",
        "amount_ratio",
        "distance_from_home_km",
        "new_device",
        "failed_attempts_24h",
        "txns_last_24h",
        "hour",
    ]

    missing = [column for column in required if column not in transactions]
    if missing:
        raise ValueError(f"Missing behavioural fields: {missing}")

    result = pd.DataFrame(index=transactions.index)

    result["velocity_anomaly"] = (
        pd.to_numeric(transactions["txns_last_24h"], errors="raise") >= 7
    )

    result["repeated_failures"] = (
        pd.to_numeric(transactions["failed_attempts_24h"], errors="raise") >= 2
    )

    result["new_device_activity"] = (
        transactions["new_device"].astype(bool)
    )

    result["unusual_amount"] = (
        pd.to_numeric(transactions["amount_ratio"], errors="raise") >= 4
    )

    result["geographic_anomaly"] = (
        pd.to_numeric(
            transactions["distance_from_home_km"], errors="raise"
        ) >= 500
    )

    result["late_night_activity"] = (
        pd.to_numeric(transactions["hour"], errors="raise").isin([0, 1, 2, 3, 4])
    )

    result["high_value_transaction"] = (
        pd.to_numeric(transactions["amount"], errors="raise") >= 500
    )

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
        [
            "Multiple anomalies",
            "Elevated activity",
            "Isolated anomaly",
        ],
        default="No flagged pattern",
    )

    result["behavioural_reasons"] = signals.apply(
        lambda row: ", ".join(
            column.replace("_", " ").title()
            for column, active in row.items()
            if active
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

    score = sum(
        signals[column].astype(int) * weight
        for column, weight in weights.items()
    )

    return pd.Series(
        np.clip(score, 0, 100),
        index=transactions.index,
        name="rule_score",
    )


def train_detector(
    transactions: pd.DataFrame,
    test_fraction: float = 0.2,
) -> TrainedDetector:
    """Fit on earlier rows and evaluate on the later time window."""
    if "synthetic_label" not in transactions:
        raise ValueError("A training label named synthetic_label is required.")

    if not 0.1 <= test_fraction <= 0.4:
        raise ValueError("test_fraction must be between 0.1 and 0.4.")

    ordered = transactions.sort_values(
        "timestamp", kind="stable"
    ).reset_index(drop=True)

    split_at = int(len(ordered) * (1 - test_fraction))

    if split_at < 50 or len(ordered) - split_at < 20:
        raise ValueError("Not enough rows for chronological train/test evaluation.")

    X = model_features(ordered)
    y = ordered["synthetic_label"].astype(int)

    X_train, X_test = X.iloc[:split_at], X.iloc[split_at:]
    y_train, y_test = y.iloc[:split_at], y.iloc[split_at:]

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(
            "Both time-based partitions must contain positive and negative labels."
        )

    model = RandomForestClassifier(
        n_estimators=120,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "precision_at_0_5": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall_at_0_5": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_at_0_5": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "specificity_at_0_5": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

    return TrainedDetector(
        model,
        metrics,
        len(X_train),
        len(X_test),
        y_test.to_numpy(),
        probabilities,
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


def evaluate_threshold(y_true, probabilities, threshold=0.5):
    """Evaluate fraud predictions at a selected probability threshold."""
    if not 0 < threshold < 1:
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

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }
