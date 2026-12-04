"""Model feature definitions and leakage-resistant feature selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "amount",
    "hour",
    "amount_ratio",
    "distance_from_home_km",
    "new_device",
    "failed_attempts_24h",
    "txns_last_24h",
    "customer_age_days",
]

NON_FEATURE_COLUMNS = {
    "synthetic_label",
    "synthetic_scenario",
    "transaction_id",
    "customer_id",
    "merchant_id",
    "device_id",
    "timestamp",
    "currency",
    "channel",
    "country",
    "merchant_category",
    "fraud_scenario",
    "risk_score",
    "model_score",
    "rule_score",
    "risk_band",
}


def model_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Return only approved numeric features, rejecting missing or non-finite values."""
    missing = [column for column in FEATURE_COLUMNS if column not in transactions]
    if missing:
        raise ValueError(f"Missing required model feature columns: {', '.join(missing)}")
    features = transactions.loc[:, FEATURE_COLUMNS].astype(float)
    if not features.notna().all().all():
        raise ValueError("Model features contain missing values.")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Model features contain non-finite values.")
    return features
