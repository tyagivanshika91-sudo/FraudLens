"""Deterministic, explicitly synthetic transaction data generation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_transactions(
    n: int = 4000,
    seed: int = 42,
    as_of: str | pd.Timestamp = "2026-12-04",
) -> pd.DataFrame:
    """Generate plausible synthetic transactions and a synthetic training label."""
    if n < 100:
        raise ValueError("n must be at least 100 to support a useful chronological split.")

    rng = np.random.default_rng(seed)
    customer_count = max(120, n // 5)
    merchant_count = max(40, n // 35)
    customer_ids = np.array([f"C{value:05d}" for value in range(customer_count)])
    merchant_ids = np.array([f"M{value:04d}" for value in range(merchant_count)])
    customer_index = rng.integers(0, customer_count, n)
    merchant_index = rng.integers(0, merchant_count, n)

    end = pd.Timestamp(as_of, tz="UTC").floor("D") if pd.Timestamp(as_of).tzinfo is None else pd.Timestamp(as_of).tz_convert("UTC").floor("D")
    timestamps = end - pd.to_timedelta(rng.integers(0, 90 * 24 * 60, n), unit="m")
    hour = pd.DatetimeIndex(timestamps).hour.to_numpy(copy=True)
    amount = np.round(rng.lognormal(mean=3.45, sigma=1.05, size=n), 2)
    customer_mean = rng.lognormal(mean=3.3, sigma=0.55, size=customer_count)
    avg_amount = np.maximum(5, customer_mean[customer_index] * rng.lognormal(0, 0.18, n))
    amount_ratio = amount / avg_amount
    distance = np.round(rng.gamma(shape=1.6, scale=65, size=n), 1)
    new_device = rng.binomial(1, 0.075, n)
    failed_attempts = rng.poisson(0.16, n)
    txns_last_24h = rng.poisson(2.2, n)
    txns_last_24h += rng.binomial(1, 0.045, n) * rng.integers(4, 12, n)
    customer_age_days = rng.integers(2, 3650, n)
    merchant_category = rng.choice(
        ["grocery", "electronics", "travel", "digital_goods", "fuel", "fashion", "dining"],
        n,
        p=[0.2, 0.14, 0.1, 0.12, 0.12, 0.15, 0.17],
    )
    channel = rng.choice(["card_present", "ecommerce", "mobile"], n, p=[0.36, 0.43, 0.21])
    country = rng.choice(["US", "GB", "CA", "DE", "FR", "SG"], n, p=[0.55, 0.12, 0.1, 0.08, 0.08, 0.07])
    # Most devices belong to one customer. A small, reproducible cohort uses
    # explicitly shared devices so network candidates are meaningful rather
    # than an artefact of assigning every transaction a random device.
    device_ids = np.array([f"D{value:05d}" for value in customer_index], dtype=object)
    secondary_device_mask = rng.random(n) < 0.08
    device_ids[secondary_device_mask] = np.array(
        [f"D{customer_count + value:05d}" for value in customer_index[secondary_device_mask]],
        dtype=object,
    )
    shared_device_transaction_count = max(15, n // 200)
    shared_device_pool_size = max(5, n // 1000)
    shared_indices = rng.choice(n, size=min(shared_device_transaction_count, n), replace=False)
    shared_device_choices = rng.integers(0, shared_device_pool_size, len(shared_indices))
    device_ids[shared_indices] = np.array(
        [f"D{2 * customer_count + value:05d}" for value in shared_device_choices],
        dtype=object,
    )

    # Demo cohorts combine observable signals; they are synthetic scenarios, not real cases.
    scenario_count = max(2, int(round(n * 0.015)))
    scenario_indices = rng.choice(n, size=scenario_count, replace=False)
    takeover_count = (scenario_count + 1) // 2
    takeover_indices = scenario_indices[:takeover_count]
    retry_indices = scenario_indices[takeover_count:]
    synthetic_scenario = np.full(n, "Routine synthetic activity", dtype=object)
    timestamps = list(timestamps)

    amount_ratio[takeover_indices] = rng.uniform(5, 12, len(takeover_indices))
    amount[takeover_indices] = np.round(
        np.maximum(600, avg_amount[takeover_indices] * amount_ratio[takeover_indices]), 2
    )
    amount_ratio[takeover_indices] = amount[takeover_indices] / avg_amount[takeover_indices]
    distance[takeover_indices] = np.round(rng.uniform(600, 1800, len(takeover_indices)), 1)
    new_device[takeover_indices] = 1
    failed_attempts[takeover_indices] = rng.integers(2, 5, len(takeover_indices))
    txns_last_24h[takeover_indices] = rng.integers(7, 13, len(takeover_indices))
    customer_age_days[takeover_indices] = rng.integers(2, 46, len(takeover_indices))
    hour[takeover_indices] = rng.integers(0, 5, len(takeover_indices))
    for index in takeover_indices:
        timestamps[index] = timestamps[index].normalize() + pd.Timedelta(
            hours=int(hour[index]), minutes=int(rng.integers(0, 60))
        )
    channel[takeover_indices] = "ecommerce"
    merchant_category[takeover_indices] = "digital_goods"
    synthetic_scenario[takeover_indices] = "New-device account takeover pattern"

    amount_ratio[retry_indices] = rng.uniform(4.5, 9, len(retry_indices))
    amount[retry_indices] = np.round(
        np.maximum(500, avg_amount[retry_indices] * amount_ratio[retry_indices]), 2
    )
    amount_ratio[retry_indices] = amount[retry_indices] / avg_amount[retry_indices]
    distance[retry_indices] = np.round(rng.uniform(500, 1000, len(retry_indices)), 1)
    new_device[retry_indices] = 1
    failed_attempts[retry_indices] = rng.integers(2, 5, len(retry_indices))
    txns_last_24h[retry_indices] = rng.integers(7, 13, len(retry_indices))
    customer_age_days[retry_indices] = rng.integers(2, 121, len(retry_indices))
    hour[retry_indices] = rng.integers(0, 5, len(retry_indices))
    for index in retry_indices:
        timestamps[index] = timestamps[index].normalize() + pd.Timedelta(
            hours=int(hour[index]), minutes=int(rng.integers(0, 60))
        )
    channel[retry_indices] = "ecommerce"
    merchant_category[retry_indices] = "electronics"
    synthetic_scenario[retry_indices] = "Rapid-retry high-value purchase pattern"

    # Labels arise probabilistically from synthetic signals, not scenario names or model-only fields.
    log_odds = (
        -5.15
        + 0.62 * np.clip(np.log1p(amount_ratio), 0, 4)
        + 0.095 * np.clip(distance / 100, 0, 8)
        + 0.78 * new_device
        + 0.34 * np.clip(failed_attempts, 0, 4)
        + 0.11 * np.clip(txns_last_24h, 0, 12)
        + 0.55 * np.isin(hour, [0, 1, 2, 3, 4]).astype(float)
        + 0.52 * (merchant_category == "digital_goods").astype(float)
    )
    fraud_probability = 1 / (1 + np.exp(-log_odds))
    synthetic_label = rng.binomial(1, fraud_probability)
    if synthetic_label.sum() < max(4, n // 500):
        highest_risk = np.argsort(fraud_probability)[-max(4, n // 500):]
        synthetic_label[highest_risk] = 1
    chronological_order = np.argsort(pd.DatetimeIndex(timestamps).asi8)
    train_end = int(n * 0.6)
    validation_end = int(n * 0.8)
    chronological_partitions = (
        chronological_order[:train_end],
        chronological_order[train_end:validation_end],
        chronological_order[validation_end:],
    )
    for partition in chronological_partitions:
        if not synthetic_label[partition].any():
            synthetic_label[partition[np.argmax(fraud_probability[partition])]] = 1
        if synthetic_label[partition].all():
            synthetic_label[partition[np.argmin(fraud_probability[partition])]] = 0

    frame = pd.DataFrame(
        {
            "transaction_id": [f"TX{value:08d}" for value in range(n)],
            "timestamp": timestamps,
            "customer_id": customer_ids[customer_index],
            "merchant_id": merchant_ids[merchant_index],
            "device_id": device_ids,
            "amount": amount,
            "currency": "USD",
            "channel": channel,
            "country": country,
            "merchant_category": merchant_category,
            "hour": hour,
            "amount_ratio": np.round(amount_ratio, 3),
            "distance_from_home_km": distance,
            "new_device": new_device,
            "failed_attempts_24h": failed_attempts,
            "txns_last_24h": txns_last_24h,
            "customer_age_days": customer_age_days,
            "synthetic_label": synthetic_label.astype(int),
            "synthetic_scenario": synthetic_scenario,
        }
    )
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
