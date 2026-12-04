"""Optional Gemini and Google Cloud integrations; local mode needs no credentials."""

from __future__ import annotations

import os

import pandas as pd


def investigation_summary(transaction: pd.Series, explanation: dict) -> tuple[str, str]:
    """Generate a detailed, evidence-based investigation summary."""

    def number(field, default=0.0):
        try:
            value = float(transaction.get(field, default))
            return value if pd.notna(value) else default
        except (TypeError, ValueError):
            return default

    risk = number("risk_score")
    band = str(transaction.get("risk_band", "Unknown"))

    amount = number("amount")
    amount_ratio = number("amount_ratio")
    distance = number("distance_from_home_km")
    new_device = number("new_device")
    failed_attempts = number("failed_attempts_24h")
    velocity = number("txns_last_24h")
    account_age = number("customer_age_days")
    hour = number("hour")

    evidence = []

    if amount_ratio >= 3:
        evidence.append(
            f"Transaction amount is {amount_ratio:.1f} times the customer's reference amount."
        )

    if distance >= 500:
        evidence.append(
            f"Recorded transaction distance is {distance:.1f} km from home."
        )

    if new_device == 1:
        evidence.append("Transaction uses a device marked as new.")

    if failed_attempts >= 2:
        evidence.append(
            f"{int(failed_attempts)} failed attempts recorded in the previous 24 hours."
        )

    if velocity >= 7:
        evidence.append(
            f"{int(velocity)} transactions recorded in the previous 24 hours."
        )

    if 0 <= hour <= 4:
        evidence.append("Recorded transaction hour falls between 00:00 and 04:00.")

    if 0 < account_age <= 30:
        evidence.append(f"Customer account age is {int(account_age)} days.")

    if not evidence:
        evidence.append("No additional threshold-based behavioural signals identified.")

    contributions = explanation.get("contributions", [])
    drivers = [
        str(item.get("feature", "Unknown"))
        for item in contributions[:5]
    ]

    recommendations = []

    if new_device == 1:
        recommendations.append("Verify whether the customer recognizes the new device.")

    if failed_attempts >= 2:
        recommendations.append("Review failed authentication or payment attempts.")

    if velocity >= 7:
        recommendations.append("Review transaction sequence and velocity.")

    if distance >= 500:
        recommendations.append("Verify geographic activity using available records.")

    if amount_ratio >= 3:
        recommendations.append("Compare the amount with historical customer activity.")

    if band == "High":
        recommendations.append("Prioritize analyst review before further action.")
    elif band == "Review":
        recommendations.append("Check supporting evidence and monitor related activity.")
    else:
        recommendations.append("Continue routine monitoring.")

    evidence_text = "\n".join(f"- {item}" for item in evidence)
    recommendation_text = "\n".join(f"- {item}" for item in recommendations)
    driver_text = ", ".join(drivers) if drivers else "Not available"

    currency = str(transaction.get("currency", ""))
    transaction_id = str(transaction.get("transaction_id", "Unknown"))
    customer_id = str(transaction.get("customer_id", "Unknown"))
    merchant_id = str(transaction.get("merchant_id", "Unknown"))

    model_score = number("model_score")
    rule_score = number("rule_score")

    fallback = (
        "INVESTIGATION EVIDENCE SUMMARY\n\n"
        f"Transaction: {transaction_id}\n"
        f"Customer: {customer_id}\n"
        f"Merchant: {merchant_id}\n"
        f"Amount: {currency} {amount:,.2f}\n\n"
        "RISK ASSESSMENT\n"
        f"Risk band: {band}\n"
        f"Combined risk score: {risk:.1f}/100\n"
        f"Model score: {model_score:.1f}/100\n"
        f"Rule score: {rule_score:.1f}/100\n\n"
        f"OBSERVED EVIDENCE\n{evidence_text}\n\n"
        f"TOP MODEL EXPLANATION FEATURES\n{driver_text}\n\n"
        f"RECOMMENDED ANALYST ACTIONS\n{recommendation_text}\n\n"
        "IMPORTANT: These are synthetic transaction records and automated "
        "risk indicators. They do not establish confirmed fraud."
    )

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return fallback, "Local evidence summary"

    try:
        from google import genai

        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            contents=(
                "Prepare a professional financial investigation report "
                "using only the supplied evidence. Do not invent facts "
                "or declare confirmed fraud. Preserve all risk scores.\n\n"
                f"{fallback}"
            ),
        )

        generated = getattr(response, "text", None)

        if not generated or not generated.strip():
            raise RuntimeError("Gemini returned an empty summary.")

        return generated.strip(), "Gemini evidence summary"

    except Exception as error:
        return fallback, (
            f"Local evidence summary (Gemini unavailable: {type(error).__name__})"
        )


def upload_csv_to_gcs(local_path: str, bucket_name: str, object_name: str) -> str:
    """Upload a selected CSV using Application Default Credentials."""
    from google.cloud import storage

    client = storage.Client()
    blob = client.bucket(bucket_name).blob(object_name)
    blob.upload_from_filename(local_path, content_type="text/csv")
    return f"gs://{bucket_name}/{object_name}"


def insert_rows_to_bigquery(rows: list[dict], table_id: str) -> None:
    """Insert JSON-compatible rows using the caller's configured ADC project."""
    if not rows:
        raise ValueError("At least one row is required.")
    from google.cloud import bigquery

    client = bigquery.Client()
    errors = client.insert_rows_json(table_id, rows)
    if errors:
        raise RuntimeError(f"BigQuery rejected {len(errors)} row(s): {errors[:3]}")
