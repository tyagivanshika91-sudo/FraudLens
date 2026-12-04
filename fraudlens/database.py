"""SQLite persistence for transaction snapshots and analyst investigations."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

DEFAULT_DB_PATH = Path("data") / "fraudlens.db"


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            merchant_id TEXT NOT NULL,
            amount REAL NOT NULL,
            currency TEXT NOT NULL,
            risk_score REAL NOT NULL,
            model_score REAL NOT NULL,
            rule_score REAL NOT NULL,
            risk_band TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS investigations (
            transaction_id TEXT PRIMARY KEY REFERENCES transactions(transaction_id) ON DELETE CASCADE,
            status TEXT NOT NULL DEFAULT 'Unreviewed',
            analyst_notes TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    # Additive migration: preserve existing case records while introducing
    # a separate analyst conclusion field for report sign-off.
    investigation_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(investigations)").fetchall()
    }
    if "analyst_conclusion" not in investigation_columns:
        connection.execute(
            "ALTER TABLE investigations ADD COLUMN analyst_conclusion TEXT NOT NULL DEFAULT ''"
        )
        connection.commit()
    return connection


def persist_transactions(transactions: pd.DataFrame, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    connection = connect(db_path)
    try:
        for record in transactions.to_dict(orient="records"):
            safe_record = {
                key: (value.isoformat() if isinstance(value, pd.Timestamp) else value)
                for key, value in record.items()
            }
            transaction_id = str(safe_record["transaction_id"])
            connection.execute(
                """
                INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(transaction_id) DO UPDATE SET
                    timestamp=excluded.timestamp, customer_id=excluded.customer_id,
                    merchant_id=excluded.merchant_id, amount=excluded.amount,
                    currency=excluded.currency, risk_score=excluded.risk_score,
                    model_score=excluded.model_score, rule_score=excluded.rule_score,
                    risk_band=excluded.risk_band, payload_json=excluded.payload_json
                """,
                (
                    transaction_id,
                    str(safe_record["timestamp"]),
                    str(safe_record["customer_id"]),
                    str(safe_record["merchant_id"]),
                    float(safe_record["amount"]),
                    str(safe_record["currency"]),
                    float(safe_record["risk_score"]),
                    float(safe_record["model_score"]),
                    float(safe_record["rule_score"]),
                    str(safe_record["risk_band"]),
                    json.dumps(safe_record, default=str),
                ),
            )
            connection.execute(
                "INSERT OR IGNORE INTO investigations(transaction_id) VALUES (?)",
                (transaction_id,),
            )
        connection.commit()
    finally:
        connection.close()


def update_investigation(
    transaction_id: str,
    status: str,
    analyst_notes: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    analyst_conclusion: str = "",
) -> None:
    allowed = {"Unreviewed", "Under review", "Escalated", "Closed - no action"}
    if status not in allowed:
        raise ValueError(f"status must be one of: {', '.join(sorted(allowed))}")
    connection = connect(db_path)
    try:
        cursor = connection.execute(
            """
            UPDATE investigations
            SET status=?, analyst_notes=?, analyst_conclusion=?, updated_at=CURRENT_TIMESTAMP
            WHERE transaction_id=?
            """,
            (status, analyst_notes.strip(), analyst_conclusion.strip(), transaction_id),
        )
        if cursor.rowcount == 0:
            raise KeyError(f"No investigation exists for transaction {transaction_id}.")
        connection.commit()
    finally:
        connection.close()


def load_investigations(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    connection = connect(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT t.transaction_id, t.timestamp, t.customer_id, t.merchant_id,
                   t.amount, t.currency, t.risk_score, t.model_score, t.rule_score,
                   t.risk_band, i.status, i.analyst_notes, i.analyst_conclusion,
                   i.updated_at, t.payload_json
            FROM transactions t JOIN investigations i USING(transaction_id)
            ORDER BY t.risk_score DESC
            """,
            connection,
        )
    finally:
        connection.close()
