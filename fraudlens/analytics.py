
"""Entity-level risk analytics and explainable transaction relationship graphs."""

from __future__ import annotations

import pandas as pd

from fraudlens.detection import calculate_risk_band


def entity_risk(transactions: pd.DataFrame, entity: str) -> pd.DataFrame:
    if entity not in {"customer_id", "merchant_id"}:
        raise ValueError("entity must be customer_id or merchant_id.")

    risk_transactions = transactions.copy()
    risk_transactions["risk_band"] = calculate_risk_band(
        risk_transactions["risk_score"]
    )

    return (
        risk_transactions.groupby(entity, as_index=False)
        .agg(
            transactions=("transaction_id", "count"),
            total_amount=("amount", "sum"),
            average_risk=("risk_score", "mean"),
            high_count=("risk_band", lambda values: (values == "High").sum()),
            review_count=("risk_band", lambda values: (values == "Review").sum()),
        )
        .sort_values(
            ["average_risk", "transactions"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )


def shared_device_patterns(transactions: pd.DataFrame) -> pd.DataFrame:
    """Find devices associated with multiple customers."""
    columns = [
        "device_id",
        "transaction_count",
        "customer_count",
        "merchant_count",
        "average_risk",
        "max_risk",
        "linked_customers",
        "linked_merchants",
        "network_risk",
    ]

    required = {
        "device_id",
        "customer_id",
        "merchant_id",
        "transaction_id",
        "risk_score",
    }
    if not required.issubset(transactions.columns):
        return pd.DataFrame(columns=columns)

    frame = transactions.dropna(
        subset=["device_id", "customer_id", "merchant_id"]
    ).copy()

    frame["device_id"] = frame["device_id"].astype(str)
    frame = frame[frame["device_id"].str.strip() != ""]

    if frame.empty:
        return pd.DataFrame(columns=columns)

    result = (
        frame.groupby("device_id")
        .agg(
            transaction_count=("transaction_id", "count"),
            customer_count=("customer_id", "nunique"),
            merchant_count=("merchant_id", "nunique"),
            average_risk=("risk_score", "mean"),
            max_risk=("risk_score", "max"),
            linked_customers=(
                "customer_id",
                lambda values: ", ".join(
                    sorted(values.astype(str).unique())[:15]
                ),
            ),
            linked_merchants=(
                "merchant_id",
                lambda values: ", ".join(
                    sorted(values.astype(str).unique())[:15]
                ),
            ),
        )
        .reset_index()
    )

    result = result[result["customer_count"] >= 2].copy()

    result["network_risk"] = (
        result["average_risk"]
        + (result["customer_count"] - 1) * 4
        + (result["merchant_count"] - 1) * 2
    ).clip(upper=100).round(2)

    return (
        result[columns]
        .sort_values(
            ["network_risk", "customer_count"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )


def shared_merchant_patterns(
    transactions: pd.DataFrame,
    risk_threshold: float = 70.0,
) -> pd.DataFrame:
    """Find merchants linked to multiple high-risk customers."""
    columns = [
        "merchant_id",
        "transaction_count",
        "customer_count",
        "average_risk",
        "max_risk",
        "linked_customers",
        "network_risk",
    ]

    required = {
        "merchant_id",
        "customer_id",
        "transaction_id",
        "risk_score",
    }
    if not required.issubset(transactions.columns):
        return pd.DataFrame(columns=columns)

    frame = transactions[
        transactions["risk_score"] >= risk_threshold
    ].dropna(subset=["merchant_id", "customer_id"]).copy()

    if frame.empty:
        return pd.DataFrame(columns=columns)

    result = (
        frame.groupby("merchant_id")
        .agg(
            transaction_count=("transaction_id", "count"),
            customer_count=("customer_id", "nunique"),
            average_risk=("risk_score", "mean"),
            max_risk=("risk_score", "max"),
            linked_customers=(
                "customer_id",
                lambda values: ", ".join(
                    sorted(values.astype(str).unique())[:15]
                ),
            ),
        )
        .reset_index()
    )

    result = result[result["customer_count"] >= 2].copy()

    result["network_risk"] = (
        result["average_risk"]
        + (result["customer_count"] - 1) * 5
    ).clip(upper=100).round(2)

    return (
        result[columns]
        .sort_values(
            ["network_risk", "customer_count"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )


def fraud_ring_candidates(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Combine shared-device and shared-merchant investigation candidates."""
    columns = [
        "pattern",
        "entity_id",
        "transaction_count",
        "customer_count",
        "average_risk",
        "max_risk",
        "network_risk",
        "linked_customers",
        "reason",
    ]

    candidates = []

    devices = shared_device_patterns(transactions)

    for row in devices.itertuples(index=False):
        candidates.append(
            {
                "pattern": "Shared device",
                "entity_id": row.device_id,
                "transaction_count": row.transaction_count,
                "customer_count": row.customer_count,
                "average_risk": row.average_risk,
                "max_risk": row.max_risk,
                "network_risk": row.network_risk,
                "linked_customers": row.linked_customers,
                "reason": (
                    f"One device is linked to {row.customer_count} customers "
                    f"across {row.merchant_count} merchants."
                ),
            }
        )

    merchants = shared_merchant_patterns(transactions)

    for row in merchants.itertuples(index=False):
        candidates.append(
            {
                "pattern": "Shared high-risk merchant",
                "entity_id": row.merchant_id,
                "transaction_count": row.transaction_count,
                "customer_count": row.customer_count,
                "average_risk": row.average_risk,
                "max_risk": row.max_risk,
                "network_risk": row.network_risk,
                "linked_customers": row.linked_customers,
                "reason": (
                    f"Merchant is linked to {row.customer_count} "
                    "customers with high-risk transactions."
                ),
            }
        )

    if not candidates:
        return pd.DataFrame(columns=columns)

    return (
        pd.DataFrame(candidates, columns=columns)
        .sort_values("network_risk", ascending=False)
        .reset_index(drop=True)
    )


def relationship_edges(
    transactions: pd.DataFrame,
    limit: int = 80,
) -> pd.DataFrame:
    """Return the highest-risk customer/merchant transaction links."""
    return (
        transactions.nlargest(limit, "risk_score")[
            ["transaction_id", "customer_id", "merchant_id", "risk_score"]
        ]
        .reset_index(drop=True)
    )


def fallback_relationship_layout(
    transactions: pd.DataFrame,
    limit: int = 80,
):
    """Build a deterministic bipartite layout without optional graph libraries."""
    selected = relationship_edges(transactions, limit)
    customers = sorted(selected["customer_id"].astype(str).unique())
    merchants = sorted(selected["merchant_id"].astype(str).unique())

    positions = {}
    node_kinds = {}

    for entity_ids, x_position, kind in (
        (customers, -1.0, "customer"),
        (merchants, 1.0, "merchant"),
    ):
        denominator = max(len(entity_ids) - 1, 1)

        for index, entity_id in enumerate(entity_ids):
            node = f"{kind.title()} {entity_id}"
            y_position = (
                1.0 - 2.0 * index / denominator
                if len(entity_ids) > 1
                else 0.0
            )
            positions[node] = (x_position, y_position)
            node_kinds[node] = kind

    edges = list(
        dict.fromkeys(
            (
                f"Customer {row.customer_id}",
                f"Merchant {row.merchant_id}",
            )
            for row in selected.itertuples(index=False)
        )
    )

    return positions, edges, node_kinds


def relationship_graph(
    transactions: pd.DataFrame,
    limit: int = 80,
):
    """Create a NetworkX graph when that optional package is installed."""
    import networkx as nx

    graph = nx.Graph()

    for row in relationship_edges(
        transactions,
        limit,
    ).itertuples(index=False):
        customer = f"Customer {row.customer_id}"
        merchant = f"Merchant {row.merchant_id}"

        graph.add_node(customer, kind="customer")
        graph.add_node(merchant, kind="merchant")

        graph.add_edge(
            customer,
            merchant,
            risk=float(row.risk_score),
            transaction_id=row.transaction_id,
        )

    return graph
