"""Entity-level risk analytics and explainable customer/device/merchant graphs."""

from __future__ import annotations

import pandas as pd

from fraudlens.detection import calculate_risk_band


def entity_risk(transactions: pd.DataFrame, entity: str) -> pd.DataFrame:
    if entity not in {"customer_id", "merchant_id"}:
        raise ValueError("entity must be customer_id or merchant_id.")
    risk_transactions = transactions.copy()
    risk_transactions["risk_band"] = calculate_risk_band(risk_transactions["risk_score"])
    return (
        risk_transactions.groupby(entity, as_index=False)
        .agg(
            transactions=("transaction_id", "count"),
            total_amount=("amount", "sum"),
            average_risk=("risk_score", "mean"),
            high_count=("risk_band", lambda values: (values == "High").sum()),
            review_count=("risk_band", lambda values: (values == "Review").sum()),
        )
        .sort_values(["average_risk", "transactions"], ascending=[False, False])
        .reset_index(drop=True)
    )


def shared_device_patterns(
    transactions: pd.DataFrame,
    *,
    min_customers: int = 2,
    min_transactions: int = 3,
) -> pd.DataFrame:
    """Find devices used by multiple customers with a minimum transaction count."""
    columns = [
        "device_id", "transaction_count", "customer_count", "merchant_count",
        "average_risk", "max_risk", "linked_customers", "linked_merchants",
        "network_risk",
    ]
    required = {
        "device_id", "customer_id", "merchant_id", "transaction_id", "risk_score",
    }
    if not required.issubset(transactions.columns):
        return pd.DataFrame(columns=columns)
    if min_customers < 2 or min_transactions < 1:
        raise ValueError("Shared-device thresholds require >=2 customers and >=1 transaction.")

    frame = transactions.dropna(
        subset=["device_id", "customer_id", "merchant_id"]
    ).copy()
    for column in ["device_id", "customer_id", "merchant_id"]:
        frame[column] = frame[column].astype(str).str.strip()
    frame = frame[
        frame["device_id"].ne("")
        & frame["customer_id"].ne("")
        & frame["merchant_id"].ne("")
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    result = (
        frame.groupby("device_id", as_index=False)
        .agg(
            transaction_count=("transaction_id", "nunique"),
            customer_count=("customer_id", "nunique"),
            merchant_count=("merchant_id", "nunique"),
            average_risk=("risk_score", "mean"),
            max_risk=("risk_score", "max"),
            linked_customers=(
                "customer_id",
                lambda values: ", ".join(sorted(values.unique())[:15]),
            ),
            linked_merchants=(
                "merchant_id",
                lambda values: ", ".join(sorted(values.unique())[:15]),
            ),
        )
    )
    result = result[
        (result["customer_count"] >= min_customers)
        & (result["transaction_count"] >= min_transactions)
    ].copy()
    result["network_risk"] = (
        result["average_risk"]
        + (result["customer_count"] - 1) * 4
        + (result["merchant_count"] - 1) * 2
    ).clip(upper=100).round(2)
    return (
        result[columns]
        .sort_values(["network_risk", "customer_count"], ascending=[False, False])
        .reset_index(drop=True)
    )


def shared_merchant_patterns(
    transactions: pd.DataFrame,
    risk_threshold: float = 70.0,
    *,
    min_customers: int = 2,
    min_transactions: int = 3,
) -> pd.DataFrame:
    """Find high-risk merchant activity across multiple customers.

    Counts refer to transactions meeting risk_threshold, not all merchant sales.
    A shared merchant is an investigation lead, not evidence of merchant fraud.
    """
    columns = [
        "merchant_id", "transaction_count", "customer_count", "average_risk",
        "max_risk", "linked_customers", "network_risk",
    ]
    required = {"merchant_id", "customer_id", "transaction_id", "risk_score"}
    if not required.issubset(transactions.columns):
        return pd.DataFrame(columns=columns)
    if min_customers < 2 or min_transactions < 1:
        raise ValueError("Merchant thresholds require >=2 customers and >=1 transaction.")
    if not 0 <= risk_threshold <= 100:
        raise ValueError("risk_threshold must be between 0 and 100.")

    frame = transactions[
        pd.to_numeric(transactions["risk_score"], errors="coerce") >= risk_threshold
    ].dropna(subset=["merchant_id", "customer_id"]).copy()
    frame["merchant_id"] = frame["merchant_id"].astype(str).str.strip()
    frame["customer_id"] = frame["customer_id"].astype(str).str.strip()
    frame = frame[frame["merchant_id"].ne("") & frame["customer_id"].ne("")]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    result = (
        frame.groupby("merchant_id", as_index=False)
        .agg(
            transaction_count=("transaction_id", "nunique"),
            customer_count=("customer_id", "nunique"),
            average_risk=("risk_score", "mean"),
            max_risk=("risk_score", "max"),
            linked_customers=(
                "customer_id",
                lambda values: ", ".join(sorted(values.unique())[:15]),
            ),
        )
    )
    result = result[
        (result["customer_count"] >= min_customers)
        & (result["transaction_count"] >= min_transactions)
    ].copy()
    result["network_risk"] = (
        result["average_risk"] + (result["customer_count"] - 1) * 5
    ).clip(upper=100).round(2)
    return (
        result[columns]
        .sort_values(["network_risk", "customer_count"], ascending=[False, False])
        .reset_index(drop=True)
    )


def fraud_ring_candidates(
    transactions: pd.DataFrame,
    *,
    device_min_customers: int = 2,
    device_min_transactions: int = 3,
    merchant_risk_threshold: float = 70.0,
    merchant_min_customers: int = 2,
    merchant_min_transactions: int = 3,
) -> pd.DataFrame:
    """Combine shared-device and shared-high-risk-merchant investigation leads."""
    columns = [
        "pattern", "entity_id", "transaction_count", "customer_count",
        "average_risk", "max_risk", "network_risk", "linked_customers", "reason",
    ]
    candidates = []
    for row in shared_device_patterns(
        transactions,
        min_customers=device_min_customers,
        min_transactions=device_min_transactions,
    ).itertuples(index=False):
        candidates.append({
            "pattern": "Shared device",
            "entity_id": row.device_id,
            "transaction_count": row.transaction_count,
            "customer_count": row.customer_count,
            "average_risk": row.average_risk,
            "max_risk": row.max_risk,
            "network_risk": row.network_risk,
            "linked_customers": row.linked_customers,
            "reason": (
                f"Device is linked to {row.customer_count} customers across "
                f"{row.transaction_count} transactions and {row.merchant_count} merchants; "
                "review whether this sharing is expected."
            ),
        })
    for row in shared_merchant_patterns(
        transactions,
        risk_threshold=merchant_risk_threshold,
        min_customers=merchant_min_customers,
        min_transactions=merchant_min_transactions,
    ).itertuples(index=False):
        candidates.append({
            "pattern": "Shared high-risk merchant",
            "entity_id": row.merchant_id,
            "transaction_count": row.transaction_count,
            "customer_count": row.customer_count,
            "average_risk": row.average_risk,
            "max_risk": row.max_risk,
            "network_risk": row.network_risk,
            "linked_customers": row.linked_customers,
            "reason": (
                f"Merchant has {row.transaction_count} qualifying high-risk "
                f"transactions across {row.customer_count} customers."
            ),
        })
    if not candidates:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(candidates, columns=columns)
        .sort_values("network_risk", ascending=False)
        .reset_index(drop=True)
    )


def relationship_edges(transactions: pd.DataFrame, limit: int = 80) -> pd.DataFrame:
    """Return the highest-risk customer/merchant transaction links."""
    required = ["transaction_id", "customer_id", "merchant_id", "risk_score"]
    if not set(required).issubset(transactions.columns):
        return pd.DataFrame(columns=required)
    return (
        transactions.nlargest(limit, "risk_score")[required]
        .reset_index(drop=True)
    )


def fallback_relationship_layout(
    transactions: pd.DataFrame,
    limit: int = 80,
    *,
    device_min_customers: int = 2,
    device_min_transactions: int = 3,
):
    """Build deterministic three-column customer/device/merchant layout."""
    selected = relationship_edges(transactions, limit)
    customers = set(selected["customer_id"].astype(str))
    merchants = set(selected["merchant_id"].astype(str))
    devices = set()

    shared = shared_device_patterns(
        transactions,
        min_customers=device_min_customers,
        min_transactions=device_min_transactions,
    )
    if not shared.empty and "device_id" in transactions:
        qualifying_devices = set(shared["device_id"].astype(str))
        device_rows = transactions[
            transactions["device_id"].astype(str).isin(qualifying_devices)
        ]
        customers.update(device_rows["customer_id"].astype(str))
        devices.update(qualifying_devices)

    positions: dict[str, tuple[float, float]] = {}
    node_kinds: dict[str, str] = {}
    for entity_ids, x_position, kind in (
        (sorted(customers), -1.0, "customer"),
        (sorted(devices), 0.0, "device"),
        (sorted(merchants), 1.0, "merchant"),
    ):
        denominator = max(len(entity_ids) - 1, 1)
        for index, entity_id in enumerate(entity_ids):
            node = f"{kind.title()} {entity_id}"
            y_position = (
                1.0 - 2.0 * index / denominator if len(entity_ids) > 1 else 0.0
            )
            positions[node] = (x_position, y_position)
            node_kinds[node] = kind

    edges = set()
    for row in selected.itertuples(index=False):
        edges.add((f"Customer {row.customer_id}", f"Merchant {row.merchant_id}"))
    if devices:
        qualifying = set(shared["device_id"].astype(str))
        device_rows = transactions[
            transactions["device_id"].astype(str).isin(qualifying)
        ][["customer_id", "device_id"]].drop_duplicates()
        for row in device_rows.itertuples(index=False):
            edges.add((f"Customer {row.customer_id}", f"Device {row.device_id}"))
    valid_edges = sorted(
        (source, target) for source, target in edges
        if source in positions and target in positions
    )
    return positions, valid_edges, node_kinds


def relationship_graph(
    transactions: pd.DataFrame,
    limit: int = 80,
    *,
    device_min_customers: int = 2,
    device_min_transactions: int = 3,
):
    """Create a NetworkX graph with customer, device and merchant entities."""
    import networkx as nx

    graph = nx.Graph()
    selected = relationship_edges(transactions, limit)
    for row in selected.itertuples(index=False):
        customer = f"Customer {row.customer_id}"
        merchant = f"Merchant {row.merchant_id}"
        graph.add_node(customer, kind="customer")
        graph.add_node(merchant, kind="merchant")
        graph.add_edge(
            customer, merchant,
            relationship="transaction_merchant",
            risk=float(row.risk_score),
            transaction_id=str(row.transaction_id),
        )

    shared = shared_device_patterns(
        transactions,
        min_customers=device_min_customers,
        min_transactions=device_min_transactions,
    )
    if not shared.empty and "device_id" in transactions:
        qualifying = set(shared["device_id"].astype(str))
        device_rows = transactions[
            transactions["device_id"].astype(str).isin(qualifying)
        ][["customer_id", "device_id"]].drop_duplicates()
        for row in device_rows.itertuples(index=False):
            customer = f"Customer {row.customer_id}"
            device = f"Device {row.device_id}"
            graph.add_node(customer, kind="customer")
            graph.add_node(device, kind="device")
            graph.add_edge(
                customer, device,
                relationship="shared_device",
            )
    return graph



def connected_component_summary(edges, nodes=None) -> pd.DataFrame:
    """Summarise connected components using a dependency-free graph traversal."""
    adjacency: dict[str, set[str]] = {}
    for source, target in edges:
        source, target = str(source), str(target)
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)
    for node in nodes or []:
        adjacency.setdefault(str(node), set())

    seen: set[str] = set()
    summaries = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        stack = [start]
        component = []
        seen.add(start)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbour in adjacency[current]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        counts = {
            kind: sum(node.startswith(f"{kind.title()} ") for node in component)
            for kind in ("customer", "device", "merchant")
        }
        summaries.append({
            "component_id": f"COMP-{len(summaries) + 1:03d}",
            "node_count": len(component),
            "customer_count": counts["customer"],
            "device_count": counts["device"],
            "merchant_count": counts["merchant"],
            "entities": ", ".join(sorted(component)[:20]),
        })
    return pd.DataFrame(
        summaries,
        columns=[
            "component_id", "node_count", "customer_count",
            "device_count", "merchant_count", "entities",
        ],
    ).sort_values("node_count", ascending=False, ignore_index=True)
