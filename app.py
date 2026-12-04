"""FraudLens Streamlit application."""

from __future__ import annotations

import hashlib
import pandas as pd
from sklearn.metrics import precision_recall_curve
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fraudlens.analytics import (
    entity_risk,
    connected_component_summary,
    fallback_relationship_layout,
    fraud_ring_candidates,
    relationship_graph,
    shared_device_patterns,
    shared_merchant_patterns,
)


from fraudlens.data import generate_transactions
from fraudlens.database import DEFAULT_DB_PATH, load_investigations, persist_transactions, update_investigation
from fraudlens.detection import (
    calculate_risk_band,
    evaluate_threshold,
    score_transactions,
    train_detector,
)
from fraudlens.explainability import explain_global, explain_transaction
from fraudlens.integrations import investigation_summary
from fraudlens.reports import (
    csv_bytes,
    pdf_bytes,
    investigation_pdf_bytes,
    evaluation_json_bytes,
    save_evaluation_json,
)


st.set_page_config(page_title="FraudLens | Risk Intelligence", page_icon="◈", layout="wide")

theme_mode = st.sidebar.selectbox("Appearance", ["Dark", "Light"], index=0)
plotly_template = "plotly_white" if theme_mode == "Light" else "plotly_dark"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink:#e7eefb; --muted:#91a1bb; --panel:#101b30; --line:#21324c; --cyan:#56e0e5; --violet:#a78bfa; }
    .stApp { background: radial-gradient(ellipse at 75% -15%, #202550 0, #0a1222 50%, #070d18 100%); color:var(--ink); font-family:'DM Sans',sans-serif; }
    h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#f0f5ff !important; }
    [data-testid="stSidebar"] { background:#0b1425; border-right:1px solid var(--line); }
    [data-testid="stMetric"] { background:linear-gradient(145deg,#13213a,#0e192c); border:1px solid #263957; border-radius:14px; padding:16px 18px; }
    [data-testid="stMetricLabel"] { color:#91a1bb !important; }
    [data-testid="stMetricValue"] { color:#e7eefb !important; font-family:'Space Grotesk',sans-serif; }
    .hero { border:1px solid #2a3a59; background:linear-gradient(110deg,rgba(19,34,59,.96),rgba(30,31,69,.82)); padding:25px 28px; border-radius:18px; margin-bottom:22px; }
    .eyebrow { color:var(--cyan); text-transform:uppercase; letter-spacing:.16em; font-weight:700; font-size:11px; }
    .hero p { color:#aab8cf; margin:5px 0 0; }
    .stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid #253550; }
    .stTabs [data-baseweb="tab"] { background:#101a2d; border-radius:9px 9px 0 0; color:#aab8cf; padding:10px 18px; }
    .stTabs [aria-selected="true"] { color:#56e0e5 !important; border-bottom:2px solid #56e0e5; }
    .disclaimer { color:#95a5bf; font-size:12px; border-left:2px solid #a78bfa; padding:8px 12px; background:#101a2d; border-radius:0 8px 8px 0; }
    div[data-testid="stDataFrame"] { border:1px solid #233550; border-radius:12px; overflow:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

if theme_mode == "Light":
    st.markdown(
        """
        <style>
        .stApp { background:#f5f7fb !important; color:#172033 !important; }
        h1,h2,h3,h4 { color:#172033 !important; }
        p,label,span { color:inherit; }
        [data-testid="stSidebar"] { background:#edf1f7 !important; border-right:1px solid #d8e0ec; }
        [data-testid="stMetric"] { background:#ffffff !important; border:1px solid #d8e0ec !important; }
        [data-testid="stMetricLabel"] { color:#526078 !important; }
        [data-testid="stMetricValue"] { color:#172033 !important; }
        .hero { background:#ffffff !important; border-color:#d8e0ec !important; }
        .hero h1 { color:#172033 !important; }
        .hero p,.disclaimer { color:#526078 !important; }
        .disclaimer { background:#edf1f7 !important; }
        .stTabs [data-baseweb="tab"] { background:#edf1f7 !important; color:#526078 !important; }
        .stTabs [aria-selected="true"] { color:#075985 !important; border-bottom-color:#0284c7 !important; }
        div[data-testid="stDataFrame"] { border-color:#d8e0ec !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _data(sample_size: int) -> pd.DataFrame:
    return generate_transactions(n=sample_size, seed=42)


@st.cache_resource(show_spinner="Training the local risk model...")
def _detector(data: pd.DataFrame):
    return train_detector(data)


@st.cache_data(show_spinner="Calculating global SHAP importance...")
def _global_explanation(data: pd.DataFrame, sample_size: int = 100, seed: int = 42):
    return explain_global(
        _detector(data),
        data,
        max_samples=sample_size,
        top_n=8,
        random_state=seed,
    )


with st.sidebar:
    st.markdown("## FraudLens")
    st.caption("FINANCIAL RISK INTELLIGENCE")
    st.markdown("---")
    st.markdown("**Workspace**")
    st.markdown("`LOCAL MODE` · SQLite")
    dataset_size = st.selectbox(
        "Synthetic dataset size",
        options=[3000, 50000],
        index=0,
        format_func=lambda value: f"{value:,} transactions",
        help="The 50K option is a larger synthetic demonstration sample.",
    )
    st.markdown("**Dataset**")
    st.markdown(f"{dataset_size:,} reproducible synthetic transactions")
    st.markdown("**Model**")
    st.markdown("Random Forest · chronological train / validation / test")
    st.markdown("---")
    st.caption("Optional cloud and Gemini connections are inactive unless configured.")

data = _data(dataset_size)
detector = _detector(data)
dataset_fingerprint = hashlib.sha256(
    pd.util.hash_pandas_object(data, index=True).values.tobytes()
).hexdigest()
evaluation_artifact_path = save_evaluation_json(
    detector,
    dataset_rows=len(data),
    dataset_fingerprint=dataset_fingerprint,
)
scored = score_transactions(data, detector)
persist_transactions(scored, DEFAULT_DB_PATH)
scored["risk_band"] = calculate_risk_band(scored["risk_score"])

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">◈ Intelligence workspace · Local-first</div>
      <h1 style="margin:5px 0 0;font-size:34px">Fraud detection, with context.</h1>
      <p>Prioritize unusual activity, investigate relationships, and document decisions — without treating a model score as a verdict.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="disclaimer">⚠  Synthetic demo data only. Risk bands are review-priority indicators, not confirmed fraud determinations. Investigation status is tracked separately.</div>',
    unsafe_allow_html=True,
)
st.write("")

total = len(scored)
high = int((scored["risk_band"] == "High").sum())
review = int((scored["risk_band"] == "Review").sum())
mean_risk = float(scored["risk_score"].mean())
metric_cols = st.columns(4)
metric_cols[0].metric("Transactions monitored", f"{total:,}")
metric_cols[1].metric("High-risk band", f"{high:,}", f"{high / total:.1%} of sample")
metric_cols[2].metric("Review-risk band", f"{review:,}", "Risk band; independent of investigation status")
metric_cols[3].metric("Mean risk signal", f"{mean_risk:.1f}/100")


overview_tab, live_tab, case_tab, entities_tab, network_tab, reports_tab = st.tabs(
    [
        "Overview",
        "Live Monitor",
        "Investigations",
        "Entity risk",
        "Network view",
        "Reports & model",
    ]
)

# ---------------- LIVE FRAUD MONITOR ----------------

if "live_monitoring" not in st.session_state:
    st.session_state.live_monitoring = False

if "live_transactions" not in st.session_state:
    st.session_state.live_transactions = pd.DataFrame()

if "live_batch_number" not in st.session_state:
    st.session_state.live_batch_number = 0


with live_tab:
    st.subheader("Real-Time Fraud Monitoring")
    st.caption(
        "Simulated transaction stream · Random Forest + rule-based screening"
    )

    st.info(
        "Demo mode: Transactions are synthetically generated every 5 seconds. "
        "This is not connected to a real payment gateway."
    )

    control_left, control_right = st.columns(2)

    with control_left:
        if st.button(
            "Start Monitoring",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.live_monitoring,
        ):
            st.session_state.live_monitoring = True
            st.rerun()

    with control_right:
        if st.button(
            "Stop Monitoring",
            use_container_width=True,
            disabled=not st.session_state.live_monitoring,
        ):
            st.session_state.live_monitoring = False
            st.rerun()

    @st.fragment(run_every=5)
    def render_live_monitor():
        if st.session_state.live_monitoring:
            st.session_state.live_batch_number += 1

            batch_number = st.session_state.live_batch_number
            seed = 9000 + batch_number

            # Generate a fresh synthetic batch.
            batch = generate_transactions(n=100, seed=seed)
            batch = batch.sample(
                n=10,
                random_state=seed,
            ).copy().reset_index(drop=True)

            # Give simulated transactions current timestamps.
            now = pd.Timestamp.now(tz="UTC")
            batch["timestamp"] = now
            batch["hour"] = now.hour

            # Give every live transaction a unique ID.
            batch["transaction_id"] = [
                f"LIVE{batch_number:06d}{i:03d}"
                for i in range(len(batch))
            ]

            # Apply the existing FraudLens detection engine.
            scored_batch = score_transactions(batch, detector)

            # Do not retain synthetic ground-truth labels in the live feed.
            scored_batch = scored_batch.drop(
                columns=["synthetic_label", "synthetic_scenario"],
                errors="ignore",
            )

            existing = st.session_state.live_transactions

            updated = pd.concat(
                [existing, scored_batch],
                ignore_index=True,
            )

            # Keep the latest 200 transactions.
            st.session_state.live_transactions = updated.tail(200).reset_index(
                drop=True
            )

        feed = st.session_state.live_transactions

        if feed.empty:
            st.info("No live transactions yet. Start monitoring to begin.")
            return

        high_count = int((feed["risk_band"] == "High").sum())
        review_count = int((feed["risk_band"] == "Review").sum())
        total_count = len(feed)

        metric_left, metric_middle, metric_right = st.columns(3)

        metric_left.metric("Transactions received", total_count)
        metric_middle.metric("High-risk alerts", high_count)
        metric_right.metric("Review required", review_count)

        st.markdown("### High-Risk Alerts")

        alerts = feed[feed["risk_band"] == "High"].sort_values(
            "timestamp",
            ascending=False,
        )

        if alerts.empty:
            st.success("No High-risk transactions in the current feed.")
        else:
            st.warning(
                f"{len(alerts)} High-risk transaction(s) require analyst review."
            )

            st.dataframe(
                alerts[
                    [
                        "transaction_id",
                        "timestamp",
                        "amount",
                        "currency",
                        "risk_score",
                        "risk_band",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### Live Transaction Feed")

        st.dataframe(
            feed.sort_values(
                "timestamp",
                ascending=False,
            )[
                [
                    "transaction_id",
                    "timestamp",
                    "customer_id",
                    "merchant_id",
                    "amount",
                    "currency",
                    "channel",
                    "risk_score",
                    "risk_band",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        if st.session_state.live_monitoring:
            st.caption(
                "Monitoring active · New batch approximately every 5 seconds."
            )
        else:
            st.caption("Monitoring stopped. Previously received transactions remain visible.")

    render_live_monitor()

# ---------------- END LIVE FRAUD MONITOR ----------------

with overview_tab:
    st.subheader("Fraud Alert Intelligence")
    st.caption(
        "Risk-based screening insights from the synthetic transaction dataset."
    )

    # Daily transaction and risk trends
    trend_data = scored.copy()
    trend_data["day"] = pd.to_datetime(
        trend_data["timestamp"], utc=True
    ).dt.date

    trend = (
        trend_data.groupby(["day", "risk_band"])
        .size()
        .reset_index(name="transactions")
    )

    left, right = st.columns(2)

    with left:
        fig = px.line(
            trend,
            x="day",
            y="transactions",
            color="risk_band",
            markers=True,
            color_discrete_map={
                "Low": "#38bdf8",
                "Review": "#a78bfa",
                "High": "#fb7185",
            },
            title="Daily transaction risk trends",
        )
        fig.update_layout(
            template=plotly_template,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=350,
            font_color="#aab8cf",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        band_counts = (
            scored["risk_band"]
            .value_counts()
            .reindex(["Low", "Review", "High"], fill_value=0)
            .rename_axis("Band")
            .reset_index(name="Transactions")
        )

        fig = px.pie(
            band_counts,
            names="Band",
            values="Transactions",
            hole=0.68,
            color="Band",
            color_discrete_map={
                "Low": "#38bdf8",
                "Review": "#a78bfa",
                "High": "#fb7185",
            },
            title="Overall risk distribution",
        )
        fig.update_layout(
            template=plotly_template,
            paper_bgcolor="rgba(0,0,0,0)",
            height=350,
            font_color="#aab8cf",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Alert severity and analyst recommendations
    st.divider()
    st.subheader("Prioritised Fraud Alerts")

    alerts = scored.copy()

    def assign_severity(score):
        if score >= 85:
            return "Critical"
        if score >= 70:
            return "High"
        if score >= 50:
            return "Elevated"
        return "Routine"

    def recommended_action(score):
        if score >= 85:
            return "Urgent analyst review; independently verify the transaction."
        if score >= 70:
            return "Review customer activity and verify unusual transaction signals."
        if score >= 50:
            return "Check transaction amount, device and activity patterns."
        return "Continue standard monitoring."

    alerts["severity"] = alerts["risk_score"].apply(assign_severity)
    alerts["recommended_action"] = alerts["risk_score"].apply(
        recommended_action
    )

    critical_count = int((alerts["severity"] == "Critical").sum())
    high_count = int((alerts["severity"] == "High").sum())
    elevated_count = int((alerts["severity"] == "Elevated").sum())

    metric_columns = st.columns(3)
    metric_columns[0].metric("Critical alerts", critical_count)
    metric_columns[1].metric("High alerts", high_count)
    metric_columns[2].metric("Elevated alerts", elevated_count)

    priority_alerts = (
        alerts[alerts["severity"].isin(["Critical", "High", "Elevated"])]
        .sort_values("risk_score", ascending=False)
        .head(20)
    )

   
    priority_alerts = (
        alerts[alerts["severity"].isin(["Critical", "High", "Elevated"])]
        .sort_values("risk_score", ascending=False)
        .head(20)
    )

    if priority_alerts.empty:
        st.success("No elevated-priority alerts in this dataset.")
    else:
        alert_columns = [
            "transaction_id",
            "customer_id",
            "merchant_id",
            "amount",
            "risk_score",
            "risk_band",
            "severity",
            "behavioural_profile",
            "behavioural_signal_count",
            "behavioural_reasons",
            "recommended_action",
        ]

        st.dataframe(
            priority_alerts[alert_columns],
            use_container_width=True,
            hide_index=True,
        )


    # Highest-risk signals
    st.divider()
    st.subheader("Highest-Risk Transactions")

    st.dataframe(
        scored.nlargest(10, "risk_score")[
            [
                "transaction_id",
                "timestamp",
                "amount",
                "currency",
                "channel",
                "risk_score",
                "risk_band",
            ]
        ].assign(
            timestamp=lambda frame: pd.to_datetime(
                frame["timestamp"], utc=True
            ).dt.strftime("%Y-%m-%d %H:%M UTC")
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Severity levels are operational prioritisation bands, not proof of fraud. "
        "All records in this demonstration use synthetic data."
    )



   
with case_tab:
    investigations = load_investigations(DEFAULT_DB_PATH)
    display_cases = investigations.drop(columns=["payload_json"])
    display_cases["risk_band"] = calculate_risk_band(display_cases["risk_score"])

    col_filter, col_status, col_search = st.columns([1, 1, 2])

    with col_filter:
        selected_band = st.multiselect(
            "Risk band",
            ["High", "Review", "Low"],
            default=["High", "Review"],
        )

    with col_status:
        status_options = [
            "Unreviewed",
            "Under review",
            "Escalated",
            "Closed - no action",
        ]
        selected_status = st.multiselect(
            "Investigation status",
            status_options,
            default=status_options,
        )

    with col_search:
        search_id = st.text_input(
            "Find transaction, customer, or merchant",
            placeholder="e.g. TX00001234",
        )

    cases = display_cases[
        display_cases["risk_band"].isin(selected_band)
        & display_cases["status"].isin(selected_status)
    ]

    if search_id:
        mask = cases[
            ["transaction_id", "customer_id", "merchant_id"]
        ].astype(str).apply(
            lambda column: column.str.contains(
                search_id,
                case=False,
                regex=False,
            )
        ).any(axis=1)

        cases = cases[mask]

    st.dataframe(
        cases[
            [
                "transaction_id",
                "timestamp",
                "customer_id",
                "merchant_id",
                "amount",
                "risk_score",
                "risk_band",
                "status",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    case_ids = cases["transaction_id"].tolist()

    if case_ids:
        selected_id = st.selectbox("Open investigation", case_ids)

        selected = scored.loc[
            scored["transaction_id"] == selected_id
        ].iloc[0]

        explanation = explain_transaction(selected, detector)

        detail_col, explain_col = st.columns([1, 1])

        with detail_col:
            st.markdown(f"### {selected_id}")
            st.write(
                f"**Amount:** {selected['currency']} "
                f"{selected['amount']:,.2f}"
            )
            st.write(
                f"**Customer / merchant:** "
                f"{selected['customer_id']} / {selected['merchant_id']}"
            )
            st.write(
                f"**Risk band:** {selected['risk_band']} "
                f"- {selected['risk_score']:.1f}/100"
            )
            st.caption(
                "A model flag is not a confirmed fraud finding."
            )

        with explain_col:
            st.markdown(
                f"### Explanation - {explanation['method']}"
            )

            explanation_df = pd.DataFrame(
                explanation["contributions"]
            )

            if not explanation_df.empty:
                if explanation["method"] == "SHAP":
                    fig_explanation = px.bar(
                        explanation_df,
                        x="impact",
                        y="feature",
                        orientation="h",
                        color="impact",
                        color_continuous_scale="RdBu",
                        title="Local SHAP feature contributions",
                        labels={
                            "impact": "SHAP contribution",
                            "feature": "Feature",
                        },
                    )

                    fig_explanation.add_vline(
                        x=0,
                        line_dash="dash",
                        line_color="white",
                    )

                    fig_explanation.update_layout(
                        template=plotly_template,
                        height=350,
                        showlegend=False,
                        coloraxis_showscale=False,
                        margin=dict(
                            l=10, r=10, t=45, b=10
                        ),
                    )

                    st.plotly_chart(
                        fig_explanation,
                        use_container_width=True,
                    )
                else:
                    st.info(
                        "This is a global model feature-importance fallback, "
                        "not a local SHAP explanation. Global explainability "
                        "details are available in Reports & model."
                    )

                st.dataframe(
                    explanation_df,
                    hide_index=True,
                    use_container_width=True,
                )

            st.caption(
                f"Model fraud probability: {explanation.get('prediction_value', 0.0):.1%}"
            )
            if explanation.get("note"):
                st.caption(explanation["note"])

        # CUSTOMER 360 RISK PROFILE
        st.divider()
        st.subheader("Customer 360 - Risk Profile")

        customer_id = selected["customer_id"]

        customer_history = scored.loc[
            scored["customer_id"].astype(str) == str(customer_id)
        ].copy()

        customer_history["timestamp"] = pd.to_datetime(
            customer_history["timestamp"],
            errors="coerce"
        )

        customer_history["risk_band"] = calculate_risk_band(
            customer_history["risk_score"]
        )

        customer_history = customer_history.sort_values(
            "timestamp"
        )

        total_customer_tx = len(customer_history)
        average_customer_risk = float(
            customer_history["risk_score"].mean()
        )
        maximum_customer_risk = float(
            customer_history["risk_score"].max()
        )
        high_risk_tx = int(
            (customer_history["risk_band"] == "High").sum()
        )

        st.markdown(f"**Customer ID:** `{customer_id}`")

        profile_cols = st.columns(4)

        profile_cols[0].metric(
            "Total Transactions",
            f"{total_customer_tx:,}"
        )

        profile_cols[1].metric(
            "Average Risk",
            f"{average_customer_risk:.1f}/100"
        )

        profile_cols[2].metric(
            "Highest Risk",
            f"{maximum_customer_risk:.1f}/100"
        )

        profile_cols[3].metric(
            "High-Risk Transactions",
            f"{high_risk_tx:,}"
        )

        # CUSTOMER RISK TIMELINE
        st.markdown("#### Customer Behaviour Timeline")

        timeline_data = customer_history.dropna(
            subset=["timestamp"]
        )

        if not timeline_data.empty:
            timeline_fig = px.scatter(
                timeline_data,
                x="timestamp",
                y="risk_score",
                color="risk_band",
                size="amount",
                hover_data=[
                    "transaction_id",
                    "merchant_id",
                    "amount",
                    "model_score",
                    "rule_score"
                ],
                title="Transaction Risk Over Time",
                labels={
                    "timestamp": "Transaction Time",
                    "risk_score": "Risk Score",
                    "risk_band": "Risk Category",
                    "amount": "Transaction Amount"
                },
                color_discrete_map={
                    "Low": "#22c55e",
                    "Review": "#f59e0b",
                    "High": "#ef4444"
                }
            )

            timeline_fig.update_layout(
                template=plotly_template,
                height=420,
                margin=dict(l=15, r=15, t=50, b=15)
            )

            st.plotly_chart(
                timeline_fig,
                use_container_width=True
            )

        # CUSTOMER TRANSACTION HISTORY
        st.markdown("#### Complete Transaction History")

        history_columns = [
            "transaction_id",
            "timestamp",
            "merchant_id",
            "amount",
            "risk_score",
            "risk_band"
        ]

        st.dataframe(
            customer_history[history_columns].sort_values(
                "timestamp",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        # CUSTOMER INVESTIGATION SIGNAL
        if high_risk_tx > 0:
            st.warning(
                f"This customer has {high_risk_tx} high-risk "
                "transaction(s). Review the transaction evidence "
                "before making a decision."
            )
        else:
            st.info(
                "No transactions currently fall in the High risk band "
                "for this customer."
            )

        current = investigations.loc[
            investigations["transaction_id"] == selected_id
        ].iloc[0]

        with st.form("investigation_update"):
            status_options = [
                "Unreviewed",
                "Under review",
                "Escalated",
                "Closed - no action",
            ]

            status = st.selectbox(
                "Case status",
                status_options,
                index=status_options.index(current["status"]),
            )

            notes = st.text_area(
                "Analyst notes",
                value=current["analyst_notes"],
                max_chars=2000,
            )
            conclusion = st.text_area(
                "Analyst conclusion",
                value=current.get("analyst_conclusion", ""),
                max_chars=2000,
                help="Record the analyst's own conclusion. Do not treat model output as a verdict.",
            )

            submitted = st.form_submit_button(
                "Save investigation"
            )

        if submitted:
            update_investigation(
                selected_id,
                status,
                notes,
                DEFAULT_DB_PATH,
                conclusion,
            )
            st.success("Investigation record saved.")
            st.rerun()

       
        if st.button(
            "Draft investigation summary",
            key="summary",
        ):
            summary, source = investigation_summary(
                selected,
                explanation,
            )

            related_network_evidence = []
            device_id = str(selected.get("device_id", "")).strip()
            if device_id and device_id.lower() != "nan":
                device_rows = scored[
                    scored["device_id"].astype(str) == device_id
                ]
                device_customers = device_rows["customer_id"].astype(str).nunique()
                if device_customers >= 2 and device_rows["transaction_id"].nunique() >= 3:
                    related_network_evidence.append(
                        f"Device {device_id} is associated with "
                        f"{device_customers} customers across "
                        f"{device_rows['transaction_id'].nunique()} transactions "
                        "in this synthetic dataset."
                    )

            merchant_id = str(selected.get("merchant_id", ""))
            merchant_leads = shared_merchant_patterns(scored)
            matching_merchant = merchant_leads[
                merchant_leads["merchant_id"].astype(str) == merchant_id
            ] if not merchant_leads.empty else merchant_leads
            if not matching_merchant.empty:
                merchant_row = matching_merchant.iloc[0]
                related_network_evidence.append(
                    f"Merchant {merchant_id} has "
                    f"{int(merchant_row['transaction_count'])} qualifying high-risk "
                    f"transactions across {int(merchant_row['customer_count'])} customers."
                )

            if not related_network_evidence:
                related_network_evidence.append(
                    "No qualifying shared-device or shared-high-risk-merchant "
                    "relationship was identified for this transaction using "
                    "the default demonstration thresholds."
                )

            pdf_data = investigation_pdf_bytes(
                summary,
                title="FraudLens Investigation Evidence Report",
                transaction=selected,
                explanation=explanation,
                network_evidence=related_network_evidence,
                investigation_id=str(selected_id),
                analyst_notes=str(current.get("analyst_notes", "")),
                analyst_conclusion=str(current.get("analyst_conclusion", "")),
            )

            st.session_state["investigation_report_text"] = summary
            st.session_state["investigation_report_source"] = source
            st.session_state["investigation_report_pdf"] = pdf_data
            st.session_state["investigation_report_transaction_id"] = str(
                selected_id
            )

        if (
            st.session_state.get("investigation_report_transaction_id")
            == str(selected_id)
        ):
            st.markdown("### Investigation Evidence Summary")

            st.caption(
                st.session_state["investigation_report_source"]
            )

            st.markdown(
                st.session_state["investigation_report_text"]
            )

            st.download_button(
                label="Download Investigation PDF",
                data=st.session_state["investigation_report_pdf"],
                file_name=f"FraudLens_{selected_id}_Investigation.pdf",
                mime="application/pdf",
                key=f"investigation_pdf_{selected_id}",
                use_container_width=True,
            )

    else:
        st.info("No investigations match the current filters.")



    
with entities_tab:
    entity_choice = st.radio(
        "Analyze entity",
        ["Customers", "Merchants"],
        horizontal=True,
    )
    entity_column = "customer_id" if entity_choice == "Customers" else "merchant_id"

    risk_table = entity_risk(scored, entity_column)
    st.dataframe(
        risk_table.head(25),
        hide_index=True,
        use_container_width=True,
    )

    fig = px.scatter(
        risk_table.head(150),
        x="transactions",
        y="average_risk",
        size="high_count",
        color="average_risk",
        hover_name=entity_column,
        color_continuous_scale=["#38bdf8", "#a78bfa", "#fb7185"],
        title=f"{entity_choice} · activity vs. average risk signal",
    )
    fig.update_layout(
        template=plotly_template,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#aab8cf",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Entity scores summarize transaction screening signals; "
        "they do not establish customer or merchant wrongdoing."
    )

    if entity_choice == "Customers":
        st.divider()
        st.subheader("Customer Behaviour Timeline")
        st.write(
            "Explore an individual customer's transaction history, "
            "spending pattern and changing risk signals."
        )

        customer_ids = sorted(
            scored["customer_id"].dropna().astype(str).unique()
        )

        selected_customer = st.selectbox(
            "Select customer",
            customer_ids,
            key="behaviour_customer_select",
        )

        customer_history = scored[
            scored["customer_id"].astype(str) == selected_customer
        ].copy()

        customer_history["timestamp"] = pd.to_datetime(
            customer_history["timestamp"],
            errors="coerce",
            utc=True,
        )
        customer_history = (
            customer_history.dropna(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        if customer_history.empty:
            st.info("No transaction history available for this customer.")
        else:
            median_amount = float(customer_history["amount"].median())
            average_amount = float(customer_history["amount"].mean())

            customer_history["amount_vs_customer_median"] = (
                customer_history["amount"] / median_amount
                if median_amount > 0
                else 0
            )

            total_spend = float(customer_history["amount"].sum())
            average_risk = float(customer_history["risk_score"].mean())
            maximum_risk = float(customer_history["risk_score"].max())

            metric_cols = st.columns(4)
            metric_cols[0].metric(
                "Transactions",
                f"{len(customer_history):,}",
            )
            metric_cols[1].metric(
                "Total spending",
                f"${total_spend:,.2f}",
            )
            metric_cols[2].metric(
                "Average risk",
                f"{average_risk:.1f}/100",
            )
            metric_cols[3].metric(
                "Maximum risk",
                f"{maximum_risk:.1f}/100",
            )

            st.markdown("#### Spending behaviour")

            left_chart, right_chart = st.columns(2)

            with left_chart:
                amount_fig = px.line(
                    customer_history,
                    x="timestamp",
                    y="amount",
                    markers=True,
                    title="Transaction amount over time",
                    labels={
                        "timestamp": "Transaction time",
                        "amount": "Amount (USD)",
                    },
                )
                amount_fig.update_layout(
                    template=plotly_template,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#aab8cf",
                )
                st.plotly_chart(amount_fig, use_container_width=True)

            with right_chart:
                risk_fig = px.line(
                    customer_history,
                    x="timestamp",
                    y="risk_score",
                    markers=True,
                    title="Risk score over time",
                    labels={
                        "timestamp": "Transaction time",
                        "risk_score": "Risk score",
                    },
                )
                risk_fig.update_layout(
                    template=plotly_template,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#aab8cf",
                    yaxis_range=[0, 100],
                )
                st.plotly_chart(risk_fig, use_container_width=True)

            st.markdown("#### Transaction frequency")

            daily_activity = (
                customer_history.assign(
                    transaction_date=customer_history["timestamp"].dt.floor("D")
                )
                .groupby("transaction_date", as_index=False)
                .agg(
                    transaction_count=("transaction_id", "count"),
                    daily_spend=("amount", "sum"),
                )
            )

            frequency_fig = px.bar(
                daily_activity,
                x="transaction_date",
                y="transaction_count",
                title="Daily transaction frequency",
                labels={
                    "transaction_date": "Date",
                    "transaction_count": "Transactions",
                },
            )
            frequency_fig.update_layout(
                template=plotly_template,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#aab8cf",
            )
            st.plotly_chart(frequency_fig, use_container_width=True)

            st.markdown("#### Behavioural indicators")

            above_baseline = int(
                (customer_history["amount_vs_customer_median"] >= 2).sum()
            )

            indicator_cols = st.columns(3)
            indicator_cols[0].metric(
                "Median transaction",
                f"${median_amount:,.2f}",
            )
            indicator_cols[1].metric(
                "Average transaction",
                f"${average_amount:,.2f}",
            )
            indicator_cols[2].metric(
                "Transactions ≥ 2× median",
                above_baseline,
            )

            st.caption(
                "The spending comparison uses this customer's median "
                "transaction amount in the available synthetic sample. "
                "It is a screening indicator, not proof of fraud."
            )

            st.markdown("#### Complete customer transaction history")

            timeline_columns = [
                "transaction_id",
                "timestamp",
                "amount",
                "risk_score",
                "risk_band",
                "behavioural_profile",
                "behavioural_signal_count",
                "behavioural_reasons",
            ]

            timeline_columns = [
                column
                for column in timeline_columns
                if column in customer_history.columns
            ]

            st.dataframe(
                customer_history[timeline_columns].sort_values(
                    "timestamp",
                    ascending=False,
                ),
                hide_index=True,
                use_container_width=True,
            )



with network_tab:
    st.subheader("Fraud Ring Detection & Network Intelligence")
    st.caption(
        "Identify potentially connected customers, devices and merchants "
        "for further investigation."
    )

    # Analyst-configurable relationship thresholds
    threshold_cols = st.columns(4)
    device_min_customers = threshold_cols[0].number_input(
        "Minimum device customers", min_value=2, max_value=20, value=2, step=1
    )
    device_min_transactions = threshold_cols[1].number_input(
        "Minimum device transactions", min_value=3, max_value=100, value=3, step=1
    )
    merchant_risk_threshold = threshold_cols[2].slider(
        "Merchant risk threshold", min_value=50, max_value=100, value=70, step=5
    )
    merchant_min_transactions = threshold_cols[3].number_input(
        "Minimum high-risk merchant transactions",
        min_value=3, max_value=100, value=3, step=1,
    )

    # Generate network intelligence using the same configured thresholds.
    device_patterns = shared_device_patterns(
        scored,
        min_customers=int(device_min_customers),
        min_transactions=int(device_min_transactions),
    )
    merchant_patterns = shared_merchant_patterns(
        scored,
        risk_threshold=float(merchant_risk_threshold),
        min_customers=2,
        min_transactions=int(merchant_min_transactions),
    )
    ring_candidates = fraud_ring_candidates(
        scored,
        device_min_customers=int(device_min_customers),
        device_min_transactions=int(device_min_transactions),
        merchant_risk_threshold=float(merchant_risk_threshold),
        merchant_min_customers=2,
        merchant_min_transactions=int(merchant_min_transactions),
    )

    # Network risk overview
    highest_network_risk = (
        float(ring_candidates["network_risk"].max())
        if not ring_candidates.empty
        else 0.0
    )

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)

    metric_1.metric(
        "Shared Devices",
        f"{len(device_patterns):,}",
    )
    metric_2.metric(
        "Shared Merchants",
        f"{len(merchant_patterns):,}",
    )
    metric_3.metric(
        "Investigation Candidates",
        f"{len(ring_candidates):,}",
    )
    metric_4.metric(
        "Highest Network Risk",
        f"{highest_network_risk:.1f}/100",
    )

    st.divider()

    # Shared Device Intelligence
    st.subheader("1. Shared Device Intelligence")
    st.caption(
        "Devices associated with multiple customers. "
        "These connections may require additional review."
    )

    if device_patterns.empty:
        st.info("No shared-device patterns detected.")
    else:
        st.dataframe(
            device_patterns.head(20),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # Shared Merchant Intelligence
    st.subheader("2. Shared Merchant Intelligence")
    st.caption(
        "Merchants connected to multiple customers with transactions "
        "scoring 70 or above."
    )

    if merchant_patterns.empty:
        st.info("No shared high-risk merchant patterns detected.")
    else:
        st.dataframe(
            merchant_patterns.head(20),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # Potential Fraud Ring Candidates
    st.subheader("3. Potential Fraud Ring Candidates")

    if ring_candidates.empty:
        st.success("No potential network candidates found.")
    else:
        chart_data = ring_candidates.head(12).copy()

        fig_candidates = px.bar(
            chart_data,
            x="network_risk",
            y="entity_id",
            color="pattern",
            orientation="h",
            hover_data=[
                "customer_count",
                "transaction_count",
                "average_risk",
                "reason",
            ],
            title="Top Network Investigation Candidates",
            labels={
                "network_risk": "Network Risk Score",
                "entity_id": "Connected Entity",
                "pattern": "Pattern Type",
            },
            template=plotly_template,
        )

        fig_candidates.update_layout(
            height=430,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=55, b=10),
        )

        st.plotly_chart(
            fig_candidates,
            use_container_width=True,
        )

        st.markdown("#### Investigation Leads")

        candidate_columns = [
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

        st.dataframe(
            ring_candidates[candidate_columns].head(30),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    
    # Customer-Merchant Relationship Graph
    st.subheader("4. Customer-Merchant Relationship Network")
    st.caption(
        "Explore the highest-risk customer and merchant transaction connections. "
        "Hover over a node to inspect its identity."
    )

    graph_limit = 40

    try:
        import networkx as nx

        graph = relationship_graph(
            scored,
            limit=graph_limit,
            device_min_customers=int(device_min_customers),
            device_min_transactions=int(device_min_transactions),
        )
        positions = nx.spring_layout(
            graph,
            seed=42,
            k=0.9,
            iterations=100,
        )
        edges = list(graph.edges())
        nodes = [
            (node, attrs["kind"])
            for node, attrs in graph.nodes(data=True)
        ]
        layout_name = "NetworkX layout"

    except ImportError:
        positions, edges, node_kinds = fallback_relationship_layout(
            scored,
            limit=graph_limit,
            device_min_customers=int(device_min_customers),
            device_min_transactions=int(device_min_transactions),
        )
        nodes = list(node_kinds.items())
        layout_name = "Built-in layout"

    component_summary = connected_component_summary(
        edges,
        [node for node, _kind in nodes],
    )
    component_left, component_right = st.columns([1, 2])
    component_left.metric("Connected components", len(component_summary))
    component_left.metric(
        "Largest component",
        int(component_summary.iloc[0]["node_count"]) if not component_summary.empty else 0,
    )
    with component_right:
        if component_summary.empty:
            st.info("No connected components are available for the current graph.")
        else:
            st.dataframe(
                component_summary.head(8),
                hide_index=True,
                use_container_width=True,
            )

    # Draw relationship connections
    edge_x, edge_y = [], []

    for source, target in edges:
        x0, y0 = positions[source]
        x1, y1 = positions[target]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(
            width=1.2,
            color="rgba(100, 130, 170, 0.30)",
        ),
        hoverinfo="none",
        showlegend=False,
    )

    # Separate customer, device and merchant nodes
    customer_x, customer_y, customer_text = [], [], []
    device_x, device_y, device_text = [], [], []
    merchant_x, merchant_y, merchant_text = [], [], []

    for node, kind in nodes:
        x, y = positions[node]
        if kind == "customer":
            customer_x.append(x)
            customer_y.append(y)
            customer_text.append(node)
        elif kind == "device":
            device_x.append(x)
            device_y.append(y)
            device_text.append(node)
        else:
            merchant_x.append(x)
            merchant_y.append(y)
            merchant_text.append(node)

    customer_trace = go.Scatter(
        x=customer_x,
        y=customer_y,
        mode="markers",
        name="Customers",
        text=customer_text,
        hovertemplate="<b>%{text}</b><extra>Customer</extra>",
        marker=dict(
            size=13,
            color="#56e0e5",
            line=dict(width=1.5, color="#dbeafe"),
        ),
    )

    merchant_trace = go.Scatter(
        x=merchant_x,
        y=merchant_y,
        mode="markers",
        name="Merchants",
        text=merchant_text,
        hovertemplate="<b>%{text}</b><extra>Merchant</extra>",
        marker=dict(
            size=13,
            color="#a78bfa",
            line=dict(width=1.5, color="#ede9fe"),
        ),
    )

    device_trace = go.Scatter(
        x=device_x,
        y=device_y,
        mode="markers",
        name="Devices",
        text=device_text,
        hovertemplate="<b>%{text}</b><extra>Shared device</extra>",
        marker=dict(
            size=11,
            color="#fbbf24",
            symbol="diamond",
            line=dict(width=1.5, color="#fef3c7"),
        ),
    )

    fig = go.Figure(
        data=[
            edge_trace,
            customer_trace,
            device_trace,
            merchant_trace,
        ]
    )

    fig.update_layout(
        title=dict(
            text=(
                f"Customer-Device-Merchant Network | "
                f"Top {graph_limit} Risk Connections"
            ),
            font=dict(size=18),
        ),
        template=plotly_template,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=680,
        margin=dict(l=25, r=25, t=75, b=35),
        hovermode="closest",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(
            visible=False,
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            visible=False,
            showgrid=False,
            zeroline=False,
        ),
        font=dict(color="#aab8cf"),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displaylogo": False,
            "scrollZoom": True,
        },
    )

    st.caption(
        f"Displaying up to {graph_limit} highest-risk customer-merchant links "
        f"plus qualifying shared-device links using {layout_name}. "
        f"Configured device minimum: {device_min_customers} customers and "
        f"{device_min_transactions} transactions. Network risk is a heuristic "
        "review-priority score, not a fraud probability."
    )

    st.markdown(
        """
        <div class="disclaimer">
        Network connections represent relationships observed in synthetic
        transaction data. Shared devices, merchants, or customer links are
        potential investigation signals - not conclusive evidence of fraud,
        collusion, or wrongdoing.
        </div>
        """,
        unsafe_allow_html=True,
    )

with reports_tab:
    st.subheader("Export review-ready reports")

    report_cases = scored.nlargest(250, "risk_score").copy()
    csv_data = csv_bytes(report_cases)
    pdf_data = pdf_bytes(report_cases)

    export_left, export_right = st.columns(2)

    with export_left:
        st.download_button(
            "Download CSV · top 250",
            data=csv_data,
            file_name="fraudlens_review_queue.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with export_right:
        st.download_button(
            "Download PDF · top 35",
            data=pdf_data,
            file_name="fraudlens_investigation_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Global model explainability")
    global_explanation = _global_explanation(data, sample_size=100, seed=42)
    st.caption(
        f"{global_explanation['method']} · "
        f"{global_explanation.get('sample_rows', 0):,} reproducible sample rows"
    )
    global_importance = global_explanation.get("importance", pd.DataFrame())
    if global_importance.empty:
        st.info("Global explainability is unavailable for this model sample.")
    else:
        global_fig = px.bar(
            global_importance.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title="Global feature importance",
            labels={
                "importance": global_explanation.get("value_label", "Feature importance"),
                "feature": "Feature",
            },
            template=plotly_template,
        )
        global_fig.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(global_fig, use_container_width=True)
        st.dataframe(global_importance, hide_index=True, use_container_width=True)
    st.caption(global_explanation.get("note", ""))

    st.subheader("Model performance and validation")

    st.markdown("#### Validation threshold exploration")
    st.caption(
        "The decision threshold is selected using the chronological validation "
        "partition. This control explores validation metrics only; the final test "
        "partition remains untouched for unbiased reporting."
    )
    threshold = st.slider(
        "Explore probability threshold on validation data",
        min_value=0.01,
        max_value=0.99,
        value=float(min(0.99, max(0.01, detector.selected_threshold))),
        step=0.01,
        help="This slider evaluates the validation partition, not the final test set.",
    )
    threshold_metrics = evaluate_threshold(
        detector.y_validation,
        detector.validation_probabilities,
        threshold,
    )

    validation_cols = st.columns(4)
    validation_cols[0].metric("Validation precision", f"{threshold_metrics['precision']:.3f}")
    validation_cols[1].metric("Validation recall", f"{threshold_metrics['recall']:.3f}")
    validation_cols[2].metric("Validation F1", f"{threshold_metrics['f1_score']:.3f}")
    validation_cols[3].metric("Explored threshold", f"{threshold:.2f}")

    st.markdown("#### Final chronological test results")
    test_cols = st.columns(5)
    test_cols[0].metric("PR-AUC / Average precision", f"{detector.metrics['average_precision']:.3f}")
    test_cols[1].metric("ROC-AUC", f"{detector.metrics['roc_auc']:.3f}")
    test_cols[2].metric("Fraud precision", f"{detector.metrics['precision']:.3f}")
    test_cols[3].metric("Fraud recall", f"{detector.metrics['recall']:.3f}")
    test_cols[4].metric("Fraud F1", f"{detector.metrics['f1_score']:.3f}")
    st.caption(
        f"Chronological partitions: {detector.train_rows:,} train · "
        f"{detector.validation_rows:,} validation · {detector.test_rows:,} test. "
        f"Final threshold {detector.selected_threshold:.3f} selected on validation "
        "by maximum F1; final metrics are measured once on the later test partition."
    )

    test_threshold_metrics = evaluate_threshold(
        detector.y_test,
        detector.probabilities,
        detector.selected_threshold,
    )
    st.markdown("#### Final test confusion matrix")
    tn = test_threshold_metrics["true_negatives"]
    fp = test_threshold_metrics["false_positives"]
    fn = test_threshold_metrics["false_negatives"]
    tp = test_threshold_metrics["true_positives"]
    confusion_data = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Genuine", "Actual Fraud"],
        columns=["Predicted Genuine", "Predicted Fraud"],
    )
    fig_confusion = go.Figure(
        data=go.Heatmap(
            z=confusion_data.values,
            x=confusion_data.columns,
            y=confusion_data.index,
            text=confusion_data.values,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True,
        )
    )
    fig_confusion.update_layout(
        template=plotly_template,
        height=360,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Model prediction",
        yaxis_title="Actual label",
    )
    st.plotly_chart(fig_confusion, use_container_width=True)

    st.markdown("#### Test precision-recall curve")
    precision_values, recall_values, _ = precision_recall_curve(
        detector.y_test, detector.probabilities
    )
    fig_pr = px.area(
        x=recall_values,
        y=precision_values,
        labels={"x": "Recall", "y": "Precision"},
        title=f"Precision-recall curve · Average precision {detector.metrics['average_precision']:.3f}",
    )
    fig_pr.update_layout(template=plotly_template, height=360)
    st.plotly_chart(fig_pr, use_container_width=True)

    st.markdown("#### Evaluation details")
    metric_data = pd.DataFrame([
        {"Metric": name.replace("_", " ").title(), "Measured value": value}
        for name, value in detector.metrics.items()
    ])
    st.dataframe(metric_data, hide_index=True, use_container_width=True)
    st.download_button(
        "Download reproducible evaluation JSON",
        data=evaluation_json_bytes(
            detector,
            dataset_rows=len(data),
            dataset_fingerprint=dataset_fingerprint,
        ),
        file_name="fraudlens_model_evaluation.json",
        mime="application/json",
        use_container_width=True,
    )
    st.caption(f"Latest evaluation metadata is also saved locally at `{evaluation_artifact_path}`.")

    st.info(
        "Precision measures how many flagged transactions are labelled fraud; "
        "higher precision can reduce unnecessary analyst reviews. Recall measures "
        "how many labelled fraud transactions are caught; higher recall can reduce "
        "missed cases. The appropriate operating point depends on review capacity "
        "and the relative cost of false positives and false negatives."
    )

    st.caption(
        "All results are calculated against synthetic demonstration labels. "
        "They are not production performance claims or evidence of real-world "
        "fraud detection accuracy."
    )
