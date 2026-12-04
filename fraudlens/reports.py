"""CSV, model evaluation and investigation PDF report generation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from io import BytesIO

import numpy as np
import pandas as pd


def csv_bytes(transactions: pd.DataFrame) -> bytes:
    """Export transaction records without synthetic ground-truth labels."""
    export = transactions.drop(
        columns=["synthetic_label", "synthetic_scenario"], errors="ignore"
    )
    return export.to_csv(index=False).encode("utf-8-sig")


def evaluation_json_bytes(
    detector,
    *,
    dataset_rows: int | None = None,
    dataset_fingerprint: str | None = None,
) -> bytes:
    """Serialize reproducible evaluation metadata and held-out metrics."""
    payload = {
        "project": "FraudLens",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_design": "Chronological train / validation / test",
        "threshold_selection": {
            "metric": detector.threshold_selection_metric,
            "selected_threshold": float(detector.selected_threshold),
            "selection_partition": "validation",
        },
        "partitions": {
            "train_rows": int(detector.train_rows),
            "validation_rows": int(detector.validation_rows),
            "test_rows": int(detector.test_rows),
            "dataset_rows": int(dataset_rows) if dataset_rows is not None else None,
        },
        "features": list(detector.feature_names),
        "model": {
            "class": type(detector.model).__name__,
            "parameters": {
                key: value if isinstance(value, (str, int, float, bool, type(None))) else str(value)
                for key, value in detector.model.get_params().items()
            },
        },
        "test_metrics": {
            key: float(value) if isinstance(value, (np.floating, float, np.integer, int)) else value
            for key, value in detector.metrics.items()
        },
        "dataset_fingerprint_sha256": dataset_fingerprint,
        "data_notice": (
            "Metrics are measured against synthetic demonstration labels. "
            "They are not evidence of real-world fraud detection performance."
        ),
    }
    return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")



def save_evaluation_json(
    detector,
    path: str = "reports/model_evaluation.json",
    *,
    dataset_rows: int | None = None,
    dataset_fingerprint: str | None = None,
) -> str:
    """Persist the latest reproducible evaluation summary as UTF-8 JSON."""
    from pathlib import Path

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(evaluation_json_bytes(
        detector,
        dataset_rows=dataset_rows,
        dataset_fingerprint=dataset_fingerprint,
    ))
    return str(destination)


def pdf_bytes(
    transactions: pd.DataFrame,
    title: str = "FraudLens Investigation Report",
) -> bytes:
    """Generate a landscape PDF containing the highest-risk transaction rows."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as error:
        raise RuntimeError("PDF export requires reportlab. Install the project requirements.") from error

    output = BytesIO()
    document = SimpleDocTemplate(output, pagesize=landscape(A4), title=title)
    styles = getSampleStyleSheet()
    rows = [["Transaction", "Date (UTC)", "Customer", "Merchant", "Amount", "Risk", "Risk band"]]
    safe_rows = transactions.drop(
        columns=["synthetic_label", "synthetic_scenario"], errors="ignore"
    ).head(35)
    for item in safe_rows.itertuples(index=False):
        rows.append([
            str(getattr(item, "transaction_id", "")),
            str(getattr(item, "timestamp", ""))[:16],
            str(getattr(item, "customer_id", "")),
            str(getattr(item, "merchant_id", "")),
            f"{getattr(item, 'currency', '')} {float(getattr(item, 'amount', 0)):,.2f}",
            f"{float(getattr(item, 'risk_score', 0)):.1f}",
            str(getattr(item, "risk_band", "")),
        ])
    table = Table(rows, repeatRows=1, colWidths=[95, 105, 78, 78, 85, 52, 70])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#13223b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d4dce8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    document.build([
        Paragraph(title, styles["Title"]),
        Paragraph(
            "Synthetic data • Risk scores are screening signals, not confirmed fraud findings.",
            styles["BodyText"],
        ),
        Spacer(1, 14),
        table,
    ])
    return output.getvalue()


def _safe_float(value, default: float = 0.0) -> float:
    """Convert optional scalar values without failing on None/NaN/pandas.NA."""
    try:
        if value is None or pd.isna(value):
            return default
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def investigation_pdf_bytes(
    summary: str,
    title: str = "FraudLens Investigation Evidence Report",
    *,
    transaction: pd.Series | dict | None = None,
    explanation: dict | None = None,
    network_evidence: list[str] | None = None,
    investigation_id: str | None = None,
    analyst_notes: str | None = None,
    analyst_conclusion: str | None = None,
    generated_at: datetime | None = None,
) -> bytes:
    """Generate one case-specific PDF; legacy (summary, title) calls remain valid."""
    try:
        from xml.sax.saxutils import escape
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
        )
    except ImportError as error:
        raise RuntimeError("PDF export requires reportlab. Install the project requirements.") from error

    record = transaction if transaction is not None else {}
    get_value = record.get if hasattr(record, "get") else lambda key, default=None: default
    generated_at = generated_at or datetime.now(timezone.utc)
    if generated_at.tzinfo is None:
        generated_at = generated_at.replace(tzinfo=timezone.utc)
    report_id = investigation_id or str(get_value("transaction_id", "Not assigned"))

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=18 * mm, title=title, author="FraudLens",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FraudLensTitle", parent=styles["Title"], fontSize=20, leading=24,
        textColor=colors.HexColor("#13223b"), alignment=TA_CENTER, spaceAfter=5,
    )
    subtitle_style = ParagraphStyle(
        "FraudLensSubtitle", parent=styles["Normal"], fontSize=8,
        textColor=colors.HexColor("#64748b"), alignment=TA_CENTER, spaceAfter=12,
    )
    heading_style = ParagraphStyle(
        "FraudLensHeading", parent=styles["Heading2"], fontSize=10, leading=13,
        textColor=colors.HexColor("#174a70"), spaceBefore=10, spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "FraudLensBody", parent=styles["BodyText"], fontSize=8.5,
        leading=12, textColor=colors.HexColor("#263449"), spaceAfter=4,
    )
    small_style = ParagraphStyle(
        "FraudLensSmall", parent=body_style, fontSize=7.5, leading=10,
    )

    story = [
        Paragraph("FRAUDLENS", title_style),
        Paragraph(escape(title.upper()), subtitle_style),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#56a6c9")),
        Spacer(1, 9),
        Paragraph(
            f"<b>Investigation ID:</b> {escape(str(report_id))} "
            f"&nbsp;&nbsp; <b>Generated (UTC):</b> "
            f"{escape(generated_at.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'))}",
            body_style,
        ),
    ]

    if transaction is not None:
        story.append(Paragraph("TRANSACTION AND RISK DETAILS", heading_style))
        amount = get_value("amount", None)
        try:
            amount_text = (
                f"{get_value('currency', '')} {_safe_float(amount):,.2f}"
                if amount is not None and not pd.isna(amount)
                else "Not available"
            )
        except (TypeError, ValueError):
            amount_text = "Not available"
        model_score = get_value("model_score", None)
        details = [
            ["Transaction ID", str(get_value("transaction_id", "Unknown")),
             "Customer ID", str(get_value("customer_id", "Unknown"))],
            ["Merchant ID", str(get_value("merchant_id", "Unknown")),
             "Device ID", str(get_value("device_id", "Not available"))],
            ["Timestamp", str(get_value("timestamp", "Not available")),
             "Amount", amount_text],
            ["Risk band", str(get_value("risk_band", "Unknown")),
             "Combined risk score", f"{_safe_float(get_value('risk_score', 0)):.1f}/100"],
            ["Model fraud probability", f"{_safe_float(model_score):.1f}%" if model_score is not None and not pd.isna(model_score) else "Not available",
             "Rule score", f"{_safe_float(get_value('rule_score', 0)):.1f}/100"],
        ]
        detail_table = Table(details, colWidths=[32 * mm, 54 * mm, 32 * mm, 54 * mm])
        detail_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef3f8")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef3f8")),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#263449")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d4dce8")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(detail_table)

    if explanation:
        story.append(Paragraph("MODEL EXPLAINABILITY", heading_style))
        story.append(Paragraph(
            f"<b>Method:</b> {escape(str(explanation.get('method', 'Not available')))}",
            body_style,
        ))
        contributions = explanation.get("contributions", [])
        if contributions:
            contrib_rows = [["Feature", "Observed value", "Contribution / importance"]]
            for item in contributions:
                contrib_rows.append([
                    escape(str(item.get("feature", "Unknown"))),
                    escape(str(item.get("observed_value", "Not available"))),
                    f"{float(item.get('impact', 0)):+.5f}",
                ])
            contrib_table = Table(contrib_rows, colWidths=[70 * mm, 45 * mm, 55 * mm], repeatRows=1)
            contrib_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#13223b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d4dce8")),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(contrib_table)
        if explanation.get("note"):
            story.append(Paragraph(escape(str(explanation["note"])), small_style))

    story.append(Paragraph("INVESTIGATION EVIDENCE SUMMARY", heading_style))
    heading_names = {
        "RISK ASSESSMENT", "OBSERVED EVIDENCE",
        "TOP MODEL EXPLANATION FEATURES", "RECOMMENDED ANALYST ACTIONS",
    }
    for raw_line in summary.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 3))
        elif line in heading_names:
            story.append(Paragraph(escape(line), heading_style))
        elif line.startswith("- "):
            story.append(Paragraph(escape(line[2:]), body_style, bulletText="•"))
        elif line.startswith("INVESTIGATION EVIDENCE SUMMARY"):
            continue
        else:
            story.append(Paragraph(escape(line), body_style))

    story.append(Paragraph("NETWORK RELATIONSHIP EVIDENCE", heading_style))
    if network_evidence:
        for evidence in network_evidence:
            story.append(Paragraph(escape(str(evidence)), body_style))
    else:
        story.append(Paragraph(
            "No qualifying network relationship evidence was supplied for this case.",
            body_style,
        ))

    if analyst_notes:
        story.append(Paragraph("ANALYST NOTES", heading_style))
        story.append(Paragraph(escape(str(analyst_notes)), body_style))
    if analyst_conclusion:
        story.append(Paragraph("ANALYST CONCLUSION", heading_style))
        story.append(Paragraph(escape(str(analyst_conclusion)), body_style))

    story.extend([
        Spacer(1, 10),
        Paragraph(
            "<b>Important:</b> FraudLens uses synthetic demonstration data. "
            "Automated scores, SHAP explanations and network links are screening "
            "signals only; they do not establish confirmed fraud or wrongdoing.",
            small_style,
        ),
    ])

    def add_page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(18 * mm, 10 * mm, "FraudLens | Synthetic-data investigation report")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    return output.getvalue()
