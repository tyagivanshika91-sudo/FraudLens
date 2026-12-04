"""CSV and PDF report generation for analyst review."""

from __future__ import annotations

from io import BytesIO

import pandas as pd


def csv_bytes(transactions: pd.DataFrame) -> bytes:
    export = transactions.drop(columns=["synthetic_label"], errors="ignore")
    return export.to_csv(index=False).encode("utf-8")


def pdf_bytes(transactions: pd.DataFrame, title: str = "FraudLens Investigation Report") -> bytes:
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
    for item in transactions.head(35).itertuples(index=False):
        rows.append(
            [
                str(item.transaction_id),
                str(item.timestamp)[:16],
                str(item.customer_id),
                str(item.merchant_id),
                f"{item.currency} {item.amount:,.2f}",
                f"{item.risk_score:.1f}",
                str(item.risk_band),
            ]
        )
    table = Table(rows, repeatRows=1, colWidths=[95, 105, 78, 78, 85, 52, 70])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#13223b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d4dce8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    document.build(
        [
            Paragraph(title, styles["Title"]),
            Paragraph(
                "Synthetic data • Risk scores are screening signals, not confirmed fraud findings.",
                styles["BodyText"],
            ),
            Spacer(1, 14),
            table,
        ]
    )
    return output.getvalue()

def investigation_pdf_bytes(
    transaction: pd.Series,
    summary: str,
    source: str = "Local evidence summary",
) -> bytes:
    """Generate a formatted PDF for one transaction investigation."""

    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            HRFlowable,
        )
        from xml.sax.saxutils import escape
    except ImportError as error:
        raise RuntimeError(
            "PDF export requires reportlab. Install project requirements."
        ) from error

    output = BytesIO()

    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="FraudLens Transaction Investigation",
        author="FraudLens",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "InvestigationTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#13223b"),
        alignment=TA_CENTER,
        spaceAfter=8,
    )

    subtitle_style = ParagraphStyle(
        "InvestigationSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#64748b"),
        alignment=TA_CENTER,
        spaceAfter=15,
    )

    heading_style = ParagraphStyle(
        "InvestigationHeading",
        parent=styles["Heading2"],
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#174a70"),
        spaceBefore=12,
        spaceAfter=6,
    )

    body_style = ParagraphStyle(
        "InvestigationBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        textColor=colors.HexColor("#263449"),
        spaceAfter=5,
    )

    story = [
        Paragraph("FRAUDLENS", title_style),
        Paragraph("TRANSACTION INVESTIGATION REPORT", subtitle_style),
        HRFlowable(
            width="100%",
            thickness=1,
            color=colors.HexColor("#56a6c9"),
        ),
        Spacer(1, 12),
    ]

    transaction_id = escape(
        str(transaction.get("transaction_id", "Unknown"))
    )
    customer_id = escape(
        str(transaction.get("customer_id", "Unknown"))
    )
    merchant_id = escape(
        str(transaction.get("merchant_id", "Unknown"))
    )
    risk_band = escape(
        str(transaction.get("risk_band", "Unknown"))
    )

    try:
        risk_score = float(transaction.get("risk_score", 0))
    except (TypeError, ValueError):
        risk_score = 0.0

    story.append(Paragraph("TRANSACTION DETAILS", heading_style))

    details = [
        f"<b>Transaction ID:</b> {transaction_id}",
        f"<b>Customer ID:</b> {customer_id}",
        f"<b>Merchant ID:</b> {merchant_id}",
        f"<b>Risk band:</b> {risk_band}",
        f"<b>Combined risk score:</b> {risk_score:.1f}/100",
        f"<b>Report source:</b> {escape(source)}",
    ]

    for detail in details:
        story.append(Paragraph(detail, body_style))

    story.append(Spacer(1, 8))
    story.append(Paragraph("INVESTIGATION EVIDENCE", heading_style))

    heading_names = {
        "RISK ASSESSMENT",
        "OBSERVED EVIDENCE",
        "TOP MODEL EXPLANATION FEATURES",
        "RECOMMENDED ANALYST ACTIONS",
    }

    for raw_line in summary.splitlines():
        line = raw_line.strip()

        if not line:
            story.append(Spacer(1, 4))
            continue

        safe_line = escape(line)

        if line in heading_names:
            story.append(Paragraph(safe_line, heading_style))
        elif line.startswith("- "):
            story.append(
                Paragraph(
                    f"&bull; {escape(line[2:])}",
                    body_style,
                )
            )
        elif line.startswith("IMPORTANT:"):
            story.append(Spacer(1, 8))
            story.append(
                Paragraph(
                    f"<b>{safe_line}</b>",
                    body_style,
                )
            )
        elif line.startswith("INVESTIGATION EVIDENCE SUMMARY"):
            continue
        else:
            story.append(Paragraph(safe_line, body_style))

    def add_page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(
            20 * mm,
            10 * mm,
            "FraudLens | Synthetic-data investigation report",
        )
        canvas.drawRightString(
            A4[0] - 20 * mm,
            10 * mm,
            f"Page {doc.page}",
        )
        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number,
    )

    return output.getvalue()
def investigation_pdf_bytes(
    summary: str,
    title: str = "FraudLens Investigation Evidence Report",
) -> bytes:
    """Create a formatted PDF for one investigation case."""

    try:
        from xml.sax.saxutils import escape

        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Paragraph,
            SimpleDocTemplate,
            Spacer,
        )
    except ImportError as error:
        raise RuntimeError(
            "PDF export requires reportlab. Install the project requirements."
        ) from error

    output = BytesIO()

    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=title,
    )

    styles = getSampleStyleSheet()

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#13223b"),
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        spaceAfter=5,
    )

    bullet_style = ParagraphStyle(
        "ReportBullet",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=4,
    )

    story = [
        Paragraph(escape(title), styles["Title"]),
        Spacer(1, 8),
        Paragraph(
            "Confidential analyst review document",
            styles["Italic"],
        ),
        Spacer(1, 14),
    ]

    for raw_line in summary.splitlines():
        line = raw_line.strip()

        if not line:
            story.append(Spacer(1, 4))
            continue

        if line.isupper() and len(line) < 65:
            story.append(
                Paragraph(escape(line), heading_style)
            )
        elif line.startswith("- "):
            story.append(
                Paragraph(
                    escape(line[2:]),
                    bullet_style,
                    bulletText="•",
                )
            )
        else:
            story.append(
                Paragraph(escape(line), body_style)
            )

    story.extend(
        [
            Spacer(1, 14),
            Paragraph(
                "<b>Important:</b> Automated risk indicators are "
                "screening signals. They do not establish confirmed fraud.",
                body_style,
            ),
        ]
    )

    document.build(story)

    return output.getvalue()