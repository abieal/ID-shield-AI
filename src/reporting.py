"""Downloadable report generators (PDF, CSV, JSON) for ID Shield.

All persistent/exported audit files apply PII minimization by default so
sensitive identity numbers and names are not unnecessarily exposed.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.models import VerificationResult
from src.security import mask_id_number, mask_name


def _verdict_color(verdict: str) -> colors.Color:
    return {
        "GENUINE": colors.HexColor("#0F7A4D"),
        "SUSPICIOUS": colors.HexColor("#B76E00"),
        "FAKE": colors.HexColor("#B42318"),
    }.get(verdict, colors.HexColor("#344054"))


def generate_json_report(result: VerificationResult, masked: bool = True) -> bytes:
    """Serialize a verification result to pretty-printed UTF-8 JSON bytes."""
    payload = result.to_masked_dict() if masked else result.model_dump()
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def generate_history_csv(scans: list[dict[str, Any]]) -> bytes:
    """Export masked scan history rows as downloadable CSV bytes."""
    fieldnames = [
        "scan_id",
        "created_at",
        "source",
        "verdict",
        "confidence_label",
        "risk_score",
        "db_match_status",
        "forensic_score",
        "gemini_status",
        "extracted_id_masked",
        "extracted_name_masked",
        "extracted_department",
        "extracted_institution",
        "summary_reason",
        "recommended_action",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in scans:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def generate_pdf_report(result: VerificationResult, mask_pii: bool = True) -> bytes:
    """Generate a structured, executive-ready PDF verification report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title=f"ID Shield Report - {result.scan_id}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "IDSTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0F2942"), spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "IDSSub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475467"), spaceAfter=12
    )
    h2_style = ParagraphStyle(
        "IDSH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#102A43"), spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle("IDSBody", parent=styles["Normal"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1F2933"))
    small_style = ParagraphStyle("IDSSmall", parent=styles["Normal"], fontSize=8, leading=11, textColor=colors.HexColor("#52606D"))

    story: list[Any] = []

    # Header
    story.append(Paragraph("ID Shield — Verification Report", title_style))
    story.append(
        Paragraph(
            f"Scan ID: <b>{result.scan_id}</b> &nbsp;|&nbsp; Timestamp: {result.timestamp} &nbsp;|&nbsp; "
            f"Source: {result.source.upper()} &nbsp;|&nbsp; SHA-256: {result.image_sha256[:16]}...",
            subtitle_style,
        )
    )

    # Verdict Banner Table
    v_color = _verdict_color(result.verdict)
    banner = Table(
        [
            [
                Paragraph(
                    f"<font color='white' size='14'><b>VERDICT: {result.verdict}</b></font><br/>"
                    f"<font color='#F2F4F7' size='9'>Risk Score: {result.risk_score:.1f}/100 &nbsp;|&nbsp; "
                    f"Confidence: {result.confidence_label}</font>",
                    body_style,
                )
            ]
        ],
        colWidths=[doc.width],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), v_color),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("ROUNDEDCORNERS", [6, 6, 6, 6]),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 8))

    story.append(Paragraph(f"<b>Summary Reason:</b> {result.summary_reason}", body_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"<b>Recommended Action:</b> {result.recommended_action}", body_style))

    # Extracted Information Table
    story.append(Paragraph("Extracted Identity Summary" + (" (Masked)" if mask_pii else ""), h2_style))
    ext_id = mask_id_number(result.extracted.id_number) if mask_pii else result.extracted.id_number
    ext_name = mask_name(result.extracted.name) if mask_pii else result.extracted.name
    info_rows = [
        ["Field", "Extracted Value", "Registry Status"],
        ["ID Number", ext_id or "Not extracted", result.identity_match.status.replace("_", " ").upper()],
        ["Full Name", ext_name or "Not extracted", result.identity_match.registered_status or "—"],
        ["Department", result.extracted.department or "Not extracted", "—"],
        ["Institution", result.extracted.institution or "Not extracted", "—"],
        ["Role / Program", result.extracted.program_role or "Not extracted", "—"],
        ["Valid Until", result.extracted.valid_until or "Not extracted", result.identity_match.valid_until or "—"],
        ["OCR Avg Confidence", f"{result.extracted.avg_confidence:.0%}", f"Engine: {result.extracted.engine}"],
    ]
    t_info = Table(info_rows, colWidths=[4.2 * cm, 7.6 * cm, doc.width - 11.8 * cm])
    t_info.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102A43")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D5DD")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_info)

    # OpenCV Forensic Indicators
    story.append(Paragraph("OpenCV Tampering Indicators (Not Standalone Proof)", h2_style))
    f_rows = [["Check", "Score", "Triggered", "Observation"]]
    for ind in result.forensics.indicators:
        f_rows.append(
            [
                ind.name,
                f"{ind.score:.1f}",
                "YES" if ind.triggered else "No",
                Paragraph(ind.summary, small_style),
            ]
        )
    t_for = Table(f_rows, colWidths=[4.4 * cm, 1.5 * cm, 2.0 * cm, doc.width - 7.9 * cm])
    t_for.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D3E5E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D5DD")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_for)
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<i>{result.forensics.disclaimer}</i>", small_style))

    # Gemini Vision & Findings
    story.append(Paragraph("Gemini Vision Inspection", h2_style))
    g_status = result.gemini.status.upper()
    g_score = f"{result.gemini.visual_risk_score:.1f}/100" if result.gemini.visual_risk_score is not None else "N/A"
    story.append(
        Paragraph(
            f"<b>Status:</b> {g_status} &nbsp;|&nbsp; <b>Model:</b> {result.gemini.model_used or '—'} &nbsp;|&nbsp; "
            f"<b>Visual Risk Score:</b> {g_score}<br/>{result.gemini.summary}",
            body_style,
        )
    )
    story.append(Paragraph(f"<i>{result.gemini.disclaimer}</i>", small_style))

    # Explainable Findings
    story.append(Paragraph("Explainable Findings Breakdown", h2_style))
    for f in result.findings:
        story.append(
            Paragraph(
                f"• <b>[{f.evidence_kind.upper()}] {f.title}</b> ({f.category}, impact +{f.score_impact:.1f}): {f.detail}",
                small_style,
            )
        )
        story.append(Spacer(1, 2))

    # Limitations
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Limitations & Security Notice</b>", body_style))
    for lim in result.limitations:
        story.append(Paragraph(f"- {lim}", small_style))

    doc.build(story)
    return buf.getvalue()
