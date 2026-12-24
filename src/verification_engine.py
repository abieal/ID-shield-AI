"""Multi-signal identity verification engine and explainable risk fusion.

Key safety & truthfulness guarantees:
1. Authoritative SQLite registry checks carry primary weight.
2. OpenCV outputs are explicitly treated as *indicators*, never standalone proof.
3. Gemini Vision observations are strictly capped and can NEVER alone classify an ID as FAKE.
4. Blurry, low-confidence, or incomplete scans produce SUSPICIOUS (Inconclusive), not false FAKEs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal, Optional

from PIL import Image

import config
from src.database import get_identity_by_number, list_identities, record_scan
from src.forensics import ForensicOutput, analyze_image_forensics
from src.gemini_inspector import inspect_id_with_gemini
from src.models import (
    ConfidenceLabel,
    ExtractedIDData,
    FieldComparison,
    Finding,
    GeminiInspectionResult,
    IdentityMatchResult,
    VerificationResult,
    VerdictType,
)
from src.ocr_engine import extract_id_fields


@dataclass
class PipelineBundle:
    """Verification result paired with generated forensic overlay PNGs."""

    result: VerificationResult
    forensic_output: ForensicOutput


def _text_similarity(a: Optional[str], b: Optional[str]) -> float:
    if not a or not b:
        return 0.0
    ca = " ".join(a.lower().strip().split())
    cb = " ".join(b.lower().strip().split())
    if ca == cb:
        return 1.0
    return round(SequenceMatcher(None, ca, cb).ratio(), 3)


def _is_date_expired(valid_until: Optional[str]) -> bool:
    if not valid_until:
        return False
    raw = valid_until.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%Y", "%m-%Y"):
        try:
            parsed = datetime.strptime(raw, fmt).date()
            if fmt in {"%m/%Y", "%m-%Y"}:
                # End of month heuristic: compare year/month
                today = date.today()
                return (parsed.year, parsed.month) < (today.year, today.month)
            return parsed < date.today()
        except ValueError:
            continue
    return False


def _known_institutions(db_path: Optional[Path] = None) -> set[str]:
    rows = list_identities(masked=False, db_path=db_path)
    return {r["institution"].strip().lower() for r in rows if r.get("institution")}


def match_identity_against_db(
    extracted: ExtractedIDData,
    db_path: Optional[Path] = None,
) -> IdentityMatchResult:
    """Verify extracted OCR fields against the authoritative SQLite registry."""
    if not extracted.id_number:
        return IdentityMatchResult(
            status="no_id_extracted",
            summary="No ID number could be reliably extracted from the image for registry lookup.",
            is_authoritative_failure=False,
        )

    record = get_identity_by_number(extracted.id_number, db_path=db_path)
    if record is None:
        # Look for near-match IDs (helps catch 1-2 char OCR errors)
        all_rows = list_identities(masked=False, db_path=db_path)
        candidates = []
        for row in all_rows:
            sim = _text_similarity(extracted.id_number, row["id_number"])
            if sim >= 0.72:
                candidates.append((sim, row["id_number"]))
        candidates.sort(reverse=True)
        cand_ids = [cid for _, cid in candidates[:3]]

        return IdentityMatchResult(
            status="not_found",
            candidate_ids=cand_ids,
            summary=(
                f"ID number '{extracted.id_number}' was not found in the registered identity database."
                + (
                    f" Close registered ID(s) detected: {', '.join(cand_ids)} (possible OCR misread or alteration)."
                    if cand_ids
                    else ""
                )
            ),
            is_authoritative_failure=False,  # refined by fusion logic based on OCR quality & institution
        )

    # Compare individual fields against registered record
    comparisons: list[FieldComparison] = []
    field_map = [
        ("id_number", extracted.id_number, record["id_number"], 0.90),
        ("name", extracted.name, record["full_name"], 0.82),
        ("department", extracted.department, record["department"], 0.80),
        ("institution", extracted.institution, record["institution"], 0.75),
        ("valid_until", extracted.valid_until, record.get("valid_until"), 0.90),
    ]

    weighted_sims = []
    weights = {"id_number": 0.30, "name": 0.32, "department": 0.16, "institution": 0.14, "valid_until": 0.08}
    mismatched_critical = []

    for fname, ext_val, reg_val, thresh in field_map:
        if not reg_val:
            continue
        if not ext_val:
            comparisons.append(
                FieldComparison(
                    field_name=fname,
                    extracted_value=None,
                    registered_value=reg_val,
                    similarity=0.0,
                    status="missing",
                )
            )
            continue

        sim = _text_similarity(ext_val, reg_val)
        if sim >= thresh:
            st = "match"
        elif sim >= 0.58:
            st = "partial"
        else:
            st = "mismatch"
            if fname in {"name", "department", "institution"}:
                mismatched_critical.append(fname)

        comparisons.append(
            FieldComparison(
                field_name=fname,
                extracted_value=ext_val,
                registered_value=reg_val,
                similarity=sim,
                status=st,
            )
        )
        weighted_sims.append((weights[fname], sim))

    overall_sim = (
        round(sum(w * s for w, s in weighted_sims) / sum(w for w, _ in weighted_sims), 3)
        if weighted_sims
        else 0.0
    )

    reg_status = record["status"]
    if reg_status == "revoked":
        return IdentityMatchResult(
            status="revoked",
            matched_id_number=record["id_number"],
            registered_status=reg_status,
            valid_until=record.get("valid_until"),
            overall_similarity=overall_sim,
            field_comparisons=comparisons,
            is_authoritative_failure=True,
            summary="Registry status is REVOKED. This ID card is no longer authorized for access.",
        )

    if reg_status == "suspended":
        return IdentityMatchResult(
            status="suspended",
            matched_id_number=record["id_number"],
            registered_status=reg_status,
            valid_until=record.get("valid_until"),
            overall_similarity=overall_sim,
            field_comparisons=comparisons,
            is_authoritative_failure=True,
            summary="Registry status is SUSPENDED. Access must be denied pending administrative review.",
        )

    if mismatched_critical:
        return IdentityMatchResult(
            status="partial_mismatch",
            matched_id_number=record["id_number"],
            registered_status=reg_status,
            valid_until=record.get("valid_until"),
            overall_similarity=overall_sim,
            field_comparisons=comparisons,
            is_authoritative_failure=True,
            summary=(
                "ID number matched the registry, but critical card field(s) disagree with the official record: "
                + ", ".join(mismatched_critical)
                + "."
            ),
        )

    if reg_status == "expired" or _is_date_expired(record.get("valid_until")):
        return IdentityMatchResult(
            status="expired",
            matched_id_number=record["id_number"],
            registered_status="expired",
            valid_until=record.get("valid_until"),
            overall_similarity=overall_sim,
            field_comparisons=comparisons,
            is_authoritative_failure=False,
            summary=f"Identity matched registry, but the credential expired ({record.get('valid_until') or 'expired status'}).",
        )

    return IdentityMatchResult(
        status="matched",
        matched_id_number=record["id_number"],
        registered_status=reg_status,
        valid_until=record.get("valid_until"),
        overall_similarity=overall_sim,
        field_comparisons=comparisons,
        is_authoritative_failure=False,
        summary="Extracted ID fields match an active record in the registered identity database.",
    )


def fuse_verification_signals(
    extracted: ExtractedIDData,
    identity_match: IdentityMatchResult,
    forensics: ForensicOutput,
    gemini: GeminiInspectionResult,
    db_path: Optional[Path] = None,
) -> tuple[VerdictType, ConfidenceLabel, float, str, str, list[Finding], list[str]]:
    """Combine OCR, SQLite match, OpenCV indicators, and Gemini notes with safety guardrails."""
    findings: list[Finding] = []
    limitations: list[str] = []
    risk_score = 0.0

    ocr_low_conf = extracted.avg_confidence < 0.65
    poor_quality = not forensics.report.image_quality_ok
    f_score = forensics.report.overall_indicator_score
    triggered_forensic = [ind for ind in forensics.report.indicators if ind.triggered and ind.key != "quality"]

    # Track authoritative / strong evidence vs probabilistic indicators
    strong_fake_basis = False
    inconclusive_reasons: list[str] = []

    if poor_quality:
        inconclusive_reasons.append("image quality is degraded (blur/exposure/contrast)")
        limitations.append("Suboptimal image quality reduces OCR and forensic reliability.")
        findings.append(
            Finding(
                category="Image Quality",
                title="Capture quality warning",
                detail=next(i.summary for i in forensics.report.indicators if i.key == "quality"),
                severity="medium",
                evidence_kind="inconclusive",
                score_impact=12.0,
            )
        )
        risk_score += 12.0

    if ocr_low_conf:
        inconclusive_reasons.append(f"OCR confidence is low ({extracted.avg_confidence:.0%})")
        limitations.append("Low OCR confidence may cause field extraction errors or missed registry matches.")

    # 1. Authoritative Registry Signal
    m_status = identity_match.status
    if m_status == "revoked":
        risk_score += 82.0
        strong_fake_basis = True
        findings.append(
            Finding(
                category="Identity Registry",
                title="ID is REVOKED in official database",
                detail=identity_match.summary,
                severity="high",
                evidence_kind="authoritative",
                score_impact=82.0,
            )
        )
    elif m_status == "suspended":
        risk_score += 75.0
        strong_fake_basis = True
        findings.append(
            Finding(
                category="Identity Registry",
                title="ID is SUSPENDED in official database",
                detail=identity_match.summary,
                severity="high",
                evidence_kind="authoritative",
                score_impact=75.0,
            )
        )
    elif m_status == "partial_mismatch":
        impact = 60.0 if not ocr_low_conf else 34.0
        risk_score += impact
        if not ocr_low_conf and not poor_quality:
            strong_fake_basis = True
        findings.append(
            Finding(
                category="Identity Registry",
                title="Registered field mismatch detected",
                detail=identity_match.summary,
                severity="high" if not ocr_low_conf else "medium",
                evidence_kind="authoritative" if not ocr_low_conf else "inconclusive",
                score_impact=impact,
            )
        )
    elif m_status == "expired":
        risk_score += 36.0
        findings.append(
            Finding(
                category="Identity Registry",
                title="Credential expired",
                detail=identity_match.summary,
                severity="medium",
                evidence_kind="authoritative",
                score_impact=36.0,
            )
        )
    elif m_status == "not_found":
        known_insts = _known_institutions(db_path)
        ext_inst = (extracted.institution or "").strip().lower()
        unknown_inst = bool(
            ext_inst
            and known_insts
            and max(_text_similarity(ext_inst, ki) for ki in known_insts) < 0.65
        )
        high_ocr = extracted.avg_confidence >= 0.78 and not poor_quality
        if high_ocr and (unknown_inst or f_score >= 40.0 or len(triggered_forensic) >= 2):
            impact = 74.0
            strong_fake_basis = True
            detail_msg = identity_match.summary + (
                " The institution printed on the card also does not match registered campus records."
                if unknown_inst
                else " Multiple forensic anomaly indicators were also observed."
            )
            sev = "high"
            ek = "authoritative"
        elif high_ocr and not identity_match.candidate_ids:
            impact = 50.0
            detail_msg = identity_match.summary + " Verify manually whether this is a newly issued/guest card or unauthorized document."
            sev = "medium"
            ek = "authoritative"
        else:
            impact = 32.0
            inconclusive_reasons.append("unmatched ID may be due to OCR read error or low image quality")
            detail_msg = identity_match.summary
            sev = "medium"
            ek = "inconclusive"

        risk_score += impact
        findings.append(
            Finding(
                category="Identity Registry",
                title="ID number not found in registry",
                detail=detail_msg,
                severity=sev,
                evidence_kind=ek,
                score_impact=impact,
            )
        )
    elif m_status == "no_id_extracted":
        risk_score += 34.0
        inconclusive_reasons.append("no ID number extracted for registry lookup")
        findings.append(
            Finding(
                category="OCR Extraction",
                title="Unable to extract ID number",
                detail=identity_match.summary,
                severity="medium",
                evidence_kind="inconclusive",
                score_impact=34.0,
            )
        )
    elif m_status == "matched":
        findings.append(
            Finding(
                category="Identity Registry",
                title="Active record verified in SQLite registry",
                detail=identity_match.summary,
                severity="info",
                evidence_kind="authoritative",
                score_impact=0.0,
            )
        )

    # 2. OpenCV Forensic Indicators (capped contribution when DB matches!)
    if triggered_forensic:
        # Forensics weight is modest on its own; stronger when paired with DB mismatch
        if m_status == "partial_mismatch" and not ocr_low_conf and not poor_quality:
            f_contrib = min(34.0, max(16.0, f_score * 0.65))
        else:
            cap = 40.0 if m_status == "matched" else 34.0
            f_contrib = min(cap, f_score * 0.48)
        risk_score += f_contrib
        for ind in triggered_forensic:
            findings.append(
                Finding(
                    category="Image Forensics",
                    title=f"{ind.name} (Indicator)",
                    detail=f"{ind.summary} Caveat: {ind.caveat}",
                    severity=ind.severity,
                    evidence_kind="indicator",
                    score_impact=round(f_contrib / max(len(triggered_forensic), 1), 1),
                )
            )
    else:
        findings.append(
            Finding(
                category="Image Forensics",
                title="No elevated tampering indicators",
                detail="ELA, noise residual, rectangular seam, and copy-move checks stayed below alert thresholds.",
                severity="info",
                evidence_kind="indicator",
                score_impact=0.0,
            )
        )

    # 3. Gemini Vision Observations (STRICTLY CAPPED — never alone triggers FAKE!)
    if gemini.status == "completed" and gemini.visual_risk_score is not None:
        g_contrib = min(22.0, gemini.visual_risk_score * 0.24)
        risk_score += g_contrib
        if gemini.visual_risk_score >= 45.0 or gemini.concerns:
            findings.append(
                Finding(
                    category="Gemini Vision",
                    title="AI visual observation notes",
                    detail=f"{gemini.summary} (AI visual score: {gemini.visual_risk_score:.0f}/100 — probabilistic cue only, not proof.)",
                    severity="medium" if gemini.visual_risk_score >= 55 else "low",
                    evidence_kind="ai_observation",
                    score_impact=round(g_contrib, 1),
                )
            )
        else:
            findings.append(
                Finding(
                    category="Gemini Vision",
                    title="AI visual check found no major inconsistencies",
                    detail=gemini.summary,
                    severity="info",
                    evidence_kind="ai_observation",
                    score_impact=0.0,
                )
            )
    elif gemini.status == "unavailable":
        limitations.append(
            "Gemini Vision was not executed (API key not configured or disabled). Visual inspection relies on OpenCV indicators only."
        )
        findings.append(
            Finding(
                category="Gemini Vision",
                title="AI visual inspection unavailable",
                detail=gemini.summary,
                severity="info",
                evidence_kind="inconclusive",
                score_impact=0.0,
            )
        )
    elif gemini.status == "error":
        limitations.append("Gemini Vision returned an error; decision uses local OCR, DB, and OpenCV signals.")
        findings.append(
            Finding(
                category="Gemini Vision",
                title="AI visual inspection encountered an error",
                detail=f"{gemini.summary} ({gemini.error_message or 'request error'})",
                severity="low",
                evidence_kind="inconclusive",
                score_impact=0.0,
            )
        )

    risk_score = round(max(0.0, min(100.0, risk_score)), 1)

    # 4. Final Classification with Hard Safety Guardrails
    if (strong_fake_basis and risk_score >= config.RISK_FAKE_THRESHOLD) or (
        m_status == "partial_mismatch"
        and bool(triggered_forensic)
        and not ocr_low_conf
        and not poor_quality
    ):
        verdict: VerdictType = "FAKE"
        confidence: ConfidenceLabel = "High" if (not poor_quality and not ocr_low_conf) else "Medium"
        summary_reason = (
            identity_match.summary
            + (" Elevated tampering indicators reinforce this finding." if triggered_forensic else "")
        )
        action = "DENY ENTRY — Retain for authorized supervisor inspection and verify holder through secondary official ID."
    elif (
        risk_score >= config.RISK_SUSPICIOUS_THRESHOLD
        or inconclusive_reasons
        or m_status in {"expired", "not_found", "no_id_extracted", "partial_mismatch"}
        or len(triggered_forensic) >= 2
    ):
        verdict = "SUSPICIOUS"
        if inconclusive_reasons:
            confidence = "Inconclusive"
            summary_reason = (
                "Insufficient reliable evidence to confirm authenticity: "
                + "; ".join(inconclusive_reasons)
                + "."
            )
            action = "HOLD & RESCAN — Request a sharper, glare-free photo or inspect the physical card manually."
        elif m_status == "expired":
            confidence = "High"
            summary_reason = identity_match.summary
            action = "MANUAL CHECK — Confirm whether temporary extension applies; direct holder to renew ID."
        else:
            confidence = "Medium"
            summary_reason = (
                "One or more verification concerns require manual review (indicators alone do not prove forgery)."
            )
            action = "SECONDARY REVIEW — Compare card face visually with holder and verify record with campus administration."
    else:
        verdict = "GENUINE"
        if gemini.status == "completed" and not limitations:
            confidence = "High"
        else:
            confidence = "Medium"
        summary_reason = (
            "Extracted ID fields match an active registered record and no significant tampering indicators were found."
        )
        action = "ALLOW ENTRY — Proceed after quick visual confirmation that the cardholder matches the portrait."

    # Extra safeguard: never mark FAKE solely because of AI visual guess when DB matched cleanly
    if verdict == "FAKE" and m_status == "matched":
        verdict = "SUSPICIOUS"
        confidence = "Low"
        summary_reason = (
            "Registry record is active and matched, though visual/forensic indicators warrant human inspection. "
            "AI/OpenCV signals alone are never treated as definitive proof of forgery."
        )
        action = "SECONDARY REVIEW — Inspect physical card security features before granting entry."

    limitations.append(
        "Digital image screening cannot replace physical inspection of holograms, UV marks, embossed seals, or chip/NFC credentials."
    )

    return verdict, confidence, risk_score, summary_reason, action, findings, limitations


def run_verification_pipeline(
    pil_image: Image.Image,
    filename_sanitized: str,
    image_sha256: str,
    source: Literal["upload", "webcam", "sample"] = "upload",
    use_gemini: bool = True,
    persist: bool = True,
    db_path: Optional[Path] = None,
) -> PipelineBundle:
    """Execute the full end-to-end ID Shield verification pipeline."""
    # Stage 1: Local OCR extraction
    extracted = extract_id_fields(pil_image)

    # Stage 2: Authoritative SQLite registry matching
    identity_match = match_identity_against_db(extracted, db_path=db_path)

    # Stage 3: OpenCV image forensic indicators
    forensic_output = analyze_image_forensics(pil_image)

    # Stage 4: Optional live Gemini Vision inspection
    if use_gemini:
        gemini_result = inspect_id_with_gemini(pil_image)
    else:
        gemini_result = GeminiInspectionResult(
            available=False,
            status="unavailable",
            summary="Gemini Vision skipped by operator for this scan.",
        )

    # Stage 5: Explainable fusion + guardrails
    verdict, confidence, risk_score, summary_reason, action, findings, limitations = (
        fuse_verification_signals(
            extracted=extracted,
            identity_match=identity_match,
            forensics=forensic_output,
            gemini=gemini_result,
            db_path=db_path,
        )
    )

    scan_id = f"IDS-{uuid.uuid4().hex[:10].upper()}"
    ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    result = VerificationResult(
        scan_id=scan_id,
        timestamp=ts,
        source=source,
        filename_sanitized=filename_sanitized,
        image_sha256=image_sha256,
        verdict=verdict,
        confidence_label=confidence,
        risk_score=risk_score,
        summary_reason=summary_reason,
        recommended_action=action,
        extracted=extracted,
        identity_match=identity_match,
        forensics=forensic_output.report,
        gemini=gemini_result,
        findings=findings,
        limitations=limitations,
    )

    if persist:
        record_scan(result, db_path=db_path)

    return PipelineBundle(result=result, forensic_output=forensic_output)
