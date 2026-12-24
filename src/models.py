"""Pydantic data models for the ID Shield verification pipeline."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

VerdictType = Literal["GENUINE", "SUSPICIOUS", "FAKE"]
SeverityType = Literal["info", "low", "medium", "high"]
EvidenceKind = Literal["authoritative", "indicator", "ai_observation", "inconclusive"]
MatchStatus = Literal[
    "matched",
    "partial_mismatch",
    "not_found",
    "expired",
    "revoked",
    "suspended",
    "no_id_extracted",
]
ConfidenceLabel = Literal["High", "Medium", "Low", "Inconclusive"]


class BoundingBox(BaseModel):
    """Axis-aligned pixel region on the normalized RGB image."""

    x: int
    y: int
    w: int
    h: int
    label: str = ""
    score: float = 0.0
    source: str = "forensics"


class OCRBlock(BaseModel):
    """A single recognized text region returned by OCR."""

    text: str
    confidence: float
    bbox: BoundingBox


class ExtractedIDData(BaseModel):
    """Structured fields extracted from an ID card image via OCR."""

    id_number: Optional[str] = None
    name: Optional[str] = None
    department: Optional[str] = None
    institution: Optional[str] = None
    program_role: Optional[str] = None
    valid_until: Optional[str] = None
    extra_fields: dict[str, str] = Field(default_factory=dict)
    raw_text: str = ""
    ocr_blocks: list[OCRBlock] = Field(default_factory=list)
    avg_confidence: float = 0.0
    engine: str = "rapidocr-onnxruntime"
    warnings: list[str] = Field(default_factory=list)


class FieldComparison(BaseModel):
    """Comparison result for a single field between OCR and the SQLite registry."""

    field_name: str
    extracted_value: Optional[str] = None
    registered_value: Optional[str] = None
    similarity: float = 0.0
    status: Literal["match", "partial", "mismatch", "missing"] = "missing"


class IdentityMatchResult(BaseModel):
    """Result of verifying extracted OCR identity fields against SQLite."""

    status: MatchStatus
    matched_id_number: Optional[str] = None
    registered_status: Optional[str] = None
    valid_until: Optional[str] = None
    overall_similarity: float = 0.0
    field_comparisons: list[FieldComparison] = Field(default_factory=list)
    candidate_ids: list[str] = Field(default_factory=list)
    is_authoritative_failure: bool = False
    summary: str = ""


class ForensicIndicator(BaseModel):
    """Single OpenCV image manipulation indicator (heuristic cue, NOT proof)."""

    key: str
    name: str
    score: float = Field(ge=0.0, le=100.0)
    triggered: bool = False
    severity: SeverityType = "info"
    summary: str
    caveat: str = "Indicator only — compression, lighting, or camera artifacts can trigger this."
    regions: list[BoundingBox] = Field(default_factory=list)


class ForensicReport(BaseModel):
    """Aggregated OpenCV forensic analysis output."""

    overall_indicator_score: float = Field(ge=0.0, le=100.0)
    image_quality_ok: bool = True
    blur_score: float = 0.0
    brightness_mean: float = 0.0
    resolution: str = ""
    indicators: list[ForensicIndicator] = Field(default_factory=list)
    suspicious_regions: list[BoundingBox] = Field(default_factory=list)
    disclaimer: str = (
        "OpenCV checks highlight statistical anomalies and regions of interest. "
        "They are supporting indicators, not standalone proof of forgery."
    )


class GeminiConcern(BaseModel):
    """Single visual observation returned by Gemini Vision."""

    area: str
    description: str
    severity: SeverityType = "low"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class GeminiInspectionResult(BaseModel):
    """Structured output from Gemini Vision analysis."""

    available: bool = False
    status: Literal["completed", "unavailable", "error"] = "unavailable"
    model_used: Optional[str] = None
    visual_risk_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    appears_consistent: Optional[bool] = None
    photo_alteration_notes: list[str] = Field(default_factory=list)
    layout_text_notes: list[str] = Field(default_factory=list)
    document_characteristics: list[str] = Field(default_factory=list)
    concerns: list[GeminiConcern] = Field(default_factory=list)
    ocr_hints: dict[str, Optional[str]] = Field(default_factory=dict)
    summary: str = ""
    disclaimer: str = (
        "AI vision observations are probabilistic hypotheses, never definitive proof of forgery."
    )
    error_message: Optional[str] = None


class Finding(BaseModel):
    """Explainable finding shown in the verification report and UI."""

    category: str
    title: str
    detail: str
    severity: SeverityType = "info"
    evidence_kind: EvidenceKind = "indicator"
    score_impact: float = 0.0


class VerificationResult(BaseModel):
    """Complete end-to-end verification output for a single ID card scan."""

    scan_id: str
    timestamp: str
    source: Literal["upload", "webcam", "sample"] = "upload"
    filename_sanitized: str
    image_sha256: str
    verdict: VerdictType
    confidence_label: ConfidenceLabel
    risk_score: float = Field(ge=0.0, le=100.0)
    summary_reason: str
    recommended_action: str
    extracted: ExtractedIDData
    identity_match: IdentityMatchResult
    forensics: ForensicReport
    gemini: GeminiInspectionResult
    findings: list[Finding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    def to_masked_dict(self) -> dict[str, Any]:
        """Serialize a privacy-minimized dictionary safe for persistent audit logging."""
        from src.security import mask_id_number, mask_name

        payload = self.model_dump()
        if payload.get("extracted"):
            payload["extracted"]["id_number"] = mask_id_number(self.extracted.id_number)
            payload["extracted"]["name"] = mask_name(self.extracted.name)
            payload["extracted"]["raw_text"] = "[redacted from audit log]"
            payload["extracted"]["ocr_blocks"] = []
            payload["extracted"]["extra_fields"] = {
                k: "[masked]" for k in self.extracted.extra_fields
            }
        if payload.get("identity_match"):
            payload["identity_match"]["matched_id_number"] = mask_id_number(
                self.identity_match.matched_id_number
            )
            payload["identity_match"]["candidate_ids"] = [
                mask_id_number(cid) or "" for cid in self.identity_match.candidate_ids
            ]
            for fc in payload["identity_match"].get("field_comparisons", []):
                if fc["field_name"] in {"id_number", "name"}:
                    if fc["field_name"] == "id_number":
                        fc["extracted_value"] = mask_id_number(fc.get("extracted_value"))
                        fc["registered_value"] = mask_id_number(fc.get("registered_value"))
                    else:
                        fc["extracted_value"] = mask_name(fc.get("extracted_value"))
                        fc["registered_value"] = mask_name(fc.get("registered_value"))
        if payload.get("gemini"):
            payload["gemini"]["ocr_hints"] = {}
        return payload
