"""Gemini Vision visual inspection module using the official google-genai SDK.

Rules enforced:
- Reads GEMINI_API_KEY strictly from environment/.env (never hardcoded).
- Zero fabricated or hardcoded AI results when the key is missing or calls fail.
- Returns structured observations clearly framed as probabilistic visual cues,
  never definitive proof of forgery.
"""

from __future__ import annotations

import json
import re
from typing import Optional

from PIL import Image
from pydantic import BaseModel, Field

import config
from src.models import GeminiConcern, GeminiInspectionResult
from src.security import redact_sensitive_text


class _GeminiOCRHints(BaseModel):
    """Explicit OCR hint fields (avoids `additionalProperties` from free-form dicts)."""

    id_number: Optional[str] = None
    name: Optional[str] = None
    department: Optional[str] = None
    institution: Optional[str] = None
    valid_until: Optional[str] = None


class _GeminiPayloadSchema(BaseModel):
    """Local Pydantic validator for structured JSON returned by Gemini Vision."""

    visual_risk_score: float = Field(ge=0.0, le=100.0)
    appears_consistent: bool
    summary: str
    photo_alteration_notes: list[str] = Field(default_factory=list)
    layout_text_notes: list[str] = Field(default_factory=list)
    document_characteristics: list[str] = Field(default_factory=list)
    concerns: list[GeminiConcern] = Field(default_factory=list)
    ocr_hints: _GeminiOCRHints = Field(default_factory=_GeminiOCRHints)


# Explicit JSON Schema compatible with the Gemini Developer API (`response_json_schema`).
# Contains no `additionalProperties`, `$defs`, or `$ref` keys.
_GEMINI_RESPONSE_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "visual_risk_score": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 100.0,
            "description": "Probabilistic visual risk cue from 0 (consistent) to 100 (strong visual anomalies).",
        },
        "appears_consistent": {
            "type": "boolean",
            "description": "Whether the card's visual appearance looks broadly consistent.",
        },
        "summary": {
            "type": "string",
            "description": "Cautious summary explaining visible observations and any image limitations.",
        },
        "photo_alteration_notes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Visible observations about photo edges, seams, lighting, color, sharpness, or warping.",
        },
        "layout_text_notes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Observations about text alignment, fonts, baselines, spacing, or overtyping cues.",
        },
        "document_characteristics": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Observations about logos, borders, reflections, glare, blur, or missing standard elements.",
        },
        "concerns": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "area": {"type": "string"},
                    "description": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["info", "low", "medium", "high"],
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                },
                "required": ["area", "description", "severity", "confidence"],
            },
        },
        "ocr_hints": {
            "type": "object",
            "properties": {
                "id_number": {"type": "string", "nullable": True},
                "name": {"type": "string", "nullable": True},
                "department": {"type": "string", "nullable": True},
                "institution": {"type": "string", "nullable": True},
                "valid_until": {"type": "string", "nullable": True},
            },
            "required": ["id_number", "name", "department", "institution", "valid_until"],
        },
    },
    "required": [
        "visual_risk_score",
        "appears_consistent",
        "summary",
        "photo_alteration_notes",
        "layout_text_notes",
        "document_characteristics",
        "concerns",
        "ocr_hints",
    ],
}


_INSPECTION_PROMPT = """
You are a cautious document inspection assistant supporting campus gate security staff.
Analyze the provided ID card image strictly for visible visual cues.

Evaluate these areas:
1. Photo area: look for visible edges, cut-and-paste seams, mismatched lighting/color/sharpness, or warping.
2. Text & layout: check alignment, inconsistent font styles/sizes, crooked baselines, or obvious overtyping patches.
3. Document characteristics: logos, borders, lamination reflections, glare, blur, or missing standard elements.
4. Extracted OCR hints (best-effort visible values only; use null if unreadable): id_number, name, department, institution, valid_until.

Critical honesty & safety guidelines:
- Never claim definitive proof of forgery from visual appearance alone.
- Use cautious phrasing such as "appears inconsistent", "possible seam", "could be glare/compression".
- Do NOT penalize synthetic/demo labels or benign watermarks unless they contradict the document itself.
- If the image is blurry, dark, cropped, or low resolution, set visual_risk_score conservatively and note the limitation.
- Return ONLY a valid JSON object matching the requested schema.
""".strip()


def _extract_json_block(text: str) -> str:
    """Safely extract JSON even if wrapped in markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def inspect_id_with_gemini(pil_image: Image.Image) -> GeminiInspectionResult:
    """Perform live multimodal inspection with Gemini Vision.

    Returns an explicit `unavailable` result (never a simulated/fake score)
    when `GEMINI_API_KEY` is not configured.
    """
    if not config.GEMINI_ENABLED:
        return GeminiInspectionResult(
            available=False,
            status="unavailable",
            summary="Gemini Vision inspection is disabled via ENABLE_GEMINI=false.",
        )

    api_key = config.get_gemini_api_key()
    if not api_key:
        return GeminiInspectionResult(
            available=False,
            status="unavailable",
            summary=(
                "Gemini API key not configured. Add GEMINI_API_KEY to your .env file "
                "to enable live AI visual inspection. Verification continues using OCR, "
                "SQLite registry lookup, and OpenCV forensics only."
            ),
        )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        # Resize overly large images while keeping fine text legible for vision API
        work_img = pil_image.convert("RGB")
        max_side = 1600
        if max(work_img.size) > max_side:
            work_img = work_img.copy()
            work_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[_INSPECTION_PROMPT, work_img],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_json_schema=_GEMINI_RESPONSE_JSON_SCHEMA,
            ),
        )

        raw_text = (response.text or "").strip()
        if not raw_text:
            raise ValueError("Gemini returned an empty response.")

        parsed_json = json.loads(_extract_json_block(raw_text))
        payload = _GeminiPayloadSchema.model_validate(parsed_json)

        ocr_hints_clean = {
            k: (str(v).strip() if v is not None else None)
            for k, v in payload.ocr_hints.model_dump().items()
            if k in {"id_number", "name", "department", "institution", "valid_until"}
        }

        return GeminiInspectionResult(
            available=True,
            status="completed",
            model_used=config.GEMINI_MODEL,
            visual_risk_score=round(float(payload.visual_risk_score), 1),
            appears_consistent=payload.appears_consistent,
            photo_alteration_notes=payload.photo_alteration_notes[:6],
            layout_text_notes=payload.layout_text_notes[:6],
            document_characteristics=payload.document_characteristics[:6],
            concerns=payload.concerns[:8],
            ocr_hints=ocr_hints_clean,
            summary=payload.summary.strip(),
        )
    except Exception as exc:
        safe_msg = redact_sensitive_text(str(exc))[:260]
        return GeminiInspectionResult(
            available=False,
            status="error",
            model_used=config.GEMINI_MODEL,
            summary="Gemini Vision inspection failed; falling back to local verification signals.",
            error_message=safe_msg,
        )
