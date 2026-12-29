"""End-to-end automated tests for ID Shield.

Covers:
- Security upload validation (valid images, fake magic bytes, oversized/tiny, path traversal, PII masking)
- SQLite registry CRUD and scan audit logging (masked storage)
- Genuine, revoked, expired, unregistered/fake, tampered-mismatch, and blurry/inconclusive samples
- Hard guardrail ensuring AI vision alone never marks a matched ID as FAKE
- Downloadable PDF, CSV, and JSON reports
- Gemini unavailable graceful fallback (never hardcoded fake results)
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from src.database import (
    count_identities,
    get_dashboard_stats,
    get_scan,
    init_db,
    list_scans,
    upsert_identity,
)
from src.forensics import analyze_image_forensics
from src.models import (
    ExtractedIDData,
    GeminiInspectionResult,
    IdentityMatchResult,
)
from src.reporting import generate_history_csv, generate_json_report, generate_pdf_report
from src.sample_data import generate_sample_images, seed_sample_database
from src.security import (
    UploadValidationError,
    mask_id_number,
    mask_name,
    sanitize_filename,
    validate_and_load_image,
)
from src.verification_engine import fuse_verification_signals, run_verification_pipeline


@pytest.fixture()
def temp_env(tmp_path: Path):
    """Create an isolated SQLite DB and synthetic sample images per test module/case."""
    db_path = tmp_path / "test_id_shield.db"
    samples_dir = tmp_path / "samples"
    init_db(db_path)
    seed_sample_database(db_path, force=True)
    sample_paths = generate_sample_images(output_dir=samples_dir, force=True)
    return db_path, sample_paths


def test_security_validation_and_masking():
    # Reject disguised non-image file
    with pytest.raises(UploadValidationError):
        validate_and_load_image(b"not a real jpeg", filename="evil.jpg", claimed_mime="image/jpeg")

    # Reject disallowed extension
    img = Image.new("RGB", (400, 260), (240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pytest.raises(UploadValidationError):
        validate_and_load_image(buf.getvalue(), filename="card.svg", claimed_mime="image/svg+xml")

    # Reject tiny image
    tiny = Image.new("RGB", (80, 60), (200, 200, 200))
    tbuf = io.BytesIO()
    tiny.save(tbuf, format="PNG")
    with pytest.raises(UploadValidationError):
        validate_and_load_image(tbuf.getvalue(), filename="tiny.png", claimed_mime="image/png")

    # Accept valid PNG and strip traversal filename
    rgb, clean_bytes, safe_name, sha, fmt = validate_and_load_image(
        buf.getvalue(), filename="../../secret/my id?.png", claimed_mime="image/png"
    )
    assert rgb.size == (400, 260)
    assert fmt == "PNG"
    assert len(sha) == 64
    assert ".." not in safe_name and "/" not in safe_name
    assert len(clean_bytes) > 0

    # PII masking
    assert mask_id_number("NIU2026-0101") != "NIU2026-0101"
    assert "*" in (mask_id_number("NIU2026-0101") or "")
    assert mask_name("Aarav Sharma") == "Aa*** Sh****"
    assert sanitize_filename("..\\..\\bad<name>.jpg") == "bad_name.jpg"


def test_database_crud_and_stats(temp_env):
    db_path, _ = temp_env
    assert count_identities(db_path) >= 7
    upsert_identity(
        id_number="NIU2026-9001",
        full_name="Test Learner",
        department="Physics",
        institution="Northbridge Institute of Technology",
        status="active",
        db_path=db_path,
    )
    assert count_identities(db_path) >= 8
    stats = get_dashboard_stats(db_path)
    assert stats["registered_active"] >= 5
    assert stats["total_scans"] == 0


def test_end_to_end_sample_classifications(temp_env):
    db_path, sample_paths = temp_env

    # 1. Genuine active student
    pil_g, _, name_g, sha_g, _ = validate_and_load_image(
        sample_paths["genuine_active"].read_bytes(), sample_paths["genuine_active"].name, "image/jpeg"
    )
    res_g = run_verification_pipeline(pil_g, name_g, sha_g, source="sample", use_gemini=False, db_path=db_path).result
    assert res_g.verdict == "GENUINE", f"Expected GENUINE, got {res_g.verdict}: {res_g.summary_reason}"
    assert res_g.identity_match.status == "matched"
    assert res_g.extracted.id_number == "NIU2026-0101"

    # 2. Revoked ID -> FAKE
    pil_r, _, name_r, sha_r, _ = validate_and_load_image(
        sample_paths["revoked_id"].read_bytes(), sample_paths["revoked_id"].name, "image/jpeg"
    )
    res_r = run_verification_pipeline(pil_r, name_r, sha_r, source="sample", use_gemini=False, db_path=db_path).result
    assert res_r.verdict == "FAKE", f"Expected FAKE for revoked, got {res_r.verdict}"
    assert res_r.identity_match.status == "revoked"

    # 3. Expired ID -> SUSPICIOUS
    pil_e, _, name_e, sha_e, _ = validate_and_load_image(
        sample_paths["expired_id"].read_bytes(), sample_paths["expired_id"].name, "image/jpeg"
    )
    res_e = run_verification_pipeline(pil_e, name_e, sha_e, source="sample", use_gemini=False, db_path=db_path).result
    assert res_e.verdict == "SUSPICIOUS", f"Expected SUSPICIOUS for expired, got {res_e.verdict}"
    assert res_e.identity_match.status == "expired"

    # 4. Unregistered fake ID -> FAKE
    pil_u, _, name_u, sha_u, _ = validate_and_load_image(
        sample_paths["unregistered_fake"].read_bytes(), sample_paths["unregistered_fake"].name, "image/jpeg"
    )
    res_u = run_verification_pipeline(pil_u, name_u, sha_u, source="sample", use_gemini=False, db_path=db_path).result
    assert res_u.verdict == "FAKE", f"Expected FAKE for unregistered unknown ID, got {res_u.verdict}: {res_u.summary_reason}"
    assert res_u.identity_match.status == "not_found"

    # 5. Tampered name/photo mismatch -> FAKE (and forensic indicator triggered)
    pil_t, _, name_t, sha_t, _ = validate_and_load_image(
        sample_paths["tampered_mismatch"].read_bytes(), sample_paths["tampered_mismatch"].name, "image/jpeg"
    )
    bundle_t = run_verification_pipeline(pil_t, name_t, sha_t, source="sample", use_gemini=False, db_path=db_path)
    assert bundle_t.result.verdict == "FAKE", (
        f"Expected FAKE for tampered mismatch, got {bundle_t.result.verdict}: {bundle_t.result.summary_reason}"
    )
    assert bundle_t.result.identity_match.status == "partial_mismatch"
    assert bundle_t.result.forensics.overall_indicator_score > 10.0
    assert any(i.triggered and i.key != "quality" for i in bundle_t.result.forensics.indicators)

    # 6. Blurry / inconclusive image -> SUSPICIOUS (never FAKE from blur alone!)
    pil_b, _, name_b, sha_b, _ = validate_and_load_image(
        sample_paths["blurry_inconclusive"].read_bytes(), sample_paths["blurry_inconclusive"].name, "image/jpeg"
    )
    res_b = run_verification_pipeline(pil_b, name_b, sha_b, source="sample", use_gemini=False, db_path=db_path).result
    assert res_b.verdict == "SUSPICIOUS", f"Expected SUSPICIOUS for blurry card, got {res_b.verdict}"
    assert res_b.confidence_label == "Inconclusive"

    # Audit log masks PII
    scans = list_scans(limit=20, db_path=db_path)
    assert len(scans) == 6
    saved = get_scan(res_g.scan_id, db_path=db_path)
    assert saved is not None
    assert saved["extracted_id_masked"] != "NIU2026-0101"
    assert saved["extracted_name_masked"] != "Aarav Sharma"

    # Reports generate cleanly
    pdf_bytes = generate_pdf_report(res_g, mask_pii=True)
    assert pdf_bytes.startswith(b"%PDF")
    assert b"NIU2026-0101" not in pdf_bytes

    json_bytes = generate_json_report(res_g, masked=True)
    parsed = json.loads(json_bytes.decode("utf-8"))
    assert parsed["verdict"] == "GENUINE"
    assert parsed["extracted"]["id_number"] != "NIU2026-0101"

    csv_bytes = generate_history_csv(scans)
    assert b"scan_id,created_at,source,verdict" in csv_bytes


def test_ai_visual_guess_alone_cannot_mark_fake(temp_env):
    """Guardrail test: even a 100/100 Gemini risk guess must NOT mark a DB-matched ID as FAKE."""
    db_path, sample_paths = temp_env
    pil_g = Image.open(sample_paths["genuine_active"]).convert("RGB")
    forensics = analyze_image_forensics(pil_g)

    extracted = ExtractedIDData(
        id_number="NIU2026-0101",
        name="Aarav Sharma",
        department="Computer Science",
        institution="Northbridge Institute of Technology",
        avg_confidence=0.98,
    )
    match = IdentityMatchResult(
        status="matched",
        matched_id_number="NIU2026-0101",
        registered_status="active",
        overall_similarity=0.99,
        summary="Matched active record.",
    )
    high_ai_guess = GeminiInspectionResult(
        available=True,
        status="completed",
        model_used="gemini-2.5-flash",
        visual_risk_score=99.0,
        appears_consistent=False,
        summary="AI suspects possible glare or unusual lighting.",
    )

    verdict, _, risk, _, _, _, _ = fuse_verification_signals(
        extracted, match, forensics, high_ai_guess, db_path=db_path
    )
    assert verdict != "FAKE", f"Guardrail violated: AI alone triggered FAKE (risk={risk})"
    assert verdict in {"GENUINE", "SUSPICIOUS"}


def test_gemini_missing_key_never_hardcodes_result(monkeypatch):
    """When GEMINI_API_KEY is unset, inspector must explicitly report unavailable."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    import config
    from src.gemini_inspector import inspect_id_with_gemini

    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    img = Image.new("RGB", (400, 260), (245, 245, 245))
    res = inspect_id_with_gemini(img)
    assert res.available is False
    assert res.status == "unavailable"
    assert res.visual_risk_score is None


def test_gemini_schema_has_no_additional_properties():
    """Ensure Gemini Developer API JSON schema and validator omit `additionalProperties` keys."""
    from src.gemini_inspector import _GEMINI_RESPONSE_JSON_SCHEMA, _GeminiPayloadSchema

    def _contains_key(obj, target: str) -> bool:
        if isinstance(obj, dict):
            if target in obj:
                return True
            return any(_contains_key(v, target) for v in obj.values())
        if isinstance(obj, list):
            return any(_contains_key(item, target) for item in obj)
        return False

    assert not _contains_key(_GEMINI_RESPONSE_JSON_SCHEMA, "additionalProperties")
    assert not _contains_key(_GeminiPayloadSchema.model_json_schema(), "additionalProperties")
    assert not _contains_key(_GEMINI_RESPONSE_JSON_SCHEMA, "$defs")
    assert not _contains_key(_GEMINI_RESPONSE_JSON_SCHEMA, "$ref")

    # Validate representative response locally with Pydantic
    sample_output = {
        "visual_risk_score": 12.5,
        "appears_consistent": True,
        "summary": "Text layout and photo edges appear broadly consistent.",
        "photo_alteration_notes": ["No obvious pasted edge observed."],
        "layout_text_notes": ["Baselines appear aligned."],
        "document_characteristics": ["Standard card layout."],
        "concerns": [
            {
                "area": "lighting",
                "description": "Mild synthetic brightness contrast.",
                "severity": "info",
                "confidence": 0.4,
            }
        ],
        "ocr_hints": {
            "id_number": "NIU2026-0101",
            "name": "Aarav Sharma",
            "department": "Computer Science",
            "institution": "Northbridge Institute of Technology",
            "valid_until": "2028-06-30",
        },
    }
    validated = _GeminiPayloadSchema.model_validate(sample_output)
    assert validated.visual_risk_score == 12.5
    assert validated.ocr_hints.id_number == "NIU2026-0101"
