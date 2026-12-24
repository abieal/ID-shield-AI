"""Local OCR extraction and structured ID field parser using RapidOCR."""

from __future__ import annotations

import re
import threading
from typing import Optional

import numpy as np
from PIL import Image

from src.models import BoundingBox, ExtractedIDData, OCRBlock

_OCR_LOCK = threading.Lock()
_OCR_INSTANCE = None

# Label keywords for robust field pairing across varied campus card layouts
_LABEL_MAP: dict[str, str] = {
    "id number": "id_number",
    "id no": "id_number",
    "id no.": "id_number",
    "student id": "id_number",
    "roll no": "id_number",
    "roll number": "id_number",
    "reg no": "id_number",
    "employee id": "id_number",
    "card no": "id_number",
    "name": "name",
    "full name": "name",
    "student name": "name",
    "holder": "name",
    "department": "department",
    "dept": "department",
    "branch": "department",
    "faculty": "department",
    "program / role": "program_role",
    "role / program": "program_role",
    "program": "program_role",
    "role": "program_role",
    "course": "program_role",
    "valid until": "valid_until",
    "valid thru": "valid_until",
    "validity": "valid_until",
    "expires": "valid_until",
    "expiry": "valid_until",
    "institution": "institution",
    "university": "institution",
    "college": "institution",
}

_INSTITUTION_KEYWORDS = ("institute", "university", "college", "academy", "school", "campus", "polytechnic")
_ROLE_KEYWORDS = ("student", "b.tech", "m.tech", "b.sc", "m.sc", "phd", "faculty", "professor", "staff", "research", "fellow", "visitor")
_NOISE_LINES = ("official campus identity card", "synthetic demo sample", "authorized campus security")

_ID_PATTERN = re.compile(r"\b([A-Z]{2,8}\d{2,6}[-/][A-Z0-9]{2,8}|\d{4}[-/]\d{3,8}|[A-Z]{2,5}\d{5,10})\b")
_DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4}|\d{2}[/-]\d{4})\b")


def _get_ocr_engine():
    """Lazily load and cache the RapidOCR ONNX runtime engine."""
    global _OCR_INSTANCE
    if _OCR_INSTANCE is not None:
        return _OCR_INSTANCE
    with _OCR_LOCK:
        if _OCR_INSTANCE is None:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _match_inline_label(line: str) -> tuple[Optional[str], Optional[str]]:
    """Detect inline 'Label: Value' patterns inside a single OCR line."""
    if ":" in line:
        left, right = line.split(":", 1)
        key = left.strip().lower()
        val = right.strip()
        for label, field in _LABEL_MAP.items():
            if key == label or key.endswith(label):
                return field, val or None
    low = line.lower().strip()
    for label, field in sorted(_LABEL_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
        if low == label:
            return field, None
        if low.startswith(label + " "):
            rest = line[len(label) :].lstrip(" -:#|")
            if rest and not any(lbl == low for lbl in _LABEL_MAP):
                return field, rest.strip()
    return None, None


def _is_noise_line(line: str) -> bool:
    low = line.lower()
    if len(line.strip()) < 2:
        return True
    if any(n in low for n in _NOISE_LINES):
        return True
    return False


def parse_ocr_blocks(blocks: list[OCRBlock]) -> ExtractedIDData:
    """Parse OCR text blocks into structured ID fields using geometry and labels."""
    if not blocks:
        return ExtractedIDData(
            warnings=["No readable text could be detected in the image."],
        )

    # Sort blocks roughly top-to-bottom, left-to-right
    sorted_blocks = sorted(blocks, key=lambda b: (round(b.bbox.y / 18), b.bbox.x))
    lines = [_clean_text(b.text) for b in sorted_blocks if _clean_text(b.text)]
    raw_text = "\n".join(lines)
    avg_conf = float(np.mean([b.confidence for b in sorted_blocks])) if sorted_blocks else 0.0

    fields: dict[str, Optional[str]] = {
        "id_number": None,
        "name": None,
        "department": None,
        "institution": None,
        "program_role": None,
        "valid_until": None,
    }
    extra_fields: dict[str, str] = {}
    warnings: list[str] = []

    # 1. Geometry-aware label -> nearest value directly beneath or right-adjacent
    label_boxes: list[tuple[str, OCRBlock]] = []
    used_indices: set[int] = set()

    for idx, blk in enumerate(sorted_blocks):
        txt = _clean_text(blk.text)
        field, inline_val = _match_inline_label(txt)
        if field:
            used_indices.add(idx)
            if inline_val:
                if field == "id_number":
                    inline_val = inline_val.upper().replace(" ", "")
                if not fields[field]:
                    fields[field] = inline_val
            else:
                label_boxes.append((field, blk))

    for field, lbl_blk in label_boxes:
        if fields[field]:
            continue
        lx1, ly1 = lbl_blk.bbox.x, lbl_blk.bbox.y
        ly2 = ly1 + lbl_blk.bbox.h
        best_idx = None
        best_dist = 1e9

        for idx, cand in enumerate(sorted_blocks):
            if idx in used_indices:
                continue
            cand_txt = _clean_text(cand.text)
            if _is_noise_line(cand_txt):
                continue
            cand_field, _ = _match_inline_label(cand_txt)
            if cand_field and cand_field in fields:
                continue

            cx1, cy1 = cand.bbox.x, cand.bbox.y
            # Value below the label (aligned horizontally)
            dy = cy1 - ly2
            dx = abs(cx1 - lx1)
            if -8 <= dy <= 65 and dx <= 160:
                dist = abs(dy) * 1.4 + dx * 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            # Value to the right of the label (same row)
            elif abs(cy1 - ly1) <= 22 and cx1 > lx1 + lbl_blk.bbox.w - 10 and (cx1 - lx1) < 380:
                dist = (cx1 - lx1) * 0.9
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

        if best_idx is not None:
            val = _clean_text(sorted_blocks[best_idx].text)
            if field == "id_number":
                val = val.upper().replace(" ", "")
            fields[field] = val
            used_indices.add(best_idx)

    # 2. Fallback regex & keyword extraction for missing core fields
    for idx, blk in enumerate(sorted_blocks):
        txt = _clean_text(blk.text)
        if _is_noise_line(txt):
            continue

        if not fields["id_number"]:
            m = _ID_PATTERN.search(txt.upper().replace(" ", ""))
            if not m:
                m = _ID_PATTERN.search(txt.upper())
            if m:
                fields["id_number"] = m.group(1)

        if not fields["valid_until"]:
            dm = _DATE_PATTERN.search(txt)
            if dm and (idx not in used_indices or "valid" in raw_text.lower()):
                fields["valid_until"] = dm.group(1)

        if not fields["institution"]:
            if any(kw in txt.lower() for kw in _INSTITUTION_KEYWORDS) and len(txt) >= 8:
                # Avoid concatenating subtitle noise separated by '|'
                fields["institution"] = txt.split("|")[0].strip()

        if not fields["program_role"]:
            if any(kw in txt.lower() for kw in _ROLE_KEYWORDS) and idx not in used_indices:
                if len(txt) <= 32:
                    fields["program_role"] = txt

    # Extract email/phone if present as extra metadata
    email_m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", raw_text)
    if email_m:
        extra_fields["email"] = email_m.group(0)
    phone_m = re.search(r"\b\+?\d[\d\s\-]{8,14}\d\b", raw_text)
    if phone_m:
        extra_fields["phone"] = phone_m.group(0).strip()

    # Clean potential trailing OCR artifacts from ID number
    if fields["id_number"]:
        fields["id_number"] = re.sub(r"[^A-Z0-9\-/]", "", fields["id_number"].upper())

    if avg_conf < 0.65:
        warnings.append(
            f"Average OCR confidence is low ({avg_conf:.0%}). Image blur, glare, or low resolution may affect extraction."
        )
    if not fields["id_number"]:
        warnings.append("Could not reliably extract an ID number from the card.")
    if not fields["name"]:
        warnings.append("Could not reliably extract the cardholder name.")

    return ExtractedIDData(
        id_number=fields["id_number"],
        name=fields["name"],
        department=fields["department"],
        institution=fields["institution"],
        program_role=fields["program_role"],
        valid_until=fields["valid_until"],
        extra_fields=extra_fields,
        raw_text=raw_text,
        ocr_blocks=sorted_blocks,
        avg_confidence=round(avg_conf, 3),
        engine="rapidocr-onnxruntime",
        warnings=warnings,
    )


def extract_id_fields(pil_image: Image.Image) -> ExtractedIDData:
    """Run RapidOCR on a normalized RGB PIL image and parse structured ID fields."""
    img_np = np.array(pil_image.convert("RGB"))
    try:
        ocr = _get_ocr_engine()
        result, _ = ocr(img_np)
    except Exception as exc:
        return ExtractedIDData(
            warnings=[f"OCR engine error: {exc}"],
            engine="rapidocr-onnxruntime",
        )

    blocks: list[OCRBlock] = []
    if result:
        for item in result:
            pts, text, conf = item[0], str(item[1]), float(item[2])
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            x1, y1 = int(max(0, min(xs))), int(max(0, min(ys)))
            x2, y2 = int(max(x1 + 1, max(xs))), int(max(y1 + 1, max(ys)))
            blocks.append(
                OCRBlock(
                    text=text,
                    confidence=round(conf, 4),
                    bbox=BoundingBox(
                        x=x1, y=y1, w=x2 - x1, h=y2 - y1,
                        label="ocr", score=round(conf, 2), source="ocr",
                    ),
                )
            )

    return parse_ocr_blocks(blocks)
