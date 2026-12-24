"""OpenCV-based image forensics and tampering indicator analysis.

IMPORTANT:
All outputs from this module are statistical *indicators* designed to highlight
regions of interest for human review and multi-signal triage. Re-saved screenshots,
messaging apps, harsh flash lighting, and camera sharpening can produce elevated
scores on genuine IDs. Never treat these indicators as standalone proof of forgery.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

import config
from src.models import BoundingBox, ForensicIndicator, ForensicReport, SeverityType


@dataclass
class ForensicOutput:
    """Bundled forensic metrics plus visual overlay images for the Streamlit UI."""

    report: ForensicReport
    ela_overlay_png: bytes
    noise_map_png: bytes
    annotated_overlay_png: bytes


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _severity_from_score(score: float) -> SeverityType:
    if score >= 70:
        return "high"
    if score >= 45:
        return "medium"
    if score >= 20:
        return "low"
    return "info"


def _compute_ela(pil_rgb: Image.Image, quality: int = config.ELA_JPEG_QUALITY) -> tuple[np.ndarray, float, float, list[BoundingBox]]:
    """Error Level Analysis: re-compress JPEG and inspect local residual differences."""
    buf = io.BytesIO()
    pil_rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.array(pil_rgb, dtype=np.float32)
    recomp_arr = np.array(recompressed, dtype=np.float32)
    diff = np.abs(orig_arr - recomp_arr)
    diff_gray = diff.mean(axis=2)

    # Amplified heatmap for visual inspection
    scale = max(10.0, 255.0 / max(float(np.percentile(diff_gray, 99.5)), 8.0))
    ela_norm = np.clip(diff_gray * scale, 0, 255).astype(np.uint8)
    ela_color = cv2.applyColorMap(ela_norm, cv2.COLORMAP_INFERNO)
    ela_rgb = cv2.cvtColor(ela_color, cv2.COLOR_BGR2RGB)

    # Block-level energy comparison (local mismatch matters far more than global JPEG loss)
    h, w = diff_gray.shape
    block = max(24, min(h, w) // 16)
    energies = []
    block_coords = []
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            patch = diff_gray[y : y + block, x : x + block]
            energies.append(float(np.mean(patch)))
            block_coords.append((x, y, block, block))

    arr_e = np.array(energies) if energies else np.array([0.0])
    # Use active (non-blank) card blocks as baseline so flat white margins do not skew the ratio
    active_e = arr_e[arr_e > 0.25]
    baseline_e = float(np.percentile(active_e, 75)) if len(active_e) >= 6 else max(float(np.percentile(arr_e, 70)), 0.5)
    baseline_e = max(baseline_e, 0.75)
    p98_e = float(np.percentile(arr_e, 98))
    mean_amplified = float(np.mean(ela_norm))
    ratio = p98_e / baseline_e

    regions: list[BoundingBox] = []
    threshold = max(baseline_e * 2.25, float(np.percentile(arr_e, 97)), 2.8)
    for (x, y, bw, bh), val in zip(block_coords, energies):
        if val >= threshold:
            regions.append(
                BoundingBox(
                    x=x, y=y, w=bw, h=bh,
                    label="ELA anomaly",
                    score=round(min(100.0, (val / baseline_e) * 26.0), 1),
                    source="ela",
                )
            )
    regions = _merge_nearby_boxes(regions, max_boxes=5)
    return ela_rgb, ratio, mean_amplified, regions


def _compute_noise_inconsistency(bgr: np.ndarray) -> tuple[np.ndarray, float, list[BoundingBox]]:
    """Estimate local high-frequency noise residuals using Laplacian deviation."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = np.abs(gray - denoised)

    # Local std-like energy heatmap
    res_norm = np.clip((residual / max(float(np.percentile(residual, 99)), 4.0)) * 255.0, 0, 255).astype(np.uint8)
    noise_color = cv2.applyColorMap(res_norm, cv2.COLORMAP_VIRIDIS)
    noise_rgb = cv2.cvtColor(noise_color, cv2.COLOR_BGR2RGB)

    h, w = residual.shape
    block = max(32, min(h, w) // 12)
    stds = []
    coords = []
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            patch = residual[y : y + block, x : x + block]
            stds.append(float(np.std(patch)))
            coords.append((x, y, block, block))

    arr_s = np.array(stds) if stds else np.array([1.0])
    # Compare upper tail to active textured blocks (ignore pure flat card margins near 0)
    non_flat = arr_s[arr_s > 0.8]
    baseline = float(np.percentile(non_flat, 65)) if len(non_flat) >= 6 else max(float(np.median(arr_s)), 1.0)
    baseline = max(baseline, 1.0)
    p98 = float(np.percentile(arr_s, 98))
    ratio = p98 / baseline

    regions: list[BoundingBox] = []
    thresh = max(baseline * config.NOISE_LOCAL_RATIO_THRESHOLD, float(np.percentile(arr_s, 96)), 5.0)
    for (x, y, bw, bh), val in zip(coords, stds):
        if val >= thresh:
            regions.append(
                BoundingBox(
                    x=x, y=y, w=bw, h=bh,
                    label="Noise shift",
                    score=round(min(100.0, (val / baseline) * 24.0), 1),
                    source="noise",
                )
            )
    regions = _merge_nearby_boxes(regions, max_boxes=4)
    return noise_rgb, ratio, regions


def _compute_copy_move_indicator(bgr: np.ndarray) -> tuple[int, list[BoundingBox]]:
    """Detect duplicated keypoint clusters using ORB self-matching."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=900)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) < 30:
        return 0, []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = matcher.knnMatch(descriptors, descriptors, k=2)

    suspicious_pairs = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        # Match against a DIFFERENT spatial location (distance > 35 px) with strong descriptor similarity
        if m.queryIdx == m.trainIdx:
            continue
        p1 = keypoints[m.queryIdx].pt
        p2 = keypoints[m.trainIdx].pt
        spatial_dist = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
        if spatial_dist > 45 and m.distance < 26 and m.distance < 0.78 * n.distance:
            suspicious_pairs.append((p1, p2, m.distance))

    # Note: repeated card logos/letters can legitimately match; cluster check lowers false alarms
    regions: list[BoundingBox] = []
    if len(suspicious_pairs) >= config.COPY_MOVE_MIN_MATCHES:
        pts = np.array([p[0] for p in suspicious_pairs], dtype=np.float32)
        x1, y1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
        x2, y2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
        if (x2 - x1) > 15 and (y2 - y1) > 15:
            regions.append(
                BoundingBox(
                    x=max(0, x1 - 8),
                    y=max(0, y1 - 8),
                    w=min(gray.shape[1] - x1 + 8, (x2 - x1) + 16),
                    h=min(gray.shape[0] - y1 + 8, (y2 - y1) + 16),
                    label="Repeated pattern",
                    score=round(min(100.0, len(suspicious_pairs) * 1.8), 1),
                    source="copy_move",
                )
            )
    return len(suspicious_pairs), regions


def _compute_splice_edge_indicator(bgr: np.ndarray) -> tuple[float, list[BoundingBox]]:
    """Look for rectangular high-contrast pasted patch seams inside card interior."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    edges = cv2.Canny(gray, 55, 160)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    interior_rects: list[BoundingBox] = []
    card_area = float(h * w)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < card_area * 0.015 or area > card_area * 0.45:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) != 4:
            continue
        x, y, bw, bh = cv2.boundingRect(approx)
        # Skip outer card border itself
        if x < 18 or y < 18 or (x + bw) > (w - 18) or (y + bh) > (h - 18):
            continue
        # Check whether internal edge density strongly differs from surrounding margin
        pad = 12
        inner = gray[y : y + bh, x : x + bw]
        outer_mask = np.zeros_like(gray, dtype=bool)
        oy1, oy2 = max(0, y - pad), min(h, y + bh + pad)
        ox1, ox2 = max(0, x - pad), min(w, x + bw + pad)
        outer_mask[oy1:oy2, ox1:ox2] = True
        outer_mask[y : y + bh, x : x + bw] = False
        outer_vals = gray[outer_mask]
        if outer_vals.size < 50 or inner.size < 50:
            continue
        contrast_jump = abs(float(np.mean(inner)) - float(np.mean(outer_vals)))
        # Pasted bright white/opaque text patch over shaded background is a common crude edit cue
        if contrast_jump > 14.0 and bw > 70 and bh > 26:
            interior_rects.append(
                BoundingBox(
                    x=x, y=y, w=bw, h=bh,
                    label="Rect seam cue",
                    score=round(min(100.0, contrast_jump * 1.4), 1),
                    source="edge_seam",
                )
            )

    interior_rects = _merge_nearby_boxes(interior_rects, max_boxes=4)
    score_metric = float(len(interior_rects))
    return score_metric, interior_rects


def _merge_nearby_boxes(boxes: list[BoundingBox], max_boxes: int = 5) -> list[BoundingBox]:
    """Merge overlapping or adjacent bounding boxes to keep overlays readable."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b.score, reverse=True)
    merged: list[BoundingBox] = []
    for box in boxes:
        attached = False
        for idx, existing in enumerate(merged):
            ix1 = max(existing.x - 10, box.x - 10)
            iy1 = max(existing.y - 10, box.y - 10)
            ix2 = min(existing.x + existing.w + 10, box.x + box.w + 10)
            iy2 = min(existing.y + existing.h + 10, box.y + box.h + 10)
            if ix2 > ix1 and iy2 > iy1:
                nx1 = min(existing.x, box.x)
                ny1 = min(existing.y, box.y)
                nx2 = max(existing.x + existing.w, box.x + box.w)
                ny2 = max(existing.y + existing.h, box.y + box.h)
                merged[idx] = BoundingBox(
                    x=nx1, y=ny1, w=nx2 - nx1, h=ny2 - ny1,
                    label=existing.label,
                    score=max(existing.score, box.score),
                    source=existing.source,
                )
                attached = True
                break
        if not attached:
            merged.append(box)
    return sorted(merged, key=lambda b: b.score, reverse=True)[:max_boxes]


def _draw_annotated_overlay(pil_rgb: Image.Image, regions: list[BoundingBox]) -> np.ndarray:
    """Draw labeled indicator bounding boxes on a copy of the ID card image."""
    rgb = np.array(pil_rgb.convert("RGB")).copy()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    palette = {
        "ela": (36, 110, 255),       # orange-red (BGR)
        "noise": (255, 190, 0),      # cyan-blue
        "edge_seam": (0, 200, 255),  # amber-yellow
        "copy_move": (210, 60, 255), # magenta
    }

    for box in regions:
        color = palette.get(box.source, (0, 140, 255))
        cv2.rectangle(bgr, (box.x, box.y), (box.x + box.w, box.y + box.h), color, 3)
        tag = f"{box.label} ({box.score:.0f})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 8, box.y - 6)
        cv2.rectangle(bgr, (box.x, ty - th - 6), (box.x + tw + 10, ty + 4), color, -1)
        cv2.putText(bgr, tag, (box.x + 5, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def analyze_image_forensics(pil_rgb: Image.Image) -> ForensicOutput:
    """Run all OpenCV quality and tampering indicator analyses on a sanitized image."""
    rgb_img = pil_rgb.convert("RGB")
    rgb_np = np.array(rgb_img)
    bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Image quality metrics
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_mean = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    quality_issues = []
    if blur_score < config.BLUR_LOW_LAPLACIAN_VAR:
        quality_issues.append(f"very blurry (sharpness {blur_score:.1f})")
    if brightness_mean < 45:
        quality_issues.append("underexposed / too dark")
    elif brightness_mean > 235:
        quality_issues.append("overexposed / washed out")
    if contrast_std < 18:
        quality_issues.append("very low contrast")
    image_quality_ok = len(quality_issues) == 0

    indicators: list[ForensicIndicator] = []
    all_regions: list[BoundingBox] = []

    # 1. Error Level Analysis (ELA)
    ela_rgb, ela_ratio, ela_mean, ela_regions = _compute_ela(rgb_img)
    ela_score = float(np.clip((ela_ratio - 1.55) * 42.0 + max(0.0, ela_mean - 21.0) * 2.2, 0.0, 100.0))
    ela_triggered = ela_ratio >= config.ELA_SUSPICIOUS_RATIO or ela_mean >= config.ELA_HIGH_MEAN
    indicators.append(
        ForensicIndicator(
            key="ela",
            name="Error Level Analysis (ELA)",
            score=round(ela_score, 1),
            triggered=ela_triggered,
            severity=_severity_from_score(ela_score) if ela_triggered else "info",
            summary=(
                f"Local compression residual ratio is {ela_ratio:.2f}× (mean diff {ela_mean:.1f}). "
                + (
                    "One or more regions show noticeably different JPEG compression residuals."
                    if ela_triggered
                    else "Compression levels appear broadly uniform across the card."
                )
            ),
            caveat="Multiple re-saves, screenshots, or glossy hologram glare can elevate ELA without tampering.",
            regions=ela_regions if ela_triggered else [],
        )
    )
    if ela_triggered:
        all_regions.extend(ela_regions)

    # 2. Local High-Frequency Noise Residual
    noise_rgb, noise_ratio, noise_regions = _compute_noise_inconsistency(bgr)
    noise_score = float(np.clip((noise_ratio - 1.55) * 45.0, 0.0, 100.0))
    noise_triggered = noise_ratio >= config.NOISE_LOCAL_RATIO_THRESHOLD
    indicators.append(
        ForensicIndicator(
            key="noise",
            name="Noise Consistency",
            score=round(noise_score, 1),
            triggered=noise_triggered,
            severity=_severity_from_score(noise_score) if noise_triggered else "info",
            summary=(
                f"Upper-tail to baseline noise ratio is {noise_ratio:.2f}×. "
                + (
                    "Localized noise differences suggest possible pasted or retouched areas."
                    if noise_triggered
                    else "Sensor/texture noise looks relatively consistent across card regions."
                )
            ),
            caveat="Sharp printed text, barcodes, and studio portraits naturally have different noise profiles.",
            regions=noise_regions if noise_triggered else [],
        )
    )
    if noise_triggered:
        all_regions.extend(noise_regions)

    # 3. Rectangular Splice / Seam Cue
    rect_count, seam_regions = _compute_splice_edge_indicator(bgr)
    seam_score = float(np.clip(rect_count * 26.0, 0.0, 100.0))
    seam_triggered = rect_count >= 1
    indicators.append(
        ForensicIndicator(
            key="edge_seam",
            name="Rectangular Seam / Overlay Cue",
            score=round(seam_score, 1),
            triggered=seam_triggered,
            severity=_severity_from_score(seam_score) if seam_triggered else "info",
            summary=(
                f"Detected {int(rect_count)} interior high-contrast rectangular region(s)."
                if seam_triggered
                else "No unusual interior rectangular patch seams detected."
            ),
            caveat="Legitimate photo boxes, stickers, QR codes, or lamination borders can appear as interior rectangles.",
            regions=seam_regions if seam_triggered else [],
        )
    )
    if seam_triggered:
        all_regions.extend(seam_regions)

    # 4. Copy-Move / Repeated Pattern Cue
    cm_matches, cm_regions = _compute_copy_move_indicator(bgr)
    cm_score = float(np.clip(max(0, cm_matches - 8) * 3.0, 0.0, 100.0))
    cm_triggered = cm_matches >= config.COPY_MOVE_MIN_MATCHES
    indicators.append(
        ForensicIndicator(
            key="copy_move",
            name="Copy-Move / Keypoint Repetition",
            score=round(cm_score, 1),
            triggered=cm_triggered,
            severity=_severity_from_score(cm_score) if cm_triggered else "info",
            summary=(
                f"Found {cm_matches} spatially separated matching keypoint pairs."
                if cm_triggered
                else f"Low keypoint repetition ({cm_matches} pairs)."
            ),
            caveat="Repeated card watermarks, guilloche patterns, and identical fonts often trigger benign matches.",
            regions=cm_regions if cm_triggered else [],
        )
    )
    if cm_triggered:
        all_regions.extend(cm_regions)

    # 5. Image Quality Check (informational / inconclusive guardrail)
    q_score = 0.0 if image_quality_ok else min(60.0, len(quality_issues) * 28.0)
    indicators.append(
        ForensicIndicator(
            key="quality",
            name="Image Quality & Capture Clarity",
            score=round(q_score, 1),
            triggered=not image_quality_ok,
            severity="medium" if not image_quality_ok else "info",
            summary=(
                f"Image quality acceptable ({w}×{h}, sharpness {blur_score:.1f}, brightness {brightness_mean:.1f})."
                if image_quality_ok
                else f"Capture quality concern: {', '.join(quality_issues)}. Results may be inconclusive."
            ),
            caveat="Poor capture quality weakens both OCR and forensic reliability — ask for a clearer rescan.",
        )
    )

    # Weighted aggregate indicator score (capped strictly; excludes quality blur penalty from forgery score)
    overall = (
        0.38 * ela_score
        + 0.30 * noise_score
        + 0.20 * seam_score
        + 0.12 * cm_score
    )
    # Give a modest boost when multiple distinct indicators trigger simultaneously
    triggered_tamper_count = sum([ela_triggered, noise_triggered, seam_triggered, cm_triggered])
    if triggered_tamper_count >= 2:
        overall = min(100.0, overall + 10.0 * (triggered_tamper_count - 1))

    # Down-weight certainty if image is severely degraded
    if not image_quality_ok and blur_score < config.BLUR_LOW_LAPLACIAN_VAR:
        overall = min(overall, 45.0)

    merged_regions = _merge_nearby_boxes(all_regions, max_boxes=8)
    annotated_rgb = _draw_annotated_overlay(rgb_img, merged_regions)

    report = ForensicReport(
        overall_indicator_score=round(float(overall), 1),
        image_quality_ok=image_quality_ok,
        blur_score=round(blur_score, 1),
        brightness_mean=round(brightness_mean, 1),
        resolution=f"{w}×{h}",
        indicators=indicators,
        suspicious_regions=merged_regions,
    )

    return ForensicOutput(
        report=report,
        ela_overlay_png=_pil_to_png_bytes(Image.fromarray(ela_rgb)),
        noise_map_png=_pil_to_png_bytes(Image.fromarray(noise_rgb)),
        annotated_overlay_png=_pil_to_png_bytes(Image.fromarray(annotated_rgb)),
    )
