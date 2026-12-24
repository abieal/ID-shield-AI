"""Security utilities: upload validation, image sanitization, and PII masking."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps, UnidentifiedImageError

import config

# Harden Pillow against decompression bombs
Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class UploadValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""


def sanitize_filename(filename: str, fallback: str = "id_scan.png") -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    if not filename:
        return fallback
    name = Path(filename.replace("\\", "/")).name
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).stem)[:64].strip("._") or "id_scan"
    ext = Path(name).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        ext = ".png"
    return f"{stem}{ext}"


def detect_magic_format(data: bytes) -> Optional[str]:
    """Verify actual binary file header bytes rather than trusting extensions."""
    if data.startswith(JPEG_MAGIC):
        return "JPEG"
    if data.startswith(PNG_MAGIC):
        return "PNG"
    return None


def validate_and_load_image(
    file_bytes: bytes,
    filename: str = "capture.png",
    claimed_mime: Optional[str] = None,
) -> tuple[Image.Image, bytes, str, str, str]:
    """Validate an uploaded or captured image and return a sanitized RGB image.

    Returns:
        (pil_rgb_image, clean_bytes_without_metadata, sanitized_filename, sha256_hex, detected_format)
    """
    if not file_bytes:
        raise UploadValidationError("The uploaded file is empty.")

    if len(file_bytes) > config.MAX_FILE_SIZE_BYTES:
        max_mb = config.MAX_FILE_SIZE_BYTES / (1024 * 1024)
        raise UploadValidationError(
            f"File exceeds the maximum allowed size of {max_mb:.1f} MB."
        )

    ext = Path(filename).suffix.lower()
    if ext and ext not in config.ALLOWED_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported file extension '{ext}'. Allowed: JPG, JPEG, PNG."
        )

    if claimed_mime and claimed_mime.lower() not in config.ALLOWED_MIME_TYPES:
        raise UploadValidationError(
            f"Unsupported MIME type '{claimed_mime}'. Allowed: image/jpeg, image/png."
        )

    magic_fmt = detect_magic_format(file_bytes)
    if magic_fmt is None:
        raise UploadValidationError(
            "Invalid image signature. File contents do not match a valid JPG or PNG image."
        )

    try:
        # First pass: structural integrity check
        with Image.open(io.BytesIO(file_bytes)) as probe:
            probe.verify()

        # Second pass: decode pixels and normalize EXIF orientation
        with Image.open(io.BytesIO(file_bytes)) as img:
            if img.format not in {"JPEG", "PNG"}:
                raise UploadValidationError(
                    f"Unsupported image format '{img.format}'. Allowed: JPEG, PNG."
                )
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
            rgb.load()
    except UploadValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadValidationError("Image exceeds safe pixel limits.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise UploadValidationError("The uploaded file is corrupted or unreadable.") from exc

    width, height = rgb.size
    if width < config.MIN_IMAGE_WIDTH or height < config.MIN_IMAGE_HEIGHT:
        raise UploadValidationError(
            f"Image resolution ({width}×{height}) is too low. "
            f"Minimum required: {config.MIN_IMAGE_WIDTH}×{config.MIN_IMAGE_HEIGHT}."
        )
    if width > config.MAX_IMAGE_WIDTH or height > config.MAX_IMAGE_HEIGHT:
        raise UploadValidationError(
            f"Image resolution ({width}×{height}) exceeds the maximum "
            f"({config.MAX_IMAGE_WIDTH}×{config.MAX_IMAGE_HEIGHT})."
        )

    # Re-encode without EXIF/GPS metadata for clean downstream processing
    out_buf = io.BytesIO()
    if magic_fmt == "JPEG":
        rgb.save(out_buf, format="JPEG", quality=95)
    else:
        rgb.save(out_buf, format="PNG")
    clean_bytes = out_buf.getvalue()

    sha256_hex = hashlib.sha256(file_bytes).hexdigest()
    safe_name = sanitize_filename(filename, fallback=f"id_scan.{magic_fmt.lower()}")
    return rgb, clean_bytes, safe_name, sha256_hex, magic_fmt


def mask_id_number(value: Optional[str]) -> Optional[str]:
    """Mask an ID number for audit logs and dashboard lists while preserving prefix/suffix."""
    if not value:
        return None
    clean = value.strip()
    if len(clean) <= 4:
        return "*" * max(len(clean) - 1, 1) + clean[-1:]
    visible_start = min(3, max(1, len(clean) // 4))
    visible_end = 2
    masked_len = max(2, len(clean) - visible_start - visible_end)
    return f"{clean[:visible_start]}{'*' * masked_len}{clean[-visible_end:]}"


def mask_name(value: Optional[str]) -> Optional[str]:
    """Mask personal names so dashboard summaries never expose full PII unnecessarily."""
    if not value:
        return None
    parts = [p for p in value.strip().split() if p]
    if not parts:
        return None
    masked_parts = []
    for part in parts:
        if len(part) <= 2:
            masked_parts.append(part[0] + "*")
        else:
            masked_parts.append(part[:2] + "*" * min(len(part) - 2, 5))
    return " ".join(masked_parts)


def redact_sensitive_text(text: str) -> str:
    """Redact potential emails, phone numbers, and API keys from error/log strings."""
    if not text:
        return ""
    text = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED_API_KEY]", text)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[REDACTED_EMAIL]", text)
    text = re.sub(r"\b\+?\d[\d\s\-]{8,}\d\b", "[REDACTED_PHONE]", text)
    return text
