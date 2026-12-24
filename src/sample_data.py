"""Synthetic sample registered identities and ID card image generator.

All sample identities are completely fictional for testing and hackathon demos.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import config
from src.database import count_identities, init_db, upsert_identity

SAMPLE_IDENTITIES: list[dict[str, str]] = [
    {
        "id_number": "NIU2026-0101",
        "full_name": "Aarav Sharma",
        "department": "Computer Science",
        "institution": "Northbridge Institute of Technology",
        "program_role": "B.Tech Student",
        "valid_until": "2028-06-30",
        "status": "active",
    },
    {
        "id_number": "NIU2026-0102",
        "full_name": "Maya Nair",
        "department": "Electronics Engineering",
        "institution": "Northbridge Institute of Technology",
        "program_role": "B.Tech Student",
        "valid_until": "2028-06-30",
        "status": "active",
    },
    {
        "id_number": "NIU2026-0103",
        "full_name": "Rohan Verma",
        "department": "Mechanical Engineering",
        "institution": "Northbridge Institute of Technology",
        "program_role": "M.Tech Student",
        "valid_until": "2027-05-31",
        "status": "active",
    },
    {
        "id_number": "NIU2025-0088",
        "full_name": "Elena Brooks",
        "department": "Biotechnology",
        "institution": "Northbridge Institute of Technology",
        "program_role": "Research Fellow",
        "valid_until": "2026-05-31",
        "status": "expired",
    },
    {
        "id_number": "NIU2024-0042",
        "full_name": "Daniel Okafor",
        "department": "Civil Engineering",
        "institution": "Northbridge Institute of Technology",
        "program_role": "B.Tech Student",
        "valid_until": "2027-06-30",
        "status": "revoked",
    },
    {
        "id_number": "NIU2026-0205",
        "full_name": "Priya Menon",
        "department": "Data Science",
        "institution": "Northbridge Institute of Technology",
        "program_role": "Faculty",
        "valid_until": "2029-12-31",
        "status": "active",
    },
    {
        "id_number": "NIU2026-0309",
        "full_name": "Lucas Chen",
        "department": "Cybersecurity",
        "institution": "Northbridge Institute of Technology",
        "program_role": "M.Tech Student",
        "valid_until": "2028-06-30",
        "status": "suspended",
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["DejaVuSans-Bold.ttf", "arialbd.ttf", "calibrib.ttf", "SegoeUIB.ttf"]
        if bold
        else ["DejaVuSans.ttf", "arial.ttf", "calibri.ttf", "SegoeUI.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_synthetic_portrait(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], seed: int) -> None:
    """Draw a clean vector-style synthetic portrait avatar inside the photo frame."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    bg_colors = [(222, 234, 246), (225, 240, 232), (238, 232, 245), (242, 236, 224)]
    skin_tones = [(226, 187, 155), (198, 149, 114), (240, 206, 180), (165, 118, 86)]
    shirt_colors = [(28, 63, 110), (35, 92, 74), (66, 56, 110), (94, 48, 56)]

    draw.rectangle(box, fill=bg_colors[seed % len(bg_colors)], outline=(45, 72, 112), width=3)

    cx = x1 + w // 2
    # Shoulders
    shirt = shirt_colors[seed % len(shirt_colors)]
    draw.ellipse([cx - int(w * 0.42), y1 + int(h * 0.62), cx + int(w * 0.42), y2 + int(h * 0.28)], fill=shirt)
    # Neck
    skin = skin_tones[seed % len(skin_tones)]
    draw.rectangle([cx - 16, y1 + int(h * 0.48), cx + 16, y1 + int(h * 0.66)], fill=skin)
    # Hair
    draw.ellipse([cx - int(w * 0.27), y1 + int(h * 0.14), cx + int(w * 0.27), y1 + int(h * 0.46)], fill=(38, 34, 34))
    # Head
    draw.ellipse([cx - int(w * 0.23), y1 + int(h * 0.2), cx + int(w * 0.23), y1 + int(h * 0.54)], fill=skin)
    # Minimal facial features
    eye_y = y1 + int(h * 0.34)
    draw.ellipse([cx - 22, eye_y, cx - 14, eye_y + 6], fill=(35, 35, 35))
    draw.ellipse([cx + 14, eye_y, cx + 22, eye_y + 6], fill=(35, 35, 35))
    draw.arc([cx - 16, y1 + int(h * 0.38), cx + 16, y1 + int(h * 0.47)], start=15, end=165, fill=(95, 55, 45), width=2)


def render_synthetic_id_card(
    id_number: str,
    full_name: str,
    department: str,
    institution: str = "Northbridge Institute of Technology",
    program_role: str = "B.Tech Student",
    valid_until: str = "2028-06-30",
    seed: int = 1,
    header_color: tuple[int, int, int] = (18, 52, 98),
) -> Image.Image:
    """Render a crisp synthetic campus ID card image (1000×630 RGB)."""
    width, height = 1000, 630
    img = Image.new("RGB", (width, height), (249, 251, 254))
    draw = ImageDraw.Draw(img)

    # Outer card border & subtle background accent stripe
    draw.rounded_rectangle([8, 8, width - 8, height - 8], radius=24, fill=(249, 251, 254), outline=(190, 204, 222), width=3)
    draw.rectangle([12, 12, width - 12, 138], fill=header_color)
    draw.rectangle([12, 138, width - 12, 150], fill=(224, 168, 46))

    # Footer bar
    draw.rectangle([12, height - 58, width - 12, height - 12], fill=(235, 241, 248))

    font_title = _load_font(33, bold=True)
    font_sub = _load_font(20, bold=False)
    font_label = _load_font(19, bold=True)
    font_value = _load_font(25, bold=False)
    font_name = _load_font(31, bold=True)
    font_small = _load_font(16, bold=False)

    # Header crest + text
    draw.ellipse([44, 34, 118, 108], fill=(224, 168, 46), outline=(255, 255, 255), width=3)
    draw.text((64, 53), "NI", fill=(18, 52, 98), font=_load_font(30, bold=True))
    draw.text((144, 38), institution, fill=(255, 255, 255), font=font_title)
    draw.text((144, 84), "OFFICIAL CAMPUS IDENTITY CARD  |  SYNTHETIC DEMO SAMPLE", fill=(214, 228, 246), font=font_sub)

    # Photo frame
    photo_box = (52, 195, 286, 480)
    _draw_synthetic_portrait(draw, photo_box, seed=seed)

    # Fields
    x_lbl = 335
    y = 198
    draw.text((x_lbl, y), "NAME", fill=(90, 108, 132), font=font_label)
    draw.text((x_lbl, y + 25), full_name, fill=(18, 30, 50), font=font_name)

    y += 88
    draw.text((x_lbl, y), "ID NUMBER", fill=(90, 108, 132), font=font_label)
    draw.text((x_lbl, y + 25), id_number, fill=(18, 52, 98), font=_load_font(28, bold=True))

    y += 82
    draw.text((x_lbl, y), "DEPARTMENT", fill=(90, 108, 132), font=font_label)
    draw.text((x_lbl, y + 25), department, fill=(28, 38, 54), font=font_value)

    y += 78
    draw.text((x_lbl, y), "ROLE / PROGRAM", fill=(90, 108, 132), font=font_label)
    draw.text((x_lbl, y + 25), program_role, fill=(28, 38, 54), font=font_value)

    draw.text((690, y), "VALID UNTIL", fill=(90, 108, 132), font=font_label)
    draw.text((690, y + 25), valid_until, fill=(28, 38, 54), font=font_value)

    # Synthetic barcode strip at bottom right
    bx = 735
    rng = np.random.default_rng(abs(hash(id_number)) % (2**32))
    for _ in range(44):
        bar_w = int(rng.choice([2, 3, 5]))
        draw.rectangle([bx, height - 48, bx + bar_w, height - 20], fill=(22, 32, 48))
        bx += bar_w + int(rng.choice([1, 2, 3]))
        if bx > 955:
            break

    draw.text((48, height - 43), "Authorized Campus Security Sample • For Verification Testing Only", fill=(70, 86, 108), font=font_small)
    return img


def _apply_tamper_simulation(base_img: Image.Image) -> Image.Image:
    """Create a visibly manipulated synthetic ID with mismatched compression, noise, & pasted box."""
    # First save cleanly at medium JPEG quality to establish base compression grid
    buf = io.BytesIO()
    base_img.save(buf, format="JPEG", quality=62)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    # Splice a pasted high-quality name patch + mismatched color/noise photo overlay
    draw = ImageDraw.Draw(img)
    patch = Image.new("RGB", (470, 62), (255, 255, 255))
    pd = ImageDraw.Draw(patch)
    pd.text((6, 10), "Vikram Mehta", fill=(10, 10, 10), font=_load_font(33, bold=True))
    # Inject noticeable synthetic high-frequency noise only inside the pasted patch
    rng = np.random.default_rng(42)
    patch_arr = np.array(patch, dtype=np.int16)
    noise = rng.integers(-18, 19, size=patch_arr.shape)
    patch_arr = np.clip(patch_arr + noise, 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(patch_arr), (332, 218))
    # Subtle hard seam rectangle
    draw.rectangle([332, 218, 802, 280], outline=(245, 245, 250), width=1)

    # Second pasted high-contrast photo patch with different noise/sharpness profile
    photo_patch = base_img.crop((52, 195, 286, 480))
    arr = np.array(photo_patch, dtype=np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.18 + 18, 0, 255)
    arr = np.clip(arr + rng.normal(0, 14, arr.shape), 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(arr), (56, 198))
    return img


def generate_sample_images(output_dir: Optional[Path] = None, force: bool = False) -> dict[str, Path]:
    """Generate genuine, unregistered, revoked, expired, manipulated, and blurry test IDs."""
    target_dir = Path(output_dir or config.SAMPLES_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {
        "genuine_active": target_dir / "sample_genuine_aarav.jpg",
        "genuine_faculty": target_dir / "sample_genuine_priya.jpg",
        "revoked_id": target_dir / "sample_revoked_daniel.jpg",
        "expired_id": target_dir / "sample_expired_elena.jpg",
        "unregistered_fake": target_dir / "sample_unregistered_unknown.jpg",
        "tampered_mismatch": target_dir / "sample_tampered_maya.jpg",
        "blurry_inconclusive": target_dir / "sample_blurry_rohan.jpg",
    }

    if not force and all(p.exists() for p in paths.values()):
        return paths

    # 1. Genuine active student
    render_synthetic_id_card(
        "NIU2026-0101", "Aarav Sharma", "Computer Science",
        "Northbridge Institute of Technology", "B.Tech Student", "2028-06-30", seed=1,
    ).save(paths["genuine_active"], format="JPEG", quality=92)

    # 2. Genuine faculty
    render_synthetic_id_card(
        "NIU2026-0205", "Priya Menon", "Data Science",
        "Northbridge Institute of Technology", "Faculty", "2029-12-31", seed=3,
        header_color=(24, 78, 72),
    ).save(paths["genuine_faculty"], format="JPEG", quality=92)

    # 3. Revoked ID in registry
    render_synthetic_id_card(
        "NIU2024-0042", "Daniel Okafor", "Civil Engineering",
        "Northbridge Institute of Technology", "B.Tech Student", "2027-06-30", seed=2,
    ).save(paths["revoked_id"], format="JPEG", quality=92)

    # 4. Expired ID
    render_synthetic_id_card(
        "NIU2025-0088", "Elena Brooks", "Biotechnology",
        "Northbridge Institute of Technology", "Research Fellow", "2026-05-31", seed=0,
    ).save(paths["expired_id"], format="JPEG", quality=92)

    # 5. Unregistered / fake ID number
    render_synthetic_id_card(
        "FAKE9999-8888", "Jordan Blake", "Quantum Physics",
        "Apex Global University", "Visitor", "2030-12-31", seed=2,
        header_color=(110, 42, 42),
    ).save(paths["unregistered_fake"], format="JPEG", quality=92)

    # 6. Tampered card (valid ID number NIU2026-0102 but altered name + pasted noise/ELA patches)
    base_maya = render_synthetic_id_card(
        "NIU2026-0102", "Maya Nair", "Electronics Engineering",
        "Northbridge Institute of Technology", "B.Tech Student", "2028-06-30", seed=1,
    )
    _apply_tamper_simulation(base_maya).save(paths["tampered_mismatch"], format="JPEG", quality=98)

    # 7. Blurry / low quality image (demonstrates inconclusive / suspicious handling)
    base_rohan = render_synthetic_id_card(
        "NIU2026-0103", "Rohan Verma", "Mechanical Engineering",
        "Northbridge Institute of Technology", "M.Tech Student", "2027-05-31", seed=0,
    )
    base_rohan.filter(ImageFilter.GaussianBlur(radius=5.2)).save(
        paths["blurry_inconclusive"], format="JPEG", quality=75
    )

    return paths


def seed_sample_database(db_path: Optional[Path] = None, force: bool = False) -> int:
    """Seed SQLite with fictional registered IDs if empty (or when forced)."""
    init_db(db_path)
    if not force and count_identities(db_path) > 0:
        return 0
    inserted = 0
    for rec in SAMPLE_IDENTITIES:
        upsert_identity(**rec, db_path=db_path)
        inserted += 1
    return inserted


def bootstrap_demo_assets(db_path: Optional[Path] = None) -> dict[str, Any]:
    """Ensure schema, sample identities, and synthetic test images exist."""
    init_db(db_path)
    seeded = seed_sample_database(db_path)
    sample_paths = generate_sample_images()
    return {"seeded_count": seeded, "sample_paths": sample_paths}


if __name__ == "__main__":
    info = bootstrap_demo_assets()
    print(f"Bootstrapped DB (seeded {info['seeded_count']} records) and {len(info['sample_paths'])} sample images.")
