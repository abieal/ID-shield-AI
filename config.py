"""Central configuration for ID Shield.

Loads secrets and runtime settings from environment variables / `.env`.
API keys are never hardcoded or exposed to the UI layer.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent
ENV_PATH: Path = BASE_DIR / ".env"

if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=False)
else:
    load_dotenv(override=False)

DATA_DIR: Path = BASE_DIR / "data"
SAMPLES_DIR: Path = DATA_DIR / "samples"
DB_PATH: Path = Path(os.getenv("ID_SHIELD_DB_PATH", str(DATA_DIR / "id_shield.db")))

# Ensure required runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

# Upload & image validation limits
ALLOWED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png"}
ALLOWED_MIME_TYPES: set[str] = {"image/jpeg", "image/png"}
MAX_FILE_SIZE_BYTES: int = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
MIN_IMAGE_WIDTH: int = 200
MIN_IMAGE_HEIGHT: int = 120
MAX_IMAGE_WIDTH: int = 6000
MAX_IMAGE_HEIGHT: int = 6000
MAX_IMAGE_PIXELS: int = 25_000_000  # decompression bomb guard

# Gemini Vision settings (read-only from environment)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
GEMINI_ENABLED: bool = os.getenv("ENABLE_GEMINI", "true").strip().lower() in {"1", "true", "yes", "on"}
GEMINI_TIMEOUT_SECONDS: int = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))

# Image forensic indicator thresholds (heuristic indicators ONLY — never proof alone)
ELA_JPEG_QUALITY: int = 90
ELA_SUSPICIOUS_RATIO: float = 2.4        # p98-block vs textured-baseline ELA energy ratio
ELA_HIGH_MEAN: float = 26.0              # mean amplified ELA difference
BLUR_LOW_LAPLACIAN_VAR: float = 45.0     # very blurry image -> low confidence / inconclusive
NOISE_LOCAL_RATIO_THRESHOLD: float = 2.35 # local high-frequency noise mismatch ratio
EDGE_BOX_DENSITY_THRESHOLD: float = 2.4  # unusual sharp rectangular splice cue
COPY_MOVE_MIN_MATCHES: int = 18          # ORB self-match cluster threshold

# Risk fusion thresholds (0–100)
RISK_SUSPICIOUS_THRESHOLD: int = 28
RISK_FAKE_THRESHOLD: int = 68

# App metadata
APP_NAME: str = "ID Shield"
APP_VERSION: str = "1.0.0"
APP_TAGLINE: str = "AI-Assisted ID Card Verification & Tampering Triage"


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key without logging or exposing it."""
    return os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()


def is_gemini_available() -> bool:
    """Return True when Gemini analysis is enabled and an API key is configured."""
    return GEMINI_ENABLED and bool(get_gemini_api_key())
