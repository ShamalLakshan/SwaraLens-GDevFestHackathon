"""Global configuration for Swara Lens."""

import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _is_placeholder_key(val: str) -> bool:
    low = val.lower()
    return (
        not val
        or low.endswith("_here")
        or low.startswith("your_")
        or "placeholder" in low
        or "example" in low
    )


def load_api_keys() -> List[str]:
    """Collect all configured Gemini API keys from environment variables."""
    keys: List[str] = []

    # 1. Comma, semicolon, or newline-separated list in GEMINI_API_KEYS
    raw_keys = os.getenv("GEMINI_API_KEYS", "")
    if raw_keys:
        for part in raw_keys.replace(";", ",").replace("\n", ",").split(","):
            clean = part.strip()
            if not _is_placeholder_key(clean) and clean not in keys:
                keys.append(clean)

    # 2. Standard single key variables
    for var in ["GEMINI_API_KEY", "GOOGLE_API_KEY"]:
        val = os.getenv(var, "").strip()
        if not _is_placeholder_key(val) and val not in keys:
            keys.append(val)

    # 3. Numbered keys: GEMINI_API_KEY_1, GEMINI_API_KEY_2, etc.
    numbered_keys = []
    for k, v in os.environ.items():
        if k.startswith("GEMINI_API_KEY_") and v.strip():
            try:
                idx = int(k.split("GEMINI_API_KEY_")[-1])
                numbered_keys.append((idx, v.strip()))
            except ValueError:
                pass
    for _, key_val in sorted(numbered_keys, key=lambda x: x[0]):
        if not _is_placeholder_key(key_val) and key_val not in keys:
            keys.append(key_val)

    return keys


# Gemini API Keys (Pool of primary + fallback keys)
GEMINI_API_KEYS = load_api_keys()
GEMINI_API_KEY = GEMINI_API_KEYS[0] if GEMINI_API_KEYS else ""

GEMINI_FLASH_MODEL = os.getenv("GEMINI_FLASH_MODEL", "gemini-2.5-flash")
GEMINI_PRO_MODEL = os.getenv("GEMINI_PRO_MODEL", "gemini-2.5-flash")

# Agentic Pipeline Settings
MAX_REPAIR_RETRIES = int(os.getenv("MAX_REPAIR_RETRIES", "2"))
VOTING_SAMPLE_COUNT = int(os.getenv("VOTING_SAMPLE_COUNT", "3"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))

# Audio Synthesis Settings
DEFAULT_TONIC = "C"
DEFAULT_TEMPO_BPM = 80
AUDIO_SAMPLE_RATE = 44100

# Paths
RULES_PATH = BASE_DIR / "rules" / "rules.yaml"
TAALS_PATH = BASE_DIR / "rules" / "taals.yaml"
CACHE_DIR = BASE_DIR / ".cache"
DEV_DATA_DIR = BASE_DIR / "data" / "dev"
TEST_DATA_DIR = BASE_DIR / "data" / "test"
EVAL_RESULTS_DIR = BASE_DIR / "eval" / "results"

# Ensure directories exist
CACHE_DIR.mkdir(parents=True, exist_ok=True)
EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
