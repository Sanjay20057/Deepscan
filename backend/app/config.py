"""All settings in one place. Every value can be overridden with an environment
variable (or a line in backend/.env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


MODELS_DIR = Path(os.getenv("MODELS_DIR", BACKEND_DIR / "models"))
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", BACKEND_DIR.parent / "frontend"))
TEMP_DIR = Path(os.getenv("TEMP_DIR", "/tmp/deepscan"))

MAX_IMAGE_MB = _int("MAX_IMAGE_MB", 50)
MAX_VIDEO_MB = _int("MAX_VIDEO_MB", 500)

DEFAULT_THRESHOLD = _float("DEFAULT_THRESHOLD", 0.50)
DEFAULT_FRAMES = _int("DEFAULT_FRAMES", 32)
MAX_FRAMES = _int("MAX_FRAMES", 64)
MAX_IMAGE_SIDE = _int("MAX_IMAGE_SIDE", 2048)

# How many scans may run at the same time. On a free 2-CPU Space keep this at 1:
# extra requests wait in a queue instead of fighting for memory and crashing.
MAX_CONCURRENT_JOBS = _int("MAX_CONCURRENT_JOBS", 1)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
# Llama 3.x models were retired by Groq in August 2026; GPT-OSS is the
# replacement Groq recommends. First model is tried first.
GROQ_MODELS = [m.strip() for m in os.getenv(
    "GROQ_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b").split(",") if m.strip()]

# Fair-use limits per visitor (per IP address), so one person can't use up your
# Groq key or block the free Space. 0 turns a limit off.
EXPLAIN_PER_HOUR = _int("EXPLAIN_PER_HOUR", 30)     # explanations + questions
SCANS_PER_HOUR = _int("SCANS_PER_HOUR", 60)
EXPLAIN_PER_DAY_TOTAL = _int("EXPLAIN_PER_DAY_TOTAL", 1500)   # all visitors together (Groq free tier safety)

ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

TEMP_DIR.mkdir(parents=True, exist_ok=True)
