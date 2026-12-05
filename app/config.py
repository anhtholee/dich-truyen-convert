from __future__ import annotations

import os
from pathlib import Path
from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "jobs.db"
STATIC_DIR = BASE_DIR / "static"
SKILL_PATH = BASE_DIR / "dich_truyen.md"

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "gemini")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gemini-2.5-flash")
DEFAULT_BASE_URL = os.getenv("DEFAULT_BASE_URL", "")
GEMINI_THINKING_LEVEL = (os.getenv("GEMINI_THINKING_LEVEL", "minimal") or "minimal").strip().lower()
VALID_GEMINI_THINKING_LEVELS = {"minimal", "low", "medium", "high", "xhigh"}
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
PORT = int(os.getenv("PORT", "8000"))

MAX_CHUNK_CHARS = 10000
MAX_CHUNK_CHARS_ZH = 5000
MAX_GLOSSARY_ENTRIES = 60
MAX_RETRIES = 5
TEXT_TRANSLATION_MAX_WORDS = int(os.getenv("TEXT_TRANSLATION_MAX_WORDS", "5000") or "5000")


def get_max_chunk_chars(source_lang: str) -> int:
    """Return optimal max chunk size in chars for the detected source language."""
    return MAX_CHUNK_CHARS_ZH if source_lang == "zh" else MAX_CHUNK_CHARS


def _read_env_var(name: str, default: str = "") -> str:
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        val = (dotenv_values(env_file).get(name) or "").strip()
        if val:
            return val
    return (os.getenv(name, "") or default or "").strip()


def get_env_ai_config() -> tuple[str, str, str]:
    """Resolve (provider, model, base_url) dynamically from .env or process env."""
    provider = _read_env_var("DEFAULT_PROVIDER", DEFAULT_PROVIDER) or "gemini"
    default_model = DEFAULT_MODEL or ("gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini")
    model = _read_env_var("DEFAULT_MODEL", default_model) or default_model
    base_url = _read_env_var("DEFAULT_BASE_URL", DEFAULT_BASE_URL)
    return provider, model, base_url


def get_env_api_key(provider: str) -> str:
    """Resolve API key dynamically from .env (if edited after startup) or process env."""
    env_var = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    fallback = GEMINI_API_KEY if provider == "gemini" else OPENAI_API_KEY
    return _read_env_var(env_var, fallback)


def get_gemini_thinking_level() -> str:
    """Resolve Gemini thinking level from .env or process env, defaulting to 'minimal'."""
    level = _read_env_var("GEMINI_THINKING_LEVEL", GEMINI_THINKING_LEVEL).lower()
    if level in VALID_GEMINI_THINKING_LEVELS:
        return level
    return "minimal"


def get_text_translation_max_words() -> int:
    """Resolve max word/CJK-character limit for quick text translation."""
    raw = _read_env_var("TEXT_TRANSLATION_MAX_WORDS", str(TEXT_TRANSLATION_MAX_WORDS))
    try:
        val = int(raw)
        if val > 0:
            return val
    except ValueError:
        pass
    return 5000


def load_skill_rules() -> str:
    """Load translation & editing instructions from dich_truyen.md if present."""
    if SKILL_PATH.exists():
        return SKILL_PATH.read_text(encoding="utf-8", errors="replace").strip()
    return ""
