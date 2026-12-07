from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional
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
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
HUNYUAN_MODEL = os.getenv("HUNYUAN_MODEL", "demonbyron/HY-MT1.5-1.8B")
HUNYUAN_7B_MODEL = os.getenv("HUNYUAN_7B_MODEL", "demonbyron/HY-MT1.5-7B:latest")
GEMMA_LOCAL_MODEL = os.getenv("GEMMA_LOCAL_MODEL", "gemma3:4b")
GEMMA4_E2B_MODEL = os.getenv("GEMMA4_E2B_MODEL", "gemma4:e2b")
GEMMA4_E4B_MODEL = os.getenv("GEMMA4_E4B_MODEL", "gemma4:e4b")
GEMMA4_12B_MODEL = os.getenv("GEMMA4_12B_MODEL", "gemma4:12b")
VALID_POLISH_MODES = {"gemma3_4b", "gemma4_e2b", "gemma4_e4b", "gemma4_12b", "default"}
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

OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180") or "180")
OLLAMA_STALL_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_STALL_TIMEOUT_SECONDS", "60") or "60")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048") or "2048")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
OLLAMA_NUM_THREADS_RAW = os.getenv("OLLAMA_NUM_THREADS", "")
OLLAMA_CHUNK_SCALE = float(os.getenv("OLLAMA_CHUNK_SCALE", "1.0") or "1.0")
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.15") or "0.15")
OLLAMA_TOP_P = float(os.getenv("OLLAMA_TOP_P", "0.6") or "0.6")
OLLAMA_TOP_K = int(os.getenv("OLLAMA_TOP_K", "20") or "20")
OLLAMA_REPEAT_PENALTY = float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.08") or "1.08")
OLLAMA_SEED = int(os.getenv("OLLAMA_SEED", "42") or "42")


def _clamp_float(raw: str, default: float, min_val: float, max_val: Optional[float] = None) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = default
    if val < min_val:
        val = min_val
    if max_val is not None and val > max_val:
        val = max_val
    return val


def _clamp_int(raw: str, default: int, min_val: int, max_val: Optional[int] = None) -> int:
    try:
        val = int(float(raw))
    except (TypeError, ValueError):
        val = default
    if val < min_val:
        val = min_val
    if max_val is not None and val > max_val:
        val = max_val
    return val


def get_ollama_runtime_config() -> dict[str, Any]:
    """Resolve dynamic Ollama runtime settings from .env or process env."""
    timeout_seconds = _clamp_float(
        _read_env_var("OLLAMA_TIMEOUT_SECONDS", str(OLLAMA_TIMEOUT_SECONDS)),
        OLLAMA_TIMEOUT_SECONDS,
        15.0,
    )
    stall_timeout_seconds = _clamp_float(
        _read_env_var("OLLAMA_STALL_TIMEOUT_SECONDS", str(OLLAMA_STALL_TIMEOUT_SECONDS)),
        OLLAMA_STALL_TIMEOUT_SECONDS,
        10.0,
    )
    num_ctx = _clamp_int(
        _read_env_var("OLLAMA_NUM_CTX", str(OLLAMA_NUM_CTX)),
        OLLAMA_NUM_CTX,
        512,
    )
    keep_alive = _read_env_var("OLLAMA_KEEP_ALIVE", OLLAMA_KEEP_ALIVE) or "10m"

    raw_threads = _read_env_var("OLLAMA_NUM_THREADS", OLLAMA_NUM_THREADS_RAW)
    num_threads: Optional[int] = None
    if raw_threads:
        try:
            parsed_threads = int(raw_threads)
            if parsed_threads > 0:
                num_threads = parsed_threads
        except ValueError:
            pass

    chunk_scale = _clamp_float(
        _read_env_var("OLLAMA_CHUNK_SCALE", str(OLLAMA_CHUNK_SCALE)),
        OLLAMA_CHUNK_SCALE,
        0.25,
        4.0,
    )
    temperature = _clamp_float(
        _read_env_var("OLLAMA_TEMPERATURE", str(OLLAMA_TEMPERATURE)),
        OLLAMA_TEMPERATURE,
        0.0,
        2.0,
    )
    top_p = _clamp_float(
        _read_env_var("OLLAMA_TOP_P", str(OLLAMA_TOP_P)),
        OLLAMA_TOP_P,
        0.05,
        1.0,
    )
    top_k = _clamp_int(
        _read_env_var("OLLAMA_TOP_K", str(OLLAMA_TOP_K)),
        OLLAMA_TOP_K,
        1,
        200,
    )
    repeat_penalty = _clamp_float(
        _read_env_var("OLLAMA_REPEAT_PENALTY", str(OLLAMA_REPEAT_PENALTY)),
        OLLAMA_REPEAT_PENALTY,
        1.0,
        2.0,
    )
    seed_val = _clamp_int(
        _read_env_var("OLLAMA_SEED", str(OLLAMA_SEED)),
        OLLAMA_SEED,
        -1,
    )
    seed: Optional[int] = seed_val if seed_val >= 0 else None

    return {
        "timeout_seconds": timeout_seconds,
        "stall_timeout_seconds": stall_timeout_seconds,
        "num_ctx": num_ctx,
        "keep_alive": keep_alive,
        "num_threads": num_threads,
        "chunk_scale": chunk_scale,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repeat_penalty": repeat_penalty,
        "seed": seed,
    }


def is_local_ollama_url(base_url: str) -> bool:
    """Return True when base_url targets a local/Docker Ollama instance."""
    clean = (base_url or "").strip().lower()
    if not clean:
        return False
    return any(tok in clean for tok in ("localhost", "127.0.0.1", "::1", "host.docker.internal", ":11434"))


def get_ollama_native_chat_url(base_url: str) -> str:
    """Derive Ollama's native /api/chat endpoint from OLLAMA_BASE_URL (with or without /v1)."""
    clean = (base_url or "").strip().rstrip("/")
    if not clean:
        return "http://localhost:11434/api/chat"
    if clean.endswith("/v1"):
        clean = clean[:-3].rstrip("/")
    elif clean.endswith("/api/chat"):
        return clean
    elif clean.endswith("/api"):
        return f"{clean}/chat"
    return f"{clean}/api/chat"


def get_max_chunk_chars(source_lang: str, model_spec: Optional[dict[str, Any]] = None) -> int:
    """Return optimal max chunk size in chars for the detected source language and model."""
    if model_spec:
        if source_lang == "zh" and model_spec.get("max_chunk_chars_zh"):
            return int(model_spec["max_chunk_chars_zh"])
        if model_spec.get("max_chunk_chars"):
            return int(model_spec["max_chunk_chars"])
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


def get_model_presets(env_ai_config: Optional[tuple[str, str, str]] = None) -> list[dict[str, Any]]:
    """Return the available translation model presets (configured via backend/.env)."""
    env_provider, env_model, env_base_url = env_ai_config or get_env_ai_config()
    ollama_url = _read_env_var("OLLAMA_BASE_URL", OLLAMA_BASE_URL) or "http://localhost:11434/v1"
    hunyuan_model = _read_env_var("HUNYUAN_MODEL", HUNYUAN_MODEL) or "demonbyron/HY-MT1.5-1.8B"
    hunyuan_7b_model = _read_env_var("HUNYUAN_7B_MODEL", HUNYUAN_7B_MODEL) or "demonbyron/HY-MT1.5-7B:latest"
    gemma_model = _read_env_var("GEMMA_LOCAL_MODEL", GEMMA_LOCAL_MODEL) or "gemma3:4b"
    gemma4_e2b_model = _read_env_var("GEMMA4_E2B_MODEL", GEMMA4_E2B_MODEL) or "gemma4:e2b"
    gemma4_e4b_model = _read_env_var("GEMMA4_E4B_MODEL", GEMMA4_E4B_MODEL) or "gemma4:e4b"
    gemma4_12b_model = _read_env_var("GEMMA4_12B_MODEL", GEMMA4_12B_MODEL) or "gemma4:12b"
    ollama_cfg = get_ollama_runtime_config()
    scale = ollama_cfg["chunk_scale"]
    ollama_sampling: dict[str, Any] = {
        "temperature": ollama_cfg["temperature"],
        "top_p": ollama_cfg["top_p"],
        "top_k": ollama_cfg["top_k"],
        "repeat_penalty": ollama_cfg["repeat_penalty"],
    }
    if ollama_cfg["seed"] is not None:
        ollama_sampling["seed"] = ollama_cfg["seed"]

    def _scaled_chars(base: int) -> int:
        return max(200, int(round(base * scale)))

    default_label = (
        f"Gemini ({env_model})"
        if env_provider == "gemini"
        else f"Mặc định ({env_model})"
    )

    return [
        {
            "id": "default",
            "label": default_label,
            "provider": env_provider,
            "model": env_model,
            "base_url": env_base_url,
            "prompt_profile": "literary_llm",
            "supported_source_langs": ["auto", "vi_convert", "zh", "en"],
            "supports_genre": True,
            "supports_footnotes": True,
            "supports_glossary_extraction": True,
            "max_chunk_chars": MAX_CHUNK_CHARS,
            "max_chunk_chars_zh": MAX_CHUNK_CHARS_ZH,
            "sampling_options": dict(ollama_sampling) if (env_provider != "gemini" and is_local_ollama_url(env_base_url)) else {"temperature": 0.35},
            "hint": "",
        },
        {
            "id": "gemma3_4b",
            "label": f"Gemma 3 4B — Ollama Local ({gemma_model})",
            "provider": "openai_compatible",
            "model": gemma_model,
            "base_url": ollama_url,
            "prompt_profile": "compact_local_llm",
            "is_local_ollama": True,
            "supported_source_langs": ["auto", "vi_convert", "zh", "en"],
            "supports_genre": True,
            "supports_footnotes": False,
            "supports_glossary_extraction": False,
            "max_chunk_chars": _scaled_chars(1500),
            "max_chunk_chars_zh": _scaled_chars(1000),
            "sampling_options": dict(ollama_sampling),
            "hint": "Chạy local qua Ollama (prompt gọn, tốc độ cao) — hỗ trợ Convert Hán Việt, Tiếng Trung gốc và Tiếng Anh.",
        },
        {
            "id": "gemma4_e2b",
            "label": f"Gemma 4 E2B — Ollama Local ({gemma4_e2b_model})",
            "provider": "openai_compatible",
            "model": gemma4_e2b_model,
            "base_url": ollama_url,
            "prompt_profile": "compact_local_llm",
            "is_local_ollama": True,
            "supported_source_langs": ["auto", "vi_convert", "zh", "en"],
            "supports_genre": True,
            "supports_footnotes": False,
            "supports_glossary_extraction": False,
            "max_chunk_chars": _scaled_chars(1500),
            "max_chunk_chars_zh": _scaled_chars(1000),
            "sampling_options": {**ollama_sampling, "think": False},
            "hint": "Chạy local qua Ollama (Gemma 4 E2B nhẹ & nhanh, tắt thinking) — hỗ trợ Convert Hán Việt, Tiếng Trung gốc, Tiếng Anh và dùng làm Pass 2 cho HY-MT1.5.",
        },
        {
            "id": "gemma4_e4b",
            "label": f"Gemma 4 E4B — Ollama Local ({gemma4_e4b_model})",
            "provider": "openai_compatible",
            "model": gemma4_e4b_model,
            "base_url": ollama_url,
            "prompt_profile": "compact_local_llm",
            "is_local_ollama": True,
            "supported_source_langs": ["auto", "vi_convert", "zh", "en"],
            "supports_genre": True,
            "supports_footnotes": False,
            "supports_glossary_extraction": False,
            "max_chunk_chars": _scaled_chars(1500),
            "max_chunk_chars_zh": _scaled_chars(1000),
            "sampling_options": {**ollama_sampling, "think": False},
            "hint": "Chạy local qua Ollama (Gemma 4 E4B chất lượng cao hơn E2B, tắt thinking) — hỗ trợ Convert Hán Việt, Tiếng Trung gốc, Tiếng Anh và dùng làm Pass 2 cho HY-MT1.5.",
        },
        {
            "id": "gemma4_12b",
            "label": f"Gemma 4 12B — Ollama Local ({gemma4_12b_model}) (khuyên dùng GPU)",
            "provider": "openai_compatible",
            "model": gemma4_12b_model,
            "base_url": ollama_url,
            "prompt_profile": "compact_local_llm",
            "is_local_ollama": True,
            "supported_source_langs": ["auto", "vi_convert", "zh", "en"],
            "supports_genre": True,
            "supports_footnotes": False,
            "supports_glossary_extraction": False,
            "max_chunk_chars": _scaled_chars(1200),
            "max_chunk_chars_zh": _scaled_chars(800),
            "sampling_options": {**ollama_sampling, "think": False},
            "hint": "Chạy local qua Ollama (Gemma 4 12B chất lượng cao, tắt thinking; khuyên dùng GPU) — hỗ trợ Convert Hán Việt, Tiếng Trung gốc, Tiếng Anh và dùng làm Pass 2 cho HY-MT1.5.",
        },
        {
            "id": "hy_mt_1_5",
            "label": f"Hunyuan MT 1.5 1.8B — Ollama Local ({hunyuan_model})",
            "provider": "openai_compatible",
            "model": hunyuan_model,
            "base_url": ollama_url,
            "prompt_profile": "hunyuan_mt",
            "is_local_ollama": True,
            "supported_source_langs": ["auto", "zh", "en"],
            "supports_genre": True,
            "supports_footnotes": False,
            "supports_glossary_extraction": False,
            "max_chunk_chars": _scaled_chars(1000),
            "max_chunk_chars_zh": _scaled_chars(800),
            "sampling_options": dict(ollama_sampling),
            "hint": "Chạy local qua Ollama — chỉ hỗ trợ Tiếng Trung gốc & Tiếng Anh; tự khóa đại từ theo thể loại cổ trang/tiên hiệp, khóa tên bằng 'Gốc = Tên Việt', có thể bật Pass 2 để chỉnh danh xưng linh hoạt.",
        },
        {
            "id": "hy_mt_1_5_7b",
            "label": f"Hunyuan MT 1.5 7B — Ollama Local ({hunyuan_7b_model}) (chậm trên CPU)",
            "provider": "openai_compatible",
            "model": hunyuan_7b_model,
            "base_url": ollama_url,
            "prompt_profile": "hunyuan_mt",
            "is_local_ollama": True,
            "supported_source_langs": ["auto", "zh", "en"],
            "supports_genre": True,
            "supports_footnotes": False,
            "supports_glossary_extraction": False,
            "max_chunk_chars": _scaled_chars(700),
            "max_chunk_chars_zh": _scaled_chars(500),
            "sampling_options": dict(ollama_sampling),
            "hint": "Chạy local qua Ollama — bản 7B chất lượng cao hơn (khuyên dùng GPU, chậm trên CPU), chỉ hỗ trợ Tiếng Trung gốc & Tiếng Anh; khóa tên bằng 'Gốc = Tên Việt', hỗ trợ Pass 2 chỉnh danh xưng.",
        },
    ]


def get_public_model_presets(env_ai_config: Optional[tuple[str, str, str]] = None) -> list[dict[str, Any]]:
    """Return UI-safe model metadata (no API keys or internal URLs exposed)."""
    return [
        {
            "id": p["id"],
            "label": p["label"],
            "prompt_profile": p["prompt_profile"],
            "supported_source_langs": list(p["supported_source_langs"]),
            "supports_genre": bool(p["supports_genre"]),
            "supports_footnotes": bool(p["supports_footnotes"]),
            "hint": p["hint"],
        }
        for p in get_model_presets(env_ai_config=env_ai_config)
    ]


def resolve_model_preset(
    preset_id: Optional[str] = None,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    env_ai_config: Optional[tuple[str, str, str]] = None,
) -> dict[str, Any]:
    """Resolve a full model specification from a preset id or legacy provider/model override."""
    presets = get_model_presets(env_ai_config=env_ai_config)
    by_id = {p["id"]: p for p in presets}

    def _apply_explicit_overrides(spec: dict[str, Any]) -> dict[str, Any]:
        out = dict(spec)
        if provider and provider.strip():
            out["provider"] = provider.strip()
        if model and model.strip():
            out["model"] = model.strip()
        if base_url is not None:
            out["base_url"] = base_url.strip()
        return out

    if preset_id and preset_id in by_id:
        spec = dict(by_id[preset_id])
        if preset_id == "default" and (provider or model or base_url is not None):
            eff_model = (model or "").strip().lower()
            if "hy-mt" in eff_model or "hunyuan" in eff_model:
                spec = dict(by_id["hy_mt_1_5"])
                return _apply_explicit_overrides(spec)
            return _apply_explicit_overrides(spec)
        return spec

    if model:
        model_lc = model.strip().lower()
        for p in presets:
            if p["model"].strip().lower() == model_lc and (not provider or p["provider"] == provider):
                return dict(p)

    if provider or model or base_url is not None:
        eff_model = (model or "").strip().lower()
        base = dict(by_id["hy_mt_1_5"] if ("hy-mt" in eff_model or "hunyuan" in eff_model) else by_id["default"])
        return _apply_explicit_overrides(base)

    return dict(by_id["default"])


def load_skill_rules() -> str:
    """Load translation & editing instructions from dich_truyen.md if present."""
    if SKILL_PATH.exists():
        return SKILL_PATH.read_text(encoding="utf-8", errors="replace").strip()
    return ""
