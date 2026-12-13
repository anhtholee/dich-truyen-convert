from __future__ import annotations

from app.prompt_profiles.base import (
    GENRE_LABELS,
    SOURCE_LANG_LABELS,
    ParsedChunk,
    PromptPayload,
    PromptProfile,
    extract_tag,
    strip_think_tags,
)
from app.prompt_profiles.compact import CompactLocalLLMProfile
from app.prompt_profiles.hunyuan import (
    HUNYUAN_COMMON_ZH_TERMS,
    HUNYUAN_GENRE_PRONOUN_PAIRS,
    HunyuanMTProfile,
    build_polish_prompt,
)
from app.prompt_profiles.literary import LiteraryLLMProfile
from app.prompt_profiles.notes import (
    filter_custom_notes_for_text,
    filter_terminology_for_text,
    parse_terminology_pairs,
)

PROMPT_PROFILES: dict[str, PromptProfile] = {
    LiteraryLLMProfile.name: LiteraryLLMProfile(),
    CompactLocalLLMProfile.name: CompactLocalLLMProfile(),
    HunyuanMTProfile.name: HunyuanMTProfile(),
}


def register_prompt_profile(profile: PromptProfile) -> None:
    """Register a custom PromptProfile by name so new model families scale without changing transport code."""
    PROMPT_PROFILES[profile.name] = profile


def get_prompt_profile(name: str = "literary_llm") -> PromptProfile:
    """Look up a PromptProfile by name, defaulting to 'literary_llm'."""
    return PROMPT_PROFILES.get(name) or PROMPT_PROFILES["literary_llm"]


__all__ = [
    "GENRE_LABELS",
    "HUNYUAN_COMMON_ZH_TERMS",
    "HUNYUAN_GENRE_PRONOUN_PAIRS",
    "PROMPT_PROFILES",
    "SOURCE_LANG_LABELS",
    "CompactLocalLLMProfile",
    "HunyuanMTProfile",
    "LiteraryLLMProfile",
    "ParsedChunk",
    "PromptPayload",
    "PromptProfile",
    "build_polish_prompt",
    "extract_tag",
    "filter_custom_notes_for_text",
    "filter_terminology_for_text",
    "get_prompt_profile",
    "parse_terminology_pairs",
    "register_prompt_profile",
    "strip_think_tags",
]
