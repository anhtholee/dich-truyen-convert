from __future__ import annotations

import re
from bs4 import BeautifulSoup


def normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines while keeping paragraph breaks."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"[ \t\u3000]+", " ", line).strip() for line in text.split("\n")]
    cleaned_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def html_to_text(html_content: str) -> str:
    """Convert HTML fragment to clean plain text preserving paragraph boundaries."""
    if not html_content:
        return ""
    soup = BeautifulSoup(html_content, "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    block_tags = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "tr"}
    for tag in soup.find_all(block_tags):
        tag.append("\n")
    text = soup.get_text()
    return normalize_text(text)


def is_likely_toc_only(title: str, content: str) -> bool:
    """Heuristic to skip empty or cover/metadata-only TOC entries."""
    stripped = content.strip()
    if len(stripped) < 40:
        return True
    if stripped == title.strip():
        return True
    return False
