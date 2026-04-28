"""
Arabizi detector and normalizer.

First-class pipeline stage that handles Franco-Arabic (Arabizi) — Arabic words
written in Latin characters with number substitutions (3=ع, 7=ح, etc.).

This is a novel feature: most NLP pipelines silently misclassify Arabizi as
English or fail to extract intent from it. We detect it early and normalise
to Arabic script so the classifier sees clean input.

Detection uses a fast heuristic pass first (cheap, no API call) and falls back
to the LLM only when the heuristic is uncertain.
"""

import json
import re
import sys

from openai import AzureOpenAI

from src.config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
    TEMPERATURE,
)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from prompts.system_prompts import ARABIZI_NORMALIZER_PROMPT, LANGUAGE_DETECTION_PROMPT

# ── Arabizi marker words ─────────────────────────────────────────────────────
# Common Arabizi words/fragments that are NOT English.
_ARABIZI_MARKERS = {
    "ana", "anta", "anti", "inti", "inte",
    "msh", "mesh", "mish",
    "abgha", "abghi", "abga",
    "wallah", "walla", "wallahi",
    "yalla", "yallah",
    "inshallah", "insha2allah", "inshalla",
    "3ashan", "3shan", "leesh", "lesh", "laish",
    "sho", "shoo", "shu",
    "lazim", "laazim",
    "kaman", "kamaan",
    "bas", "bass",
    "mafi", "maafi",
    "7abibi", "habibi", "habibti",
    "shukran", "mashkoor", "mashkoora",
    "talabt", "talabna",
    "wasal", "wasalat", "wasalni",
    "arja3", "arja3oo",
    "agdar", "agdr",
    "monasb", "monasib",
    "mkasr", "maksoor",
    "3araba", "3arabeh",
    "plz", "pls",
    "ta3bana", "ta3ban",
    "mumkin", "momkin",
    "akho", "okhti",
    "el", "il",  # dialectal article
    "bel", "bil",
    "3ala", "ala",
    "badal", "tabdeel",
    "sa7batee", "sa7ibti",
    "3indi", "3andi",
    "shaghala", "shaghla",
    "tsaa3dooni", "sa3dooni",
    "yatla3", "tala3",
    "jarabt", "jarabit",
    "nafs", "nafis",
    "ta3abt",
    "ma32ool", "m32ool",
    "3omroo", "3omro",
    "elly", "elli", "ili",
    "jama3a", "ya",
}

# Numbers used as Arabic letter substitutes
_ARABIZI_NUMBERS = re.compile(r"[23578]")


def _heuristic_arabizi_score(text: str) -> float:
    """
    Return a 0-1 score estimating how likely the text is Arabizi.

    Uses two signals:
    1. Fraction of words matching known Arabizi markers
    2. Presence of digit-as-letter patterns (3, 7, etc.) inside words
    """
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if not words:
        return 0.0

    marker_hits = sum(1 for w in words if w in _ARABIZI_MARKERS)
    # Words containing digits mixed with letters (e.g. "3ashan", "7abibi")
    digit_letter_words = sum(
        1
        for w in words
        if _ARABIZI_NUMBERS.search(w) and re.search(r"[a-zA-Z]", w)
    )

    score = (marker_hits + digit_letter_words * 1.5) / len(words)
    return min(score, 1.0)


def _has_arabic_script(text: str) -> bool:
    """Check if text contains Arabic Unicode characters."""
    return bool(re.search(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]", text))


def detect_language(text: str, client: AzureOpenAI | None = None) -> str:
    """
    Detect language of the input text.

    Returns one of: "en", "ar", "arabizi", "mixed".

    Strategy:
    1. If text has substantial Arabic script → "ar" (or "mixed" if also Latin)
    2. Run heuristic Arabizi scorer
       - Score > 0.25 → "arabizi"
       - Score 0.10–0.25 → ambiguous, use LLM fallback
       - Score < 0.10 → probably "en"
    3. LLM fallback for ambiguous cases
    """
    has_arabic = _has_arabic_script(text)
    has_latin = bool(re.search(r"[a-zA-Z]", text))
    arabizi_score = _heuristic_arabizi_score(text)

    # Pure Arabic script
    if has_arabic and not has_latin:
        return "ar"

    # Arabic script mixed with Latin
    if has_arabic and has_latin:
        if arabizi_score > 0.15:
            return "mixed"  # Has both Arabic script and Arabizi/English
        return "mixed"

    # Latin only — distinguish English from Arabizi
    if arabizi_score > 0.35:
        return "arabizi"

    if arabizi_score > 0.20:
        # Significant Arabizi + English presence → mixed
        return "mixed"

    if arabizi_score < 0.08:
        return "en"

    # Ambiguous zone (0.08–0.20): use LLM if available
    if client is not None:
        return _llm_detect_language(text, client)

    # No LLM available, lean toward the heuristic
    return "arabizi" if arabizi_score > 0.15 else "en"


def _llm_detect_language(text: str, client: AzureOpenAI) -> str:
    """LLM fallback for ambiguous language detection."""
    try:
        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": LANGUAGE_DETECTION_PROMPT},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            max_tokens=50,
        )
        content = response.choices[0].message.content.strip()
        parsed = json.loads(content)
        lang = parsed.get("language", "en")
        if lang in ("en", "ar", "arabizi", "mixed"):
            return lang
    except Exception:
        pass  # Fall through to default
    return "en"


def normalize_arabizi(text: str, client: AzureOpenAI) -> str:
    """
    Transliterate Arabizi text into Arabic script using the LLM.

    Preserves English brand names and order numbers.
    Returns Arabic-script text.
    """
    prompt = ARABIZI_NORMALIZER_PROMPT.format(text=text)
    try:
        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "user", "content": prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=1024,
        )
        normalized = response.choices[0].message.content.strip()
        # Sanity check: result should contain Arabic characters
        if _has_arabic_script(normalized):
            return normalized
        # If LLM returned something without Arabic, return original
        return text
    except Exception as e:
        # On failure, proceed with original text rather than crashing
        print(f"[arabizi] Normalization failed: {e}", file=sys.stderr)
        return text
