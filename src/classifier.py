"""
Intent classifier and entity extractor.

Takes the (possibly Arabizi-normalised) email text, retrieves relevant policy
context via RAG, and calls the LLM to produce a structured classification.
"""

import json
import sys

from openai import AzureOpenAI

from src.config import (
    AZURE_OPENAI_DEPLOYMENT,
    MAX_TOKENS,
    TEMPERATURE,
)
from src.retriever import PolicyRetriever
from src.schemas import (
    DetectedLanguage,
    ExtractedEntities,
    Intent,
    Urgency,
)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from prompts.system_prompts import (
    ARABIC_RESPONSE_GUIDANCE,
    ARABIZI_RESPONSE_GUIDANCE,
    CLASSIFIER_PROMPT,
    ENGLISH_RESPONSE_GUIDANCE,
    MIXED_RESPONSE_GUIDANCE,
)


def _get_response_guidance(language: str) -> str:
    """Select the appropriate response-register guidance based on detected language."""
    guidance_map = {
        "arabizi": ARABIZI_RESPONSE_GUIDANCE,
        "ar": ARABIC_RESPONSE_GUIDANCE,
        "en": ENGLISH_RESPONSE_GUIDANCE,
        "mixed": MIXED_RESPONSE_GUIDANCE,
    }
    return guidance_map.get(language, ENGLISH_RESPONSE_GUIDANCE)


def _parse_llm_json(raw: str) -> dict:
    """
    Robustly parse JSON from LLM output.

    Handles common LLM quirks: markdown fences, trailing commas,
    extra text before/after the JSON.
    """
    # Strip markdown code fences
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (```json and ```)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in the text
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end != -1:
        try:
            return json.loads(text[brace_start : brace_end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from LLM response:\n{raw[:500]}")


def classify_email(
    subject: str,
    body: str,
    detected_language: str,
    client: AzureOpenAI,
    retriever: PolicyRetriever,
    normalized_body: str | None = None,
) -> dict:
    """
    Classify a customer email and extract entities.

    Args:
        subject: Email subject line
        body: Original email body
        detected_language: Language detected by the Arabizi detector
        client: Azure OpenAI client
        retriever: Policy retriever for RAG context
        normalized_body: Arabic-script normalised text (if input was Arabizi)

    Returns:
        Dict with intent, urgency, confidence, entities, reasoning,
        suggested_reply, needs_human_review, missing_info
    """
    # Use normalised body for RAG query if available (better retrieval)
    query_text = normalized_body or body
    policy_context = retriever.retrieve_formatted(
        f"{subject} {query_text}"
    )

    # Build the classification prompt
    response_guidance = _get_response_guidance(detected_language)
    full_body = body
    if normalized_body:
        full_body = (
            f"[Original Arabizi]: {body}\n\n"
            f"[Normalised to Arabic]: {normalized_body}"
        )

    prompt = CLASSIFIER_PROMPT.format(
        policy_context=policy_context + "\n" + response_guidance,
        subject=subject,
        body=full_body,
    )

    response = client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT,
        messages=[
            {"role": "user", "content": prompt},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )

    raw_content = response.choices[0].message.content.strip()
    parsed = _parse_llm_json(raw_content)

    # Validate and normalise fields
    result = {
        "intent": _safe_enum(parsed.get("intent"), Intent, Intent.GENERAL),
        "secondary_intent": _safe_enum(
            parsed.get("secondary_intent"), Intent, None
        ),
        "urgency": _safe_enum(parsed.get("urgency"), Urgency, Urgency.MEDIUM),
        "confidence": _clamp_float(parsed.get("confidence", 0.5), 0.0, 1.0),
        "entities": _parse_entities(parsed.get("entities", {})),
        "reasoning": parsed.get("reasoning", "No reasoning provided."),
        "suggested_reply": parsed.get("suggested_reply", ""),
        "needs_human_review": parsed.get("needs_human_review", False),
        "missing_info": parsed.get("missing_info", []),
    }

    return result


def _safe_enum(value: str | None, enum_class, default):
    """Safely convert a string to an enum value, returning default on failure."""
    if value is None:
        return default
    try:
        return enum_class(value.lower().strip())
    except (ValueError, AttributeError):
        return default


def _clamp_float(value, low: float, high: float) -> float:
    """Clamp a value to [low, high]."""
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return (low + high) / 2


def _parse_entities(raw: dict) -> ExtractedEntities:
    """Parse entities dict into the Pydantic model."""
    return ExtractedEntities(
        order_id=raw.get("order_id"),
        product=raw.get("product"),
        sentiment=raw.get("sentiment"),
    )
