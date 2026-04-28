"""
Core triage pipeline orchestrator.

Wires together: language detection → Arabizi normalization → RAG retrieval →
classification → structured output.

This is the single entry point that main.py and the eval harness call.
"""

from openai import AzureOpenAI

from src.arabizi import detect_language, normalize_arabizi
from src.classifier import classify_email
from src.config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
)
from src.retriever import PolicyRetriever
from src.schemas import DetectedLanguage, TriageResult


def _get_client() -> AzureOpenAI:
    """Create an Azure OpenAI client from config."""
    if not AZURE_OPENAI_ENDPOINT or not AZURE_OPENAI_API_KEY:
        raise RuntimeError(
            "Azure OpenAI credentials not configured.\n"
            "Copy .env.example to .env and fill in your credentials:\n"
            "  cp .env.example .env\n"
            "  # Edit .env with your AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY"
        )
    return AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
    )


# Module-level singletons (lazy init)
_client: AzureOpenAI | None = None
_retriever: PolicyRetriever | None = None


def _ensure_init() -> tuple[AzureOpenAI, PolicyRetriever]:
    """Lazy-initialize the client and retriever."""
    global _client, _retriever
    if _client is None:
        _client = _get_client()
    if _retriever is None:
        _retriever = PolicyRetriever()
    return _client, _retriever


def triage_email(subject: str, body: str) -> TriageResult:
    """
    Run the full triage pipeline on a single customer email.

    Pipeline stages:
    1. Detect language (heuristic + LLM fallback)
    2. If Arabizi → normalize to Arabic script
    3. Retrieve relevant policy context via RAG
    4. Classify intent, extract entities, generate response
    5. Validate output against Pydantic schema

    Args:
        subject: Email subject line
        body: Email body text

    Returns:
        TriageResult: Fully validated structured output
    """
    client, retriever = _ensure_init()

    # ── Stage 1: Language detection ──────────────────────────────────────
    full_text = f"{subject}\n{body}"
    detected_lang = detect_language(full_text, client)

    # ── Stage 2: Arabizi normalization ───────────────────────────────────
    normalized_body = None
    if detected_lang == "arabizi":
        normalized_body = normalize_arabizi(body, client)
    elif detected_lang == "mixed":
        # For mixed, check if Arabizi component is significant
        from src.arabizi import _heuristic_arabizi_score
        if _heuristic_arabizi_score(body) > 0.15:
            normalized_body = normalize_arabizi(body, client)

    # ── Stage 3 & 4: Classification (includes RAG internally) ────────────
    classification = classify_email(
        subject=subject,
        body=body,
        detected_language=detected_lang,
        client=client,
        retriever=retriever,
        normalized_body=normalized_body,
    )

    # ── Stage 5: Assemble and validate structured output ─────────────────
    retrieved_policies = retriever.retrieve(
        f"{subject} {normalized_body or body}", top_k=3
    )

    result = TriageResult(
        detected_language=DetectedLanguage(detected_lang),
        arabizi_normalized=normalized_body,
        original_text=body,
        intent=classification["intent"],
        secondary_intent=classification["secondary_intent"],
        urgency=classification["urgency"],
        confidence=classification["confidence"],
        entities=classification["entities"],
        reasoning=classification["reasoning"],
        suggested_reply=classification["suggested_reply"],
        needs_human_review=classification["needs_human_review"],
        missing_info=classification["missing_info"],
        retrieved_policies=retrieved_policies,
    )

    return result
