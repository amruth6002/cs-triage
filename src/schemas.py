"""
Pydantic schemas for the CS triage pipeline.

Every output from the pipeline validates against these schemas.
Malformed LLM responses are caught here, not silently passed through.
"""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class DetectedLanguage(str, Enum):
    EN = "en"
    AR = "ar"
    ARABIZI = "arabizi"
    MIXED = "mixed"


class Intent(str, Enum):
    ORDER_ISSUE = "order_issue"
    RETURN_REFUND = "return_refund"
    PRODUCT_INQUIRY = "product_inquiry"
    COMPLAINT = "complaint"
    DELIVERY = "delivery"
    GENERAL = "general"
    OUT_OF_SCOPE = "out_of_scope"


class Urgency(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ExtractedEntities(BaseModel):
    order_id: Optional[str] = Field(
        None, description="Order ID mentioned (e.g., MW-2024-78432)"
    )
    product: Optional[str] = Field(
        None, description="Product name or category mentioned"
    )
    sentiment: Optional[str] = Field(
        None, description="Customer sentiment: angry, frustrated, neutral, positive"
    )

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, v: Optional[str]) -> Optional[str]:
        """Order IDs should match Mumzworld pattern or be None."""
        if v is not None and v.strip() == "":
            return None
        return v


class TriageResult(BaseModel):
    """Full structured output from the triage pipeline."""

    detected_language: DetectedLanguage = Field(
        ..., description="Detected language of the input email"
    )
    arabizi_normalized: Optional[str] = Field(
        None,
        description="Arabic-script normalization of Arabizi input (null if not Arabizi)",
    )
    original_text: str = Field(
        ..., description="Original email text as received"
    )
    intent: Intent = Field(
        ..., description="Classified intent of the customer email"
    )
    secondary_intent: Optional[Intent] = Field(
        None, description="Secondary intent if the email contains multiple issues"
    )
    urgency: Urgency = Field(
        ..., description="Urgency level of the issue"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for the classification (0.0 to 1.0)",
    )
    entities: ExtractedEntities = Field(
        default_factory=ExtractedEntities,
        description="Structured entities extracted from the email",
    )
    reasoning: str = Field(
        ...,
        description="Why this classification was chosen; includes uncertainty notes",
    )
    suggested_reply: str = Field(
        ...,
        description="Draft reply to the customer, in their language/register",
    )
    needs_human_review: bool = Field(
        ...,
        description="Whether this case should be escalated to a human agent",
    )
    missing_info: list[str] = Field(
        default_factory=list,
        description="List of missing information that would help resolve the issue",
    )
    retrieved_policies: list[str] = Field(
        default_factory=list,
        description="Policy snippets that informed the suggested reply",
    )

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(v, 2)
