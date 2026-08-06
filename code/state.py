"""Shared state schema for the message-router LangGraph graph."""

from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field

ACTIONS = ("notify", "digest", "mute")

# Placeholder strings the modality nodes return in place of real content when
# nothing usable could be extracted. Shared between graph.py (which produces
# them) and risk.py (which checks for them) so the two can't drift apart.
NO_MEDIA_FILE_IMAGE = "[image message, but no media file on record]"
NO_MEDIA_FILE_VOICE = "[voice message, but no media file on record]"
NO_CLEAR_SPEECH = "[no clear speech detected in this voice note]"
UNCLEAR_CONTENT_MARKERS = (NO_MEDIA_FILE_IMAGE, NO_MEDIA_FILE_VOICE, NO_CLEAR_SPEECH)

MESSAGE_TYPES = (
    "personal",
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
)


class RoutingDecision(BaseModel):
    """Structured output the classify node forces the LLM to return."""

    message_type: Literal[MESSAGE_TYPES] = Field(description="Best-fit content category")
    action: Literal[ACTIONS] = Field(description="Routing decision")
    reason: str = Field(description="One short, human-readable sentence explaining the decision")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in this decision, 0 to 1")


class RouterState(TypedDict, total=False):
    # input
    message: dict

    # build_context output
    context: dict

    # modality-normalization output
    resolved_text: str
    modality_note: Optional[str]

    # find_evidence output
    evidence_ids: list[str]
    evidence_candidates: list[dict]

    # compute_risk_flags output
    risk_flags: dict

    # classify output
    llm_decision: RoutingDecision

    # decide output
    final_action: str
    final_message_type: str
    final_reason: str
    final_confidence: float

    # format_row output
    row: dict
