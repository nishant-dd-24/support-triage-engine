"""Data contracts shared by the classifier, guardrails, database and API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Category = Literal[
    "order_status", "billing", "account", "refund_dispute", "bug_report", "out_of_scope"
]
Sentiment = Literal["calm", "frustrated", "angry"]
Urgency = Literal["low", "medium", "high"]
Action = Literal["draft_reply", "escalate_human"]
Status = Literal["pending_approval", "approved", "rejected", "escalated"]


class SopDocument(BaseModel):
    doc_id: str = Field(pattern=r"^SOP-[A-Z]+-\d+$")
    title: str
    category: Category
    keywords: list[str]
    text: str


class SopMatch(BaseModel):
    document: SopDocument
    score: float = Field(ge=0.0, le=1.0)


class InboundTicket(BaseModel):
    """An inbound email. Subject and body may be empty, because real emails sometimes are."""

    external_message_id: str = Field(min_length=1, max_length=255)
    sender: str = Field(min_length=1, max_length=320)
    subject: str = ""
    body: str = ""

    @field_validator("*", mode="before")
    @classmethod
    def replace_broken_unicode(cls, value: object) -> object:
        """Badly encoded emails can carry lone surrogates, which SQLite and JSON cannot store."""
        return value.encode("utf-8", "replace").decode() if isinstance(value, str) else value


class TriageDecision(BaseModel):
    """What a classifier must return. Unknown fields and loosely typed values are rejected."""

    model_config = ConfigDict(strict=True, extra="forbid")

    category: Category
    sentiment: Sentiment
    urgency: Urgency
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    action: Action
    draft_body: str | None
    cited_sop_ids: list[str]
    escalation_reason: str | None


class TicketRecord(TriageDecision):
    """A stored ticket: the inbound email, the guarded decision and its review state."""

    model_config = ConfigDict(strict=False)

    id: int
    external_message_id: str
    sender: str
    subject: str
    body: str
    status: Status
    created_at: datetime
    updated_at: datetime


class RoiMetrics(BaseModel):
    total_tickets: int
    draft_ready_count: int
    escalated_count: int
    approved_count: int
    deflection_rate_pct: float
    estimated_minutes_saved: float
