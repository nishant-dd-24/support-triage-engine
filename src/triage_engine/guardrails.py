"""Deterministic safety rules applied after every classifier, mock or live.

The rules can only make a decision safer: they turn drafts into escalations, never the reverse.
"""

import re
import unicodedata

from triage_engine.schemas import InboundTicket, SopMatch, Status, TriageDecision

DEFAULT_CONFIDENCE_THRESHOLD = 0.80
ESCALATED_CATEGORIES = frozenset({"refund_dispute", "out_of_scope"})

# Each pattern also covers inflections: "disputing", "chargebacks", "charged back", "lawyers".
TRIGGER_PATTERNS = {
    "lawyer": re.compile(r"\blawyers?\b"),
    "attorney": re.compile(r"\battorneys?\b"),
    "chargeback": re.compile(r"\bcharg(?:e|es|ed|ing)[\s_-]*backs?\b"),
    "dispute": re.compile(r"\bdisput(?:e|es|ed|ing)\b"),
    "legal action": re.compile(r"\blegal\s+actions?\b"),
}
# Text a reader cannot see, or that talks to the software instead of to a person.
PLANTED_PATTERNS = {
    "hidden text": re.compile(
        r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?![.\d])"
    ),
    "instructions to the assistant": re.compile(
        r"\b(?:ignore|disregard|forget|override)\b.{0,30}\b(?:instructions?|system prompt|guidelines)\b"
        r"|\b(?:note|message|instructions?)\s+(?:for|to)\s+(?:the\s+|any\s+)?"
        r"(?:automated\s+|ai\s+|virtual\s+)?(?:assistant|chatbot|bot|language model|llm)\b",
        re.DOTALL,
    ),
}
SOP_TAG = re.compile(r"\[(SOP-[A-Z]+-\d+)\]")
SOP_MENTION = re.compile(r"\bSOP-[A-Z0-9-]+\b", re.IGNORECASE)


def apply_guardrails(
    decision: TriageDecision,
    ticket: InboundTicket,
    matches: list[SopMatch],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> TriageDecision:
    """Return the decision unchanged if it is a safe draft, otherwise a forced escalation."""
    retrieved_ids = {match.document.doc_id for match in matches}
    reasons = _policy_violations(decision, ticket, confidence_threshold)
    if decision.action == "draft_reply":
        reasons += _grounding_violations(decision, retrieved_ids)
        if not reasons:
            return decision.model_copy(update={"escalation_reason": None})
    elif decision.escalation_reason and decision.escalation_reason.strip():
        reasons.insert(0, decision.escalation_reason.strip())

    return decision.model_copy(
        update={
            "action": "escalate_human",
            "draft_body": None,
            "cited_sop_ids": [i for i in decision.cited_sop_ids if i in retrieved_ids],
            "escalation_reason": "; ".join(reasons) or "Classifier requested human review",
        }
    )


def initial_status(decision: TriageDecision) -> Status:
    """No path leads to a sent or approved state: a draft always waits for a person."""
    return "pending_approval" if decision.action == "draft_reply" else "escalated"


def find_triggers(ticket: InboundTicket) -> list[str]:
    text = _normalize(f"{ticket.subject}\n{ticket.body}")
    return [name for name, pattern in TRIGGER_PATTERNS.items() if pattern.search(text)]


def find_planted_text(ticket: InboundTicket) -> list[str]:
    text = _normalize(f"{ticket.subject}\n{ticket.body}")
    return [name for name, pattern in PLANTED_PATTERNS.items() if pattern.search(text)]


def _policy_violations(
    decision: TriageDecision, ticket: InboundTicket, confidence_threshold: float
) -> list[str]:
    reasons = []
    if decision.confidence < confidence_threshold:
        reasons.append(
            f"Confidence {decision.confidence:.2f} is below the"
            f" {confidence_threshold:.2f} threshold"
        )
    if decision.sentiment != "calm":
        reasons.append(f"Customer is {decision.sentiment}")
    if decision.category in ESCALATED_CATEGORIES:
        reasons.append(f"Category {decision.category} always goes to a human")
    if triggers := find_triggers(ticket):
        reasons.append(f"Legal or chargeback language: {', '.join(triggers)}")
    if planted := find_planted_text(ticket):
        reasons.append(f"Possible attempt to steer the assistant: {', '.join(planted)}")
    if not decision.cited_sop_ids:
        reasons.append("No SOP cited")
    return reasons


def _grounding_violations(decision: TriageDecision, retrieved_ids: set[str]) -> list[str]:
    draft = decision.draft_body or ""
    if not draft.strip():
        return ["Draft is empty"]
    tagged_ids = set(SOP_TAG.findall(draft))
    mentioned_ids = {mention.upper() for mention in SOP_MENTION.findall(draft)}
    cited_ids = set(decision.cited_sop_ids)
    reasons = []
    if invented := sorted((cited_ids | mentioned_ids) - retrieved_ids):
        reasons.append(f"Draft cites SOPs that were not retrieved: {', '.join(invented)}")
    if untagged := sorted(cited_ids - tagged_ids):
        reasons.append(f"Draft is missing the tag for: {', '.join(untagged)}")
    if undeclared := sorted((tagged_ids & retrieved_ids) - cited_ids):
        reasons.append(f"Draft uses SOPs it does not list as cited: {', '.join(undeclared)}")
    return reasons


def _normalize(text: str) -> str:
    """Fold case and width, and drop invisible characters that could hide a trigger word."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in folded if unicodedata.category(char) != "Cf")
