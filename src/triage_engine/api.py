"""HTTP service: ingest emails, review drafts and report ROI."""

import logging
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Path, Query, Response, status

from triage_engine.classifier import ClassifierError, TriageClassifier, build_classifier
from triage_engine.config import Settings
from triage_engine.db import TicketStore
from triage_engine.guardrails import apply_guardrails, initial_status
from triage_engine.retriever import SopRetriever, load_sops
from triage_engine.schemas import (
    Action,
    InboundTicket,
    RoiMetrics,
    Status,
    TicketRecord,
    TriageDecision,
)

logger = logging.getLogger(__name__)

# SQLite integers are 64-bit, so larger IDs are rejected before they reach the database.
TicketId = Annotated[int, Path(ge=1, le=2**63 - 1)]


class TriagePipeline:
    """Retrieve, classify, then apply the guardrails. Shared by the API and the eval harness."""

    def __init__(self, settings: Settings, classifier: TriageClassifier | None = None) -> None:
        self._retriever = SopRetriever(load_sops(settings.sop_path))
        self._classifier = classifier or build_classifier(settings)
        self._confidence_threshold = settings.confidence_threshold
        self._live = settings.mode == "live"

    def triage(self, ticket: InboundTicket) -> TriageDecision:
        matches = self._retriever.retrieve(f"{ticket.subject}\n\n{ticket.body}")
        if not matches and self._live:
            # Word matching misses typos and unusual phrasing. An LLM can still find the policy.
            matches = self._retriever.everything()
        try:
            decision = self._classifier.classify(ticket, matches)
        except ClassifierError as error:
            logger.warning("Classifier failed for %r: %s", ticket.external_message_id, error)
            decision = _failed_classification(str(error))
        return apply_guardrails(decision, ticket, matches, self._confidence_threshold)


FAILED_PREFIX = "Automatic triage failed"


def _failed_classification(reason: str) -> TriageDecision:
    """Zero-confidence decision, so an email is escalated rather than lost when the LLM fails."""
    return TriageDecision(
        category="out_of_scope",
        sentiment="calm",
        urgency="medium",
        confidence=0.0,
        action="escalate_human",
        draft_body=None,
        cited_sop_ids=[],
        escalation_reason=f"{FAILED_PREFIX}: {reason}",
    )


def create_app(
    settings: Settings | None = None, classifier: TriageClassifier | None = None
) -> FastAPI:
    settings = settings or Settings()
    pipeline = TriagePipeline(settings, classifier)
    store = TicketStore(settings.database_path)
    app = FastAPI(title="Support Triage Engine", version="1.0.0")

    @app.post(
        "/tickets/ingest",
        status_code=status.HTTP_201_CREATED,
        responses={200: {"model": TicketRecord, "description": "Already ingested"}},
    )
    def ingest_ticket(ticket: InboundTicket, response: Response) -> TicketRecord:
        # Skips a second LLM call for the common retry. The database settles true races.
        record, created = store.find_by_message_id(ticket.external_message_id), False
        if record is None:
            decision = pipeline.triage(ticket)
            record, created = store.add(ticket, decision, initial_status(decision))
        if not created:
            response.status_code = status.HTTP_200_OK
        return record

    @app.get("/tickets")
    def list_tickets(
        action: Action | None = None,
        status: Status | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
    ) -> list[TicketRecord]:
        return store.search(action, status, limit, offset)

    def review_ticket(ticket_id: int, verdict: Literal["approved", "rejected"]) -> TicketRecord:
        updated = store.review(ticket_id, verdict)
        record = store.get(ticket_id)
        if record is None:
            raise HTTPException(404, f"Ticket {ticket_id} not found")
        if not updated:
            raise HTTPException(409, f"Ticket {ticket_id} is {record.status}, not pending_approval")
        return record

    @app.post("/tickets/{ticket_id}/approve")
    def approve_ticket(ticket_id: TicketId) -> TicketRecord:
        """Record that a person approved the draft. This does not send anything."""
        return review_ticket(ticket_id, "approved")

    @app.post("/tickets/{ticket_id}/reject")
    def reject_ticket(ticket_id: TicketId) -> TicketRecord:
        return review_ticket(ticket_id, "rejected")

    @app.get("/metrics/roi")
    def roi_metrics() -> RoiMetrics:
        return store.roi_metrics(settings.minutes_saved_per_draft)

    return app
