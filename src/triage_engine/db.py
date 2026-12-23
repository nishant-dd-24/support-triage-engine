"""SQLite storage for tickets, their review state and the ROI metrics."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from triage_engine.schemas import (
    Action,
    InboundTicket,
    RoiMetrics,
    Status,
    TicketRecord,
    TriageDecision,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_message_id TEXT NOT NULL UNIQUE,
    sender TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    category TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    urgency TEXT NOT NULL,
    confidence REAL NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('draft_reply', 'escalate_human')),
    draft_body TEXT,
    cited_sop_ids TEXT NOT NULL,
    escalation_reason TEXT,
    status TEXT NOT NULL
        CHECK (status IN ('pending_approval', 'approved', 'rejected', 'escalated')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK ((action = 'escalate_human') = (status = 'escalated')),
    CHECK ((action = 'escalate_human') = (draft_body IS NULL))
)
"""


class TicketStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(SCHEMA)

    def add(
        self, ticket: InboundTicket, decision: TriageDecision, status: Status
    ) -> tuple[TicketRecord, bool]:
        """Store a ticket once per external_message_id.

        Returns the stored record and whether this call created it. The UNIQUE constraint
        settles concurrent duplicates, so every caller gets the same record.
        """
        now = datetime.now(UTC).isoformat()
        row = {
            **ticket.model_dump(),
            **decision.model_dump(),
            "cited_sop_ids": json.dumps(decision.cited_sop_ids),
            "status": status,
            "created_at": now,
            "updated_at": now,
        }
        columns = ", ".join(row)
        placeholders = ", ".join(f":{column}" for column in row)
        with self._connect() as connection:
            created = connection.execute(
                f"INSERT INTO tickets ({columns}) VALUES ({placeholders})"
                " ON CONFLICT (external_message_id) DO NOTHING",
                row,
            ).rowcount
            stored = connection.execute(
                "SELECT * FROM tickets WHERE external_message_id = ?",
                (ticket.external_message_id,),
            ).fetchone()
        return _to_record(stored), bool(created)

    def get(self, ticket_id: int) -> TicketRecord | None:
        return self._find("id", ticket_id)

    def find_by_message_id(self, external_message_id: str) -> TicketRecord | None:
        return self._find("external_message_id", external_message_id)

    def search(
        self, action: Action | None, status: Status | None, limit: int, offset: int
    ) -> list[TicketRecord]:
        """Newest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tickets"
                " WHERE (:action IS NULL OR action = :action)"
                " AND (:status IS NULL OR status = :status)"
                " ORDER BY id DESC LIMIT :limit OFFSET :offset",
                {"action": action, "status": status, "limit": limit, "offset": offset},
            ).fetchall()
        return [_to_record(row) for row in rows]

    def review(self, ticket_id: int, verdict: Literal["approved", "rejected"]) -> bool:
        """Finalize a pending draft. Returns False if it is missing or no longer pending."""
        with self._connect() as connection:
            updated = connection.execute(
                "UPDATE tickets SET status = ?, updated_at = ?"
                " WHERE id = ? AND status = 'pending_approval'",
                (verdict, datetime.now(UTC).isoformat(), ticket_id),
            ).rowcount
        return bool(updated)

    def roi_metrics(self, minutes_saved_per_draft: float) -> RoiMetrics:
        with self._connect() as connection:
            total, drafted, escalated, approved = connection.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE action = 'draft_reply'),"
                " COUNT(*) FILTER (WHERE status = 'escalated'),"
                " COUNT(*) FILTER (WHERE status = 'approved') FROM tickets"
            ).fetchone()
        return RoiMetrics(
            total_tickets=total,
            draft_ready_count=drafted,
            escalated_count=escalated,
            approved_count=approved,
            deflection_rate_pct=round(100 * approved / total, 1) if total else 0.0,
            estimated_minutes_saved=round(approved * minutes_saved_per_draft, 1),
        )

    def _find(
        self, column: Literal["id", "external_message_id"], value: object
    ) -> TicketRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT * FROM tickets WHERE {column} = ?", (value,)
            ).fetchone()
        return _to_record(row) if row else None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection per operation: commit on success, always close."""
        connection = sqlite3.connect(self._path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()


def _to_record(row: sqlite3.Row) -> TicketRecord:
    return TicketRecord.model_validate(
        {**dict(row), "cited_sop_ids": json.loads(row["cited_sop_ids"])}
    )
