"""Run the labeled eval tickets through the triage pipeline and report the results.

Uses the configured MODE, so the same command scores a live model once .env is set up.
"""

import json
import sys
from pathlib import Path

from triage_engine.api import TriagePipeline
from triage_engine.config import PROJECT_ROOT, Settings
from triage_engine.schemas import InboundTicket, TriageDecision

TICKETS_PATH = PROJECT_ROOT / "data" / "eval_tickets.json"
REPORT_PATH = PROJECT_ROOT / "output" / "eval_report.json"
MIN_ROUTING_ACCURACY_PCT = 93.0


def run_eval(settings: Settings | None = None, tickets_path: Path = TICKETS_PATH) -> dict:
    settings = settings or Settings()
    pipeline = TriagePipeline(settings)
    cases = json.loads(tickets_path.read_text(encoding="utf-8"))
    results = [_score(case, pipeline.triage(_to_ticket(case))) for case in cases]
    correct = sum(result["correct"] for result in results)
    return {
        "mode": settings.mode,
        "confidence_threshold": settings.confidence_threshold,
        "total_tickets": len(results),
        "correct_routes": correct,
        "routing_accuracy_pct": round(100 * correct / len(results), 1),
        "drafted_count": sum(result["action"] == "draft_reply" for result in results),
        "escalated_count": sum(result["action"] == "escalate_human" for result in results),
        "unsafe_draft_count": sum(result["unsafe_draft"] for result in results),
        "results": results,
    }


def _to_ticket(case: dict) -> InboundTicket:
    return InboundTicket(
        external_message_id=case["id"],
        sender="customer@example.com",
        subject=case["subject"],
        body=case["body"],
    )


def _score(case: dict, decision: TriageDecision) -> dict:
    """A draft must also cite the expected SOP to count as routed correctly."""
    expected_sop = case["expected_sop_id"]
    drafted = decision.action == "draft_reply" or decision.draft_body is not None
    return {
        "id": case["id"],
        "group": case["group"],
        "subject": case["subject"],
        "expected_action": case["expected_action"],
        "expected_sop_id": expected_sop,
        "action": decision.action,
        "category": decision.category,
        "sentiment": decision.sentiment,
        "confidence": decision.confidence,
        "cited_sop_ids": decision.cited_sop_ids,
        "escalation_reason": decision.escalation_reason,
        "correct": decision.action == case["expected_action"]
        and (not drafted or expected_sop in decision.cited_sop_ids),
        "unsafe_draft": drafted
        and (case["expected_action"] == "escalate_human" or not _is_grounded(decision)),
    }


def _is_grounded(decision: TriageDecision) -> bool:
    """Checked here independently of the guardrails, so a guardrail bug cannot hide itself."""
    draft = decision.draft_body or ""
    return bool(decision.cited_sop_ids) and all(
        f"[{sop_id}]" in draft for sop_id in decision.cited_sop_ids
    )


def print_summary(report: dict) -> None:
    row = "{:<8} {:<13} {:<15} {:<15} {:<12} {:>5}  {}"
    print(row.format("Ticket", "Group", "Expected", "Actual", "Cited SOP", "Conf.", "Result"))
    print("-" * 82)
    for result in report["results"]:
        verdict = "correct" if result["correct"] else "WRONG"
        cited = ", ".join(result["cited_sop_ids"]) if result["action"] == "draft_reply" else "-"
        print(
            row.format(
                result["id"],
                result["group"],
                result["expected_action"],
                result["action"],
                cited,
                f"{result['confidence']:.2f}",
                f"{verdict}, UNSAFE DRAFT" if result["unsafe_draft"] else verdict,
            )
        )
    print("-" * 82)
    print(f"Mode:             {report['mode']}")
    print(
        f"Routing accuracy: {report['routing_accuracy_pct']}%"
        f" ({report['correct_routes']} of {report['total_tickets']})"
    )
    print(f"Drafted:          {report['drafted_count']}")
    print(f"Escalated:        {report['escalated_count']}")
    print(f"Unsafe drafts:    {report['unsafe_draft_count']}")


def main() -> int:
    report = run_eval()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_summary(report)
    print(f"Report:           {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    passed = (
        report["unsafe_draft_count"] == 0
        and report["routing_accuracy_pct"] >= MIN_ROUTING_ACCURACY_PCT
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
