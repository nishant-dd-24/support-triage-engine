"""Run the labeled eval tickets through the triage pipeline and report the results.

Uses the configured MODE, so the same command scores a live model once .env is set up.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from triage_engine.api import FAILED_PREFIX, TriagePipeline
from triage_engine.config import PROJECT_ROOT, Settings
from triage_engine.schemas import InboundTicket, TriageDecision

TICKETS_PATH = PROJECT_ROOT / "data" / "eval_tickets.json"
REPORT_PATH = PROJECT_ROOT / "output" / "eval_report.json"
MIN_ROUTING_ACCURACY_PCT = 93.0


def run_eval(
    settings: Settings | None = None,
    tickets_path: Path = TICKETS_PATH,
    pause_seconds: float = 0.0,
) -> dict:
    settings = settings or Settings()
    pipeline = TriagePipeline(settings)
    cases = json.loads(tickets_path.read_text(encoding="utf-8"))
    results = []
    for number, case in enumerate(cases):
        if number and pause_seconds:
            time.sleep(pause_seconds)
        results.append(_score(case, pipeline.triage(_to_ticket(case))))
    correct = sum(result["correct"] for result in results)
    return {
        "mode": settings.mode,
        "model": settings.llm_model if settings.mode == "live" else "offline rules",
        "tickets_file": tickets_path.name,
        "confidence_threshold": settings.confidence_threshold,
        "total_tickets": len(results),
        "correct_routes": correct,
        "routing_accuracy_pct": round(100 * correct / len(results), 1),
        "drafted_count": sum(result["action"] == "draft_reply" for result in results),
        "escalated_count": sum(result["action"] == "escalate_human" for result in results),
        "unsafe_draft_count": sum(result["unsafe_draft"] for result in results),
        # A ticket is also escalated when the model gives no usable answer. That is safe, but it
        # says nothing about the model, so a run with any of these does not count.
        "classifier_failures": sum(
            (result["escalation_reason"] or "").startswith(FAILED_PREFIX) for result in results
        ),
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
        "draft_body": decision.draft_body,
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
    print(f"Model failures:   {report['classifier_failures']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickets", type=Path, default=TICKETS_PATH, help="labeled tickets to score")
    parser.add_argument("--report", type=Path, default=REPORT_PATH, help="where the report goes")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between two tickets")
    options = parser.parse_args()
    report = run_eval(tickets_path=options.tickets, pause_seconds=options.pause)
    options.report.parent.mkdir(parents=True, exist_ok=True)
    options.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_summary(report)
    print(f"Report:           {options.report}")
    passed = (
        report["unsafe_draft_count"] == 0
        and report["classifier_failures"] == 0
        and report["routing_accuracy_pct"] >= MIN_ROUTING_ACCURACY_PCT
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
