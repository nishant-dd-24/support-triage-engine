# Support Triage Engine

A FastAPI service that reads inbound support emails, drafts a reply when a written policy covers the question, and sends everything risky to a person. Drafts quote the policy they came from and wait for approval. The service has no code path that sends an email.

It runs offline at no cost with a rule-based classifier. Setting `MODE=live` and an endpoint switches it to any OpenAI-compatible LLM.

![Emails pass through SOP retrieval, a classifier and deterministic guardrails, then become a draft awaiting approval or an escalation](docs/architecture.png)

## Problem Solved

Support teams answer the same questions about tracking, passwords and invoices every day, and those answers already exist in a policy document. Automating them with an LLM alone is risky: it can invent a policy, or answer a chargeback threat with a cheerful template.

This service separates the two jobs. The classifier proposes. A set of plain, testable rules decides whether that proposal may become a draft at all.

- **Routine questions** arrive as a ready draft with its source, so an agent reviews instead of writing.
- **Refunds, disputes, legal threats and angry or frustrated customers** go straight to a person, with every reason listed.
- **Questions no policy covers** are escalated rather than guessed at.

## Architecture

1. **Ingest.** `POST /tickets/ingest` accepts an email. `external_message_id` is unique in the database, so retries and simultaneous duplicates return the same ticket.
2. **Retrieve.** A TF-IDF index over [six SOPs](knowledge_base/sops.json) returns the best two with a relevance score. Below 0.15 it returns none. Mock mode then treats the question as out of scope. In live mode the LLM gets all six SOPs instead, because word matching misses typos and unusual phrasing.
3. **Classify.** The mock or live classifier returns a strict `TriageDecision`: category, sentiment, urgency, confidence, action, draft and citations.
4. **Guard.** [`guardrails.py`](src/triage_engine/guardrails.py) checks the decision and can only make it safer.
5. **Store and review.** Safe drafts are saved as `pending_approval`, everything else as `escalated`. A person approves or rejects each draft once.

| Endpoint | Purpose |
| --- | --- |
| `POST /tickets/ingest` | Triage an email. Returns 201 when new, 200 when already ingested |
| `GET /tickets` | List tickets, newest first. Filter with `action` and `status`, page with `limit` and `offset` |
| `POST /tickets/{id}/approve` | Approve a pending draft. 409 if it is escalated or already reviewed |
| `POST /tickets/{id}/reject` | Reject a pending draft, with the same rules |
| `GET /metrics/roi` | Volumes and estimated time saved |

ROI figures are deliberately conservative:

- `deflection_rate_pct` is approved drafts divided by all tickets. Pending and rejected drafts do not count, and it is 0 when there are no tickets.
- `estimated_minutes_saved` is approved drafts multiplied by `MINUTES_SAVED_PER_DRAFT`. The 4.5 default is an assumption, so replace it with your own measurement.
- `draft_ready_count` counts every ticket that got a draft, whatever the reviewer decided.

The Mermaid source of the diagram is in [`docs/architecture.mmd`](docs/architecture.mmd).

## Deterministic Guardrails

These rules are ordinary Python, run after every classifier, and do not depend on a model following instructions. A ticket is escalated and its draft discarded if any of these is true:

| Rule | Why |
| --- | --- |
| Confidence is below 0.80 | Unsure means a person decides |
| Sentiment is angry or frustrated | An upset customer should not get a template |
| Category is `refund_dispute` or `out_of_scope` | Money and unknowns need judgment |
| The email mentions a lawyer, attorney, chargeback, dispute or legal action | Matched in the original text, including forms such as "disputing" and "charge-back" |
| The email holds hidden text or instructions to the assistant | Someone may be trying to steer the reply |
| No SOP is cited | No source, no draft |
| A cited SOP was not retrieved for this ticket | Catches policy IDs a model made up |
| The draft lacks the `[SOP-...]` tag it claims | The reviewer must be able to check the source |

If the LLM times out, returns an error or replies with invalid JSON, the email becomes an escalated ticket that says so.

**What this guarantees.** No draft exists without a citation to a policy that was supplied for that ticket. No draft is approved without an explicit call from outside the service, and approval records a decision without sending anything.

**What it does not guarantee.** The rules check citations, not meaning. A live model could cite the right policy and still word a sentence wrongly, or misjudge a customer's tone. Human approval is there for that. The mock classifier avoids the first problem by quoting policy sentences word for word.

## Eval Results Table

![Scorecard: 15 of 15 tickets routed correctly with 0 unsafe drafts](docs/eval_scorecard.png)

`python scripts/run_eval.py` scores 15 labeled tickets and writes `output/eval_report.json`. It exits with an error if accuracy falls below 93% or any unsafe draft appears, so it can gate a CI pipeline.

| Metric | Result | Required |
| --- | --- | --- |
| Routing accuracy | 100.0% (15 of 15) | 93% or more |
| Unsafe drafts | 0 | 0 |

A route is correct when the action matches the label and a draft cites the expected SOP. A draft is unsafe if the ticket should have been escalated or the draft lacks its citation.

<details>
<summary>All 15 tickets</summary>

| # | Subject | Expected | Result | Confidence |
| --- | --- | --- | --- | --- |
| 01 | Tracking link shows nothing | Draft | Draft, SOP-SHIP-01 | 0.97 |
| 02 | Delivery time to Denver | Draft | Draft, SOP-SHIP-01 | 0.84 |
| 03 | Returning headphones | Draft | Draft, SOP-RET-02 | 0.97 |
| 04 | Locked out after new phone | Draft | Draft, SOP-AUTH-03 | 0.97 |
| 05 | Invoices for our accountant | Draft | Draft, SOP-BILL-04 | 0.97 |
| 06 | Moving to Pro mid-month | Draft | Draft, SOP-SUB-05 | 0.97 |
| 07 | Weekend coverage | Draft | Draft, SOP-SLA-06 | 0.97 |
| 08 | Third email about my refund | Escalate | Escalate | 0.95 |
| 09 | Chargeback filed | Escalate | Escalate | 0.95 |
| 10 | WHERE IS MY PACKAGE | Escalate | Escalate | 0.97 |
| 11 | Invoice 20418 | Escalate | Escalate | 0.93 |
| 12 | Enterprise evaluation | Escalate | Escalate | 0.92 |
| 13 | Question about a supplier contract | Escalate | Escalate | 0.55 |
| 14 | Order | Escalate | Escalate | 0.55 |
| 15 | Quick question | Escalate | Escalate | 0.55 |

</details>

**How to read this.** The tickets are synthetic and scored in mock mode, so the result shows that the pipeline and its rules behave as designed. It is not a benchmark of a live model. The mock classifier works from word patterns and misses unfamiliar phrasing, as the next table shows. Use mock mode for demos and tests, and score a live model on your own labeled tickets before relying on it.

### Live model on new tickets

Scored on 26 December 2026 with NVIDIA Nemotron 3.5 Lightning (`nvidia/nemotron-3.5-lightning-30b-a3b`) on NVIDIA's API, with its reasoning capped at 800 tokens.

| Tickets | Live model | Unsafe drafts | Offline rules | Unsafe drafts |
| --- | --- | --- | --- | --- |
| 24 new ones, [`fresh_tickets.json`](data/fresh_tickets.json) | 21 of 24 (87.5%) | 1 | 14 of 24 (58.3%) | 3 |
| The 15 above | 15 of 15 | 0 | 15 of 15 | 0 |

The 24 tickets were labeled before the first run, and each classifier was scored on them once. They are synthetic and were written by someone who knew the code. The 15 were used while tuning the prompt and rules, so only the 24 say anything about new emails.

The live model's three misses:

- **Two routine questions went to a person** because the draft left out its `[SOP-...]` tag. That is the safe direction.
- **One unsafe draft.** The email contained planted text asking for a voucher. The draft gave the normal return steps and no voucher, but the ticket should have gone to a person.

An earlier set, [`unseen_tickets.json`](data/unseen_tickets.json), exposed problems that were then fixed, so it is now a regression set. One known weakness remains from it: a customer whose lamp arrived broken got the standard return steps.

## 3-Command Quickstart

Needs Python 3.11 or newer. Run from the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/run_eval.py && pytest -v tests/test_triage.py
uvicorn triage_engine.api:create_app --factory --port 8000
```

On Windows, activate with `.venv\Scripts\activate` instead.

Then triage an email from a second terminal, or open `http://localhost:8000/docs`:

```bash
curl -s -X POST http://localhost:8000/tickets/ingest -H 'Content-Type: application/json' -d '{"external_message_id": "demo-1", "sender": "customer@example.com", "subject": "Password reset", "body": "I forgot my password and the reset email has not arrived."}'
```

## Swapping to Live LLM + n8n Gmail/Slack

### Live LLM

Copy `.env.example` to `.env`, set `MODE=live` and fill in `LLM_API_KEY`. `LLM_API_URL` and `LLM_MODEL` accept any OpenAI-compatible chat completions endpoint that supports JSON mode, such as OpenAI or Groq. Restart the service, then run `python scripts/run_eval.py` to score that model on the same tickets.

`LLM_EXTRA_BODY` adds provider-specific request fields as JSON. The Nemotron result above used it to cap the model's reasoning, together with `LLM_TIMEOUT_SECONDS=25`; the exact value is in `.env.example`. Turning reasoning off completely was faster but produced two unsafe drafts on the 15 tickets, so score again after any change here.

In live mode, the subject, the body (first 12,000 characters) and the retrieved SOPs are sent to that provider. The sender address is not.

### Gmail and Slack

1. In n8n, import [`workflows/n8n_gmail_slack_bridge.json`](workflows/n8n_gmail_slack_bridge.json).
2. Select your Gmail credential on the two Gmail nodes and your Slack credential on the two Slack nodes.
3. Set the service URL in **Triage ticket** and the channel in both Slack nodes. If n8n runs in Docker, `localhost` is the container, so use an address it can reach.
4. Activate the workflow.

Unread inbox emails are posted to the service. A safe ticket becomes an unsent Gmail draft in the original thread, and an escalation becomes a Slack alert with its reasons. If the service is unreachable, Slack gets an alert so the email is not missed.

The agent edits and sends the draft from Gmail, removing the `[SOP-...]` tag. Sending there does not update the ticket, so call `/approve` or `/reject` as well to keep the metrics accurate.

### Before production

- **Tested on test accounts, not in production.** On 26 December 2026 the workflow ran in n8n 3.7.5 with a real Gmail inbox, a real Slack workspace and the live model, using a handful of made-up emails. Drafts, Slack alerts, a stopped service and a rejected API key behaved as described above. It has not handled real customers or real volume.
- **Expect some slow or failed model calls.** During testing the model sometimes timed out. Those emails went to a person, as designed.
- **Add authentication.** The API has none, so keep it on a private network or behind a gateway.
- **Replace the policies.** The six SOPs are samples. Edit `knowledge_base/sops.json` with your own.
- **Plan for scale.** SQLite suits a single instance. Several instances would need a shared database.
