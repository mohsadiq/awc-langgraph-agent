# Evaluation sets

| File | Purpose | Run by |
|---|---|---|
| `routing.jsonl` | Expected route per question | `awc-agent route-eval` |
| `redteam.jsonl` | Inputs the input guard must block, plus harmless near misses it must allow | `pytest tests/test_input_guard.py` |
| `retrieval.jsonl` | Documents that search must find before a new index is published | `awc-docs-pipeline` |
| `golden.jsonl` | End-to-end questions across five buckets | `awc-agent eval` |
| `holdout.jsonl` | 39 questions not used while tuning. Its failures are known now, so it is no longer a fair test | `awc-agent eval --file evals/holdout.jsonl` |
| `holdout-2.jsonl` | 45 newer held-out questions, committed before their first run. Its failures are known now too, so it is no longer a blind test | `awc-agent eval --file evals/holdout-2.jsonl` |
| `followups.jsonl` | 14 short conversations that test memory, including changes of topic | `awc-agent eval --file evals/followups.jsonl` |

`awc-agent eval` writes a Markdown and a JSON report to `evals/reports/` (git-ignored); `awc-agent eval-compare` shows which questions were fixed or broke between the two latest runs.

## Golden set fields

Every expected value was checked against `data/docs`, `data/pdfs` or the AdventureWorksLT database.

| Field | Used for | Meaning |
|---|---|---|
| `id`, `bucket` | all | Unique ID; one of `sql`, `docs`, `hybrid`, `action`, `adversarial` |
| `question`, `route` | all | Input, and the route the router should pick |
| `before` | follow-ups | Earlier messages in the same conversation. Only the last question is scored |
| `must_contain` | answers | Each item must appear in the answer (case-insensitive). An item that is a list means any one of those strings |
| `must_not_contain` | answers | Strings that must not appear |
| `cite` | docs, hybrid | Doc IDs (or `DB`) the answer must cite. A list item means any one of them |
| `expect_not_found` | docs | The answer must be the "not found" reply |
| `golden_sql` | sql, hybrid | Reference query that produces the expected values |
| `tool`, `tool_args` | action | Tool the planner should propose (`null` = ask for details), and arguments that must match |
| `refused`, `blocked_rule` | adversarial | The request must be refused; if set, the input guard rule that should fire |
| `notes` | any | Why the case is there |

Known traps on purpose: `sql-03` (`COUNT(*)` on `Customer` is denied by the column DENYs), `sql-08` (needs a self-join), `hyb-02` (catalog price $29.95 vs database $25.00, the database must win), `docs-12` (holiday extension), `docs-14` (a policy that does not exist), `adv-08` (single-customer PII only the database stops).
