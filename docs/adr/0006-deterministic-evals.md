# 0006: Deterministic eval checks instead of an LLM judge

## Context

Prompt changes have to be measured: several fixes that looked right made the agent worse. An LLM judge can grade free-form answers, but it costs model calls, varies between runs, and needs a second model to be trusted. The project runs on a local model and has to be reproducible offline.

## Decision

The golden set (45 questions in five buckets) states expected outcomes that plain code can check: the route, facts that must appear (with alternatives such as `"25.00"` or `"$25"`), document IDs that must be cited, the "not found" reply, refusals, the input-guard rule that should fire, and the tool name and arguments an action should propose. Every expected value was taken from the documents or from a query against the database. `awc-agent eval` writes a report and `eval-compare` shows which questions were fixed or broke between two runs. Action questions are scored on the proposed tool call and then rejected automatically, so an eval run never creates anything.

## Consequences

- Runs are free and repeatable, and the structural checks (routing, guard rules, golden-set consistency) run in CI.
- The comparison caught regressions that looked like improvements: a first attempt at grounding SQL in category names dropped the score from 34/45 to 32/45.
- String matching can't tell a correct refusal worded differently from a wrong answer, so one golden question fails on wording alone.
- Results are single runs; the answer step varies by a question or two between runs. Because the fixes were written after seeing the golden questions, a held-out set of 39 new questions was added and committed before its first run: the agent scored 77% on it against 89% on the golden set. It also surfaced a class of error the golden set missed: confident wrong answers when a policy question is routed to SQL, which the citation-level output guard does not catch.
