# 0002: Route with yes/no signals and decide in code

## Context

The first router asked the model for one of five labels (`sql`, `docs`, `hybrid`, `action`, `out_of_scope`) with a short reason. On `llama3.1:8b` it scored 75% on the routing set. The reasons showed the problem: the model often wrote the right label in the reason field and a different one in the route field.

## Decision

The router asks for four yes/no signals (`off_topic`, `wants_action`, `needs_database`, `needs_documents`) through structured output, and a small Python function turns them into a route, with fixed priorities: off-topic wins, then action, then database plus documents means hybrid. In the same call the router also writes a database sub-question and a document search query, so each subgraph of a hybrid question only gets its own part.

## Consequences

- The priority rules are deterministic and unit-tested.
- With `qwen2.5:14b`, routing reached 95% (18/19). On `llama3.1:8b` the same prompt stayed at 65-75%, which is why the default model changed.
- Splitting hybrid questions fixed a case where the warranty half of a question was never retrieved because the search used the whole question.
- Signals stay fragile at the edges: "how do I…" questions were treated as actions until the prompt said otherwise. Every prompt change is checked with `awc-agent route-eval`.
