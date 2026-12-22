# 0007: Every side effect waits for human approval

## Context

The agent can create return requests, discount quotes and escalations. A model filling in tool arguments invents values: in early tests it added `reason: "Defective item"` to a return the customer never explained, and copied a product name from the tool schema. Prompt rules reduce this but can't rule it out.

## Decision

The action subgraph proposes exactly one tool call, then calls LangGraph's `interrupt()`. The graph stops and saves its state to a SQLite checkpointer. A person approves, edits the arguments, or rejects; only then does a separate node run the tool. Arguments, including edited ones, are validated with Pydantic before the tool runs, only allow-listed tools can run, and each conversation is limited to three executed actions.

## Consequences

- No side effect happens without a resume event; a test checks that nothing ran before approval.
- The approval node has no side effects of its own, because LangGraph reruns an interrupted node from the start when it resumes.
- A pending approval survives a restart: `awc-agent chat --thread <id>` shows it again.
- The action limit is per conversation, not per customer, because there are no user accounts.
- In the web UI, refreshing the page during an approval starts a new conversation and leaves the old one paused in the checkpoint database.
