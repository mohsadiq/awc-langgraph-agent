# Architecture decision records

Short records of the main design choices: the context, the decision, and what it cost.

| # | Decision | Status |
|---|---|---|
| [0001](0001-explicit-langgraph-graph.md) | An explicit LangGraph graph instead of a ReAct agent | Accepted |
| [0002](0002-router-signals.md) | Route with yes/no signals and decide in code | Accepted |
| [0003](0003-hybrid-corrective-rag.md) | Hybrid retrieval with grading and one rewrite | Accepted |
| [0004](0004-database-is-the-security-boundary.md) | The database login is the security boundary | Accepted |
| [0005](0005-database-wins-for-facts.md) | The database wins for prices and stock, documents for policy | Accepted |
| [0006](0006-deterministic-evals.md) | Deterministic eval checks instead of an LLM judge | Accepted |
| [0007](0007-human-approval-for-actions.md) | Every side effect waits for human approval | Accepted |
| [0008](0008-quote-rule.md) | Catch quote requests with a rule, not a new model | Accepted |
| [0009](0009-short-term-memory.md) | Complete follow-up questions instead of passing the conversation around | Accepted |
