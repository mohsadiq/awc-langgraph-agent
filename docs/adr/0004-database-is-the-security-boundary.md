# 0004: The database login is the security boundary

## Context

The agent writes SQL from user questions and reads text it doesn't control, so it can be wrong or be steered by prompt injection. Prompt rules ("never select EmailAddress"), the agent's input guard and sqlguard-mcp's AST guard all reduce risk, but each can be bypassed: models ignore instructions, regexes miss paraphrases, and a parser can disagree with SQL Server about what a query means.

## Decision

Treat every agent-side check as a convenience and the database login as the guarantee. sqlguard-mcp connects as `copilot_ro`, which can only `SELECT` from one schema, with `DENY` on the personal columns (`EmailAddress`, `Phone`, `PasswordHash`, `PasswordSalt`). The agent-side layers stay, because they fail earlier and more cheaply, but nothing depends on them alone.

## Consequences

- In testing, the model ignored the prompt rule and selected `EmailAddress`; the AST guard allowed it as a valid read-only query; the database refused it. A single-customer phone request (*What is David Hodgson's phone number?*) is still refused for the same reason.
- `COUNT(*)` on `Customer` is also refused, because SQL Server checks the denied columns. The SQL prompt tells the model to count `CustomerID`, and a golden-set question checks it.
- Permission errors are not retried, since rewriting the query can't fix them, and the user gets a fixed refusal rather than the raw ODBC message.
- Anything the login can read is visible to the model and its provider; restricting data has to happen in the database, not in the prompt.
