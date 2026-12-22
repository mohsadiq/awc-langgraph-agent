# 0005: The database wins for prices and stock, documents for policy

## Context

The same fact can appear in both sources and disagree. The 2025 catalog PDF lists the Cable Lock at $29.95; the database has $25.00. Policies such as return windows and warranty periods exist only in documents. Without a rule, the answer model picks whichever source it read last.

## Decision

The synthesizer prompt states the policy: the database is the source of truth for prices, stock, orders and customers; documents are the source of truth for policies, warranties and procedures. When a document gives a different price, the answer uses the database price and says that the document differs. Database facts are cited as `[DB]` and document facts by their label, so the reader can see where each claim came from.

## Consequences

- Golden question `hyb-02` checks this case: the answer must contain both prices and cite both sources.
- The output guard checks that an answer only cites sources it was actually given, including `[DB]` only when the database returned rows.
- The rule lives in a prompt, so it is followed by the model rather than enforced in code; the eval set is what confirms it holds.
