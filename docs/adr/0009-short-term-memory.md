# 0009: Complete follow-up questions instead of passing the conversation around

## Context

Each message was answered on its own. *What's its warranty?* had no "it", and when the agent asked for an order number it couldn't use the reply, because it no longer knew a return had been requested.

The usual fix is to give every model call the whole conversation. Here that would mean the router, the SQL writer, the document grader and the synthesizer all have to work out what "it" means, and prompts tuned on single questions would all change.

## Decision

Add one step, `follow_up`, between the input guard and the router. If the conversation has earlier messages, the model says whether the new one depends on them and, if so, rewrites it as a complete question. Everything after that still sees a single question.

- The last 3 exchanges are kept per conversation, in the existing checkpointer.
- If the message makes sense on its own, the customer's exact words are used, not the model's version. The same happens if the rewrite fails.
- The input guard also checks the rewritten question, because harmless messages can add up to a blocked request.
- Only answers that passed the output guard are remembered, so they are already redacted. Blocked and off-topic messages are not.
- "How I answered" shows the rewritten question.

## Consequences

- A first message skips the step, so the single-question eval sets test the same path as before.
- Later messages cost one more model call.
- On 14 conversations ([evals/followups.jsonl](../../evals/followups.jsonl), committed before their first run), `gpt-6-luna` got 13 right. In the miss, *What about mountain bikes?* was completed correctly, but the SQL agent counted units sold instead of products. It does the same when asked directly.
- The set is small, and its author also wrote the prompt, so it shows that the feature works, not how often it will fail. It hasn't been run on `qwen2.5:14b`.
- A wrong rewrite gives a confident answer to the wrong question. Actions still need approval, which shows the exact arguments.
- Nothing is remembered between conversations. That would need user accounts and rules for deleting personal data.
