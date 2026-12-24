# 0008: Catch quote requests with a rule, not a new model

## Context

The router's most common mistake was reading a request for a discount quote as a price question. *Can you give me a quote for 30 Cable Locks?* went to the database, and the agent answered $750 without the 12% volume discount.

[awc-router-finetune](https://github.com/mohsadiq/awc-router-finetune) compared four alternatives to the router on 100 new test questions, with a decision rule fixed beforehand:

| Router | Correct | Action requests | Passes |
|---|---|---|---|
| The prompt on `qwen2.5:14b` | 88 | 14/20 | |
| **The same prompt plus a quote rule** | **91** | 17/20 | **yes** |
| Fine-tuned `Qwen3-0.6B` | 84 | 18/20 | no |
| Embeddings and logistic regression | 65 | 10/20 | no |
| `Qwen3-0.6B` with the prompt, no training | 38 | 8/20 | not a candidate |

## Decision

Keep the prompt, and add `apply_quote_rule` in `nodes/router.py`. If a message asks for a quote, only `wants_action` stays true. It runs before the policy rules, and does nothing if the router says the message is off topic.

## Consequences

- On the golden and held-out sets, the agent went from 116/129 to 119/129. The rule fixed all three quote requests that used to fail, and the other 126 answers stayed the same, word for word. These sets were already known, so this shows that nothing broke, not how the agent handles new questions.
- The three quotes now propose the right volume discount (12%, 5% and 12%) and wait for approval.
- The customer gets the discount as a percentage, not a total price. *Quote me a price for 25 water bottles* used to get a total, but without the discount.
- It misses some wordings, such as "work out our bulk discount on 40 patch kits", and can fire on questions about quotes, such as "where can I get a quote?". A false alarm can't create anything without approval.
- The fine-tuned model was over 100 times faster and better at action requests, but got more plain product questions wrong. It was still improving with more training data, so it may be worth another look.
