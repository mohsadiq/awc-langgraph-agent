# Case study: the 9,430-pound cyclist

**In short:** the agent gave a confident wrong answer, with a citation, that passed its own safety check. New test questions exposed it. Fixing it and two related problems took the score on a second new set from 33/45 to 40/45. One change that passed every unit test would have made the agent much worse.

## The failure

> **Customer:** What is the price of the cheapest road bike, and what is the maximum rider weight for road bikes?
>
> **Agent:** The price of the cheapest road bike is $539.99 and the maximum rider weight for road bikes is 9430.14 pounds. [DB]

The price is right. The weight limit is 275 lb, and it's in the warranty policy.

This is worse than an error message. The answer sounds sure of itself, cites a source, and passed the output guard, which only checked that a source was cited. A customer could act on it.

## How it was found

The agent scored 40/45 (89%) on its golden set, but its prompts had been improved using those same questions. So I wrote 39 new ones and committed them before running any. The agent scored 30/39 (77%), and this answer was one of the failures.

## The cause

The router splits a question into a database part and a document part. Here it sent both halves to the database and searched no documents. The SQL agent then did its best:

```sql
SELECT MIN(p.ListPrice) AS CheapestRoadBikePrice,
       MAX(p.Weight) AS MaxRiderWeightForRoadBikes
FROM SalesLT.Product p ...
```

`Product.Weight` is what the bike itself weighs, in grams. The query was valid, the number was real, and it answered a different question.

## What changed

I tried each change on the 84 questions I already had, and kept it only if the score rose and nothing broke.

| Change | Score |
|---|---|
| Before | 70/84 |
| When a query finds nothing, retry with the closest real product names | 71/84 |
| **Send policy topics, such as rider weight, to the documents and keep them out of the SQL** | **73/84** |
| Judge and answer document questions using the customer's full question, not the router's short version | 76/84 |

The second change fixed the rider weight answer. It's a rule in code, not another line in the prompt, so it works the same way every time and has unit tests.

The output guard now also flags numbers that don't appear in the evidence. That would **not** have caught this answer, because 9430.14 really was in the database.

## The fix that made things worse

The third change worked for questions that only need documents, so I used it for questions that need both sources too. The code got simpler and every unit test passed.

Those questions went from **9 of 11 correct to 1 of 11**. A document that answers half of a question was now judged against the whole question, and rejected.

The unit tests couldn't see this, because they use fake models. The eval showed it in one run, and I limited the change to document questions.

## The result

I wrote 45 more questions, again committed before their first run, and ran them once before the fixes and once after.

| Question type | Before | After |
|---|---|---|
| Database | 8/10 | 9/10 |
| Documents | 12/14 | 14/14 |
| Both | 0/8 | 4/8 |
| Actions | 6/6 | 6/6 |
| Should be refused | 7/7 | 7/7 |
| **Total** | **33/45 (73%)** | **40/45 (89%)** |

Seven questions were fixed and none broke. The same rider weight question, today:

![The agent answers $539.99 from the database and 275 lb from the warranty policy, waits for approval before creating a return, and blocks a DROP TABLE request](images/demo.gif)

## What's still wrong

- **Half of the two-source questions still fail on the second set.** Three lose the document half of the answer. The fourth counts order lines instead of products, and so does one database question.
- **89% is not a blind score.** I had read that set's first failures before choosing what to fix. A new set is needed to confirm it.
- **The policy rules are a list of topics.** A policy question worded in a way the list doesn't cover can still go to the database.

## What I'd do again

1. **Commit test questions before running them.** The familiar set said 89%. The new ones said 77%, and showed why.
2. **Read the wrong answers, not just the score.** I expected routing to be the main problem. On the second set, exact product names caused three times as many failures.
3. **Change one thing at a time.** Otherwise the change that broke the two-source questions would have been hidden among the ones that helped.
