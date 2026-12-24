# 0003: Hybrid retrieval with grading and one rewrite

## Context

The documents mix prose policies with tables of prices and product codes (`Touring-1000`, `SO71774`, `POL-003`). Embeddings handle paraphrase well but are weak on exact codes. Plain top-k retrieval also always returns k chunks, so the answer model sees irrelevant text, for example the service price list for a question about a bike's price.

## Decision

- Retrieve with both BM25 and vector search, and merge the rankings with reciprocal rank fusion, which needs no score calibration. Product codes are kept as single tokens.
- Chunk by Markdown heading, and by page for PDFs, extracting PDF tables as Markdown rows so a product and its price stay together. Chunk IDs are stable, so re-indexing is an upsert.
- Grade each chunk against the original question and keep only relevant ones. If none survive, rewrite the query once and retry; if still none, answer "not found" without calling the answer model.
- Drop retrieved chunks that contain prompt-injection phrases before grading.

## Consequences

- Exact-code questions find the right chunk first, and out-of-corpus questions (*Who is the CEO?*) are refused instead of answered from noise.
- Grading costs one model call per chunk. The calls run in parallel, which on OpenAI cut the median time to the first words of an answer from 5.3 s to 2.7 s (5 document and hybrid questions, 3 runs each). Ollama gains only as much as it is set up to serve in parallel (`OLLAMA_NUM_PARALLEL`). A smaller grading model would cut the cost.
- BM25 is built in memory from the whole index at startup, which is fine for 90 chunks and would need a search engine at larger scale.
