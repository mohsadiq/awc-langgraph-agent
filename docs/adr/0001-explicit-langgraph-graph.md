# 0001: An explicit LangGraph graph instead of a ReAct agent

## Context

The agent has to choose between a database, documents and actions, retry failed SQL, rewrite weak searches, and pause for human approval. A single ReAct loop, where the model picks tools until it decides to stop, can do all of this, but the control flow then lives inside the model. That makes it hard to guarantee that an approval always happens, to bound retries, or to test one step in isolation.

## Decision

Use a LangGraph `StateGraph` with explicit nodes and conditional edges: input guard, router, three subgraphs (RAG, SQL, action), synthesizer and output guard. The model is called inside nodes for narrow tasks (classify, write SQL, grade a chunk, answer); the edges between them are ordinary Python.

## Consequences

- Retries are bounded in code (one query rewrite, two SQL repairs), and the approval step cannot be skipped because it is an edge, not a model choice.
- Each node and subgraph is tested with fake models; CI runs the whole suite without an LLM.
- Hybrid questions run the RAG and SQL subgraphs in parallel through a fan-out edge.
- The cost is flexibility: the agent can't invent a new sequence of steps. Supporting a new kind of request means adding a route or a node.
