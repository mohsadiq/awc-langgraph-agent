# AWC Assistant

A LangGraph agent for Adventure Works Cycles, a fictional bike company.

- **Data questions** ("Which 5 products have the highest list price?") go to the SQL agent, through the guard-railed `sqlguard-mcp` server.
- **Policy questions** ("What's the return window for a helmet?") use hybrid retrieval over the policies, manuals and catalog, with citations.
- **Mixed questions** run both in parallel.
- **Actions** ("Start a return for order SO71774, item 2.") wait for your approval. Approve, edit the arguments, or reject.

Under each answer: the route taken and a trace ID, which matches the LangSmith trace and the sqlguard audit log.

All data is synthetic.
