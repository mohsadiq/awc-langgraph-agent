import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# Keeps product codes like "touring-1000" and "so71774" as single tokens
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

Filter = dict[str, str]


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int = 60) -> list[Document]:
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            scores[doc.id] = scores.get(doc.id, 0.0) + 1 / (k + rank + 1)
            docs[doc.id] = doc
    return [docs[i] for i in sorted(scores, key=scores.__getitem__, reverse=True)]


class HybridRetriever:
    def __init__(self, store: Chroma, k: int = 5, fetch_k: int = 20):
        self.store, self.k, self.fetch_k = store, k, fetch_k
        data = store.get(include=["documents", "metadatas"])
        self.docs = [
            Document(id=i, page_content=text, metadata=meta)
            for i, text, meta in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
        ]
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def keyword_search(self, query: str, where: Filter | None = None) -> list[Document]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(scores, self.docs, strict=True), key=lambda p: p[0], reverse=True)
        hits = [
            d
            for s, d in ranked
            if s > 0 and all(d.metadata.get(key) == val for key, val in (where or {}).items())
        ]
        return hits[: self.fetch_k]

    def invoke(self, query: str, where: Filter | None = None) -> list[Document]:
        vector = self.store.similarity_search(query, k=self.fetch_k, filter=where or None)
        keyword = self.keyword_search(query, where)
        return reciprocal_rank_fusion([vector, keyword])[: self.k]
