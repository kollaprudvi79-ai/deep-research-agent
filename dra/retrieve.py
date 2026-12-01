"""Retrieval: BM25, dense, hybrid fusion, metadata filters and reranking.

Every piece can be switched on or off, so the eval can measure what each one adds.

  * BM25: implemented here (Okapi, k1=1.5, b=0.75) so the scoring is easy to inspect
  * dense: pluggable embedder. Offline it uses LSA (TF-IDF + truncated SVD), which needs no
    model download. Set DRA_EMBEDDER=openai:<model> or st:<model> for neural embeddings.
  * chunk headers: prepend "PEP n: title / section" to each chunk before indexing, so a chunk
    deep inside a document still knows what the document is about
  * hybrid: reciprocal rank fusion of BM25 and dense
  * rerank: heuristic (offline), cross-encoder (sentence-transformers) or LLM
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .corpus import Chunk

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOP = set("""a an and are as at be but by can could do does for from has have how i if in into is it its
of on or so that the their there these this to was we were what when where which who why will with
you your should would may might python pep proposal proposals add added adds""".split())


def tokenize(text: str) -> list[str]:
    toks = TOKEN_RE.findall(text.lower())
    return [t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t
            for t in toks if t not in STOP]


def doc_text(c: Chunk, headers: bool) -> str:
    return f"PEP {c.pep}: {c.title}. {c.section}. {c.text}" if headers else c.text


@dataclass
class Hit:
    chunk: Chunk
    score: float
    sources: dict[str, int] = field(default_factory=dict)   # retriever -> rank


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.len.mean()
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, d in enumerate(self.tf):
            for t in d:
                self.postings.setdefault(t, []).append(i)

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for t in set(q):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tf[i][t]
                s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> np.ndarray: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class LSAEmbedder:
    """TF-IDF plus truncated SVD. Not a neural model, but it does capture synonyms through
    co-occurrence, and it runs anywhere without downloading weights."""

    name = "lsa"

    def __init__(self, dims: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.svd = TruncatedSVD(dims, random_state=0)

    def fit(self, texts):
        return _norm(self.svd.fit_transform(self.vec.fit_transform(texts)))

    def embed(self, texts):
        return _norm(self.svd.transform(self.vec.transform(texts)))


class OpenAIEmbedder:
    def __init__(self, model: str):
        from openai import OpenAI
        self.name, self.model, self.client = f"openai:{model}", model, OpenAI()

    def embed(self, texts):
        out = []
        for i in range(0, len(texts), 256):
            r = self.client.embeddings.create(model=self.model, input=texts[i:i + 256])
            out.extend(d.embedding for d in r.data)
        return _norm(np.array(out))

    fit = embed


class STEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer
        self.name, self.m = f"st:{model}", SentenceTransformer(model)

    def embed(self, texts):
        return _norm(self.m.encode(texts, batch_size=64, show_progress_bar=False))

    fit = embed


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)


def make_embedder(spec: str | None = None) -> Embedder:
    spec = spec or os.environ.get("DRA_EMBEDDER", "lsa")
    if spec == "lsa":
        return LSAEmbedder()
    kind, _, model = spec.partition(":")
    return {"openai": OpenAIEmbedder, "st": STEmbedder}[kind](model)


@dataclass
class Filters:
    status: list[str] | None = None          # e.g. ["Final", "Accepted", "Active"]
    type: list[str] | None = None            # e.g. ["Standards Track"]
    min_year: int | None = None
    max_year: int | None = None
    peps: list[int] | None = None

    def mask(self, chunks: list[Chunk]) -> np.ndarray:
        m = np.ones(len(chunks), dtype=bool)
        for i, c in enumerate(chunks):
            if self.status and c.status not in self.status:
                m[i] = False
            elif self.type and c.type not in self.type:
                m[i] = False
            elif self.min_year and (c.year or 0) < self.min_year:
                m[i] = False
            elif self.max_year and (c.year or 9999) > self.max_year:
                m[i] = False
            elif self.peps and c.pep not in self.peps:
                m[i] = False
        return m


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class HeuristicReranker:
    """Offline reranker. Rewards chunks whose document title or section matches the query,
    and chunks that cover more of the query's distinct terms. It is a stand-in for a
    cross-encoder that shows the reranking stage working; swap in a real one for production."""

    name = "heuristic"

    def rerank(self, query, hits):
        q = set(tokenize(query))
        if not q:
            return hits
        out = []
        for h in hits:
            title = set(tokenize(h.chunk.title))
            sec = set(tokenize(h.chunk.section))
            body = set(tokenize(h.chunk.text))
            s = (2.0 * len(q & title) / len(q) + 0.5 * len(q & sec) / len(q)
                 + 1.0 * len(q & body) / len(q) + 0.3 / (1 + min(h.sources.values(), default=50)))
            out.append(Hit(h.chunk, s, h.sources))
        return sorted(out, key=lambda h: -h.score)


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.name, self.m = f"ce:{model}", CrossEncoder(model)

    def rerank(self, query, hits):
        s = self.m.predict([(query, doc_text(h.chunk, True)) for h in hits])
        return [Hit(h.chunk, float(x), h.sources) for x, h in sorted(zip(s, hits), key=lambda p: -p[0])]


class LLMReranker:
    """Asks a model to order candidates by usefulness. Costs one call per query."""

    def __init__(self, llm):
        self.llm, self.name = llm, f"llm:{llm.name}"

    def rerank(self, query, hits):
        listing = "\n".join(f"[{i}] PEP {h.chunk.pep} ({h.chunk.title} / {h.chunk.section}): {h.chunk.text[:300]}"
                            for i, h in enumerate(hits))
        r = self.llm.complete(
            "Rank the passages by how directly they answer the question. Return only the passage "
            f"numbers, best first, comma separated.\n\nQuestion: {query}\n\nPassages:\n{listing}")
        order = [int(x) for x in re.findall(r"\d+", r.text) if int(x) < len(hits)]
        seen = list(dict.fromkeys(order)) + [i for i in range(len(hits)) if i not in order]
        return [Hit(hits[i].chunk, float(len(hits) - r_), hits[i].sources) for r_, i in enumerate(seen)]


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, headers: bool = True):
        self.chunks, self.headers = chunks, headers
        texts = [doc_text(c, headers) for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.embedder = embedder or make_embedder()
        self.vectors = self.embedder.fit(texts)

    def _rank(self, scores: np.ndarray, mask: np.ndarray, k: int) -> list[int]:
        scores = np.where(mask, scores, -np.inf)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        return [int(i) for i in top[np.argsort(-scores[top])] if np.isfinite(scores[i])]

    def search(self, query: str, k: int = 10, mode: str = "hybrid", filters: Filters | None = None,
               reranker: Reranker | None = None, pool: int = 50, rrf_k: int = 60) -> list[Hit]:
        mask = (filters or Filters()).mask(self.chunks)
        ranked: dict[str, list[int]] = {}
        if mode in ("bm25", "hybrid"):
            ranked["bm25"] = self._rank(self.bm25.scores(tokenize(query)), mask, pool)
        if mode in ("dense", "hybrid"):
            ranked["dense"] = self._rank(self.vectors @ self.embedder.embed([query])[0], mask, pool)
        fused: dict[int, Hit] = {}
        for name, idxs in ranked.items():
            for r, i in enumerate(idxs):
                h = fused.setdefault(i, Hit(self.chunks[i], 0.0))
                h.score += 1 / (rrf_k + r + 1)
                h.sources[name] = r
        hits = sorted(fused.values(), key=lambda h: -h.score)[:pool]
        if reranker:
            hits = reranker.rerank(query, hits)
        return hits[:k]


def dedupe_docs(hits: list[Hit]) -> list[int]:
    """Document-level ranking (first appearance of each PEP)."""
    return list(dict.fromkeys(h.chunk.pep for h in hits))


SearchFn = Callable[[str, int], list[Hit]]
