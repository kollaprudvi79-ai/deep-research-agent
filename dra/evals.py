"""Retrieval and answer evaluation.

Retrieval is scored at the document level against labelled gold PEPs:
  recall@5 (any gold PEP in the top 5), MRR@10 and nDCG@10.
Answers are scored on citation support: every cited sentence must be backed by its cited
passage, measured by the verifier, plus whether at least one gold PEP is cited.
With an LLM configured, `judge_faithfulness` adds an LLM-as-judge faithfulness score.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .retrieve import Filters, HeuristicReranker, Retriever, dedupe_docs

QUESTIONS = Path(__file__).resolve().parent.parent / "evals" / "questions.jsonl"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def doc_metrics(ranked: list[int], gold: set[int]) -> dict:
    rr = next((1 / (i + 1) for i, p in enumerate(ranked[:10]) if p in gold), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(ranked[:10]) if p in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    return {"recall@5": float(any(p in gold for p in ranked[:5])), "mrr@10": rr, "ndcg@10": dcg / idcg}


def eval_retrieval(retriever: Retriever, questions: list[dict], mode: str, reranker=None,
                   filters: Filters | None = None) -> dict:
    rows, t0 = [], time.perf_counter()
    for q in questions:
        hits = retriever.search(q["question"], k=40, mode=mode, reranker=reranker, filters=filters)
        ranked = dedupe_docs(hits)
        m = doc_metrics(ranked, set(q["gold_peps"]))
        rows.append({"id": q["id"], **m, "top3": ranked[:3], "gold": q["gold_peps"]})
    n = len(rows)
    return {**{k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("recall@5", "mrr@10", "ndcg@10")},
            "ms_per_query": round(1000 * (time.perf_counter() - t0) / n, 1),
            "misses": [r for r in rows if r["recall@5"] == 0]}


def ablation(chunks, questions: list[dict], embedder_factory) -> list[dict]:
    """Each row adds one technique on top of the previous one."""
    plain = Retriever(chunks, embedder_factory(), headers=False)
    head = Retriever(chunks, embedder_factory(), headers=True)
    configs = [
        ("BM25", plain, "bm25", None),
        ("+ chunk headers", head, "bm25", None),
        (f"Dense only ({head.embedder.name}) + headers", head, "dense", None),
        ("Hybrid (BM25 + dense, RRF) + headers", head, "hybrid", None),
        ("+ rerank (heuristic)", head, "hybrid", HeuristicReranker()),
    ]
    out = []
    for name, r, mode, rr in configs:
        res = eval_retrieval(r, questions, mode, rr)
        out.append({"config": name, **res})
    return out


def judge_faithfulness(llm, answer: str, passages: list[str]) -> float:
    """LLM-as-judge: fraction of answer sentences supported by the passages (0-1)."""
    r = llm.complete(
        "For each sentence of the ANSWER, decide whether the PASSAGES support it. Reply with "
        "two integers: supported total.\n\nPASSAGES:\n" + "\n---\n".join(passages) + f"\n\nANSWER:\n{answer}")
    nums = [int(x) for x in __import__("re").findall(r"\d+", r.text)[:2]]
    return nums[0] / nums[1] if len(nums) == 2 and nums[1] else 0.0
