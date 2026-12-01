"""Plan-and-execute research agent on LangGraph.

    plan -> retrieve -> synthesize -> verify --(enough support)--> finalize
                ^                       |
                +---- (unsupported claims, retry budget left) ----+

plan        breaks the question into focused sub-queries (LLM, or a rule-based splitter offline)
retrieve    hybrid search plus rerank per sub-query, numbered evidence passages
synthesize  writes the answer with [n] citations (LLM, or extractive offline)
verify      checks each sentence against the passage it cites; unsupported sentences are
            removed, and if too many fail the agent searches again with the failed claims
finalize    answer, sources, and a record of what was dropped and why
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .retrieve import Filters, HeuristicReranker, Hit, Retriever, tokenize

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
CITE_RE = re.compile(r"\[(\d+)\]")


class State(TypedDict, total=False):
    question: str
    filters: dict
    plan: list[str]
    evidence: list[dict]      # {n, pep, title, section, text, query}
    draft: str
    answer: str
    dropped: list[dict]
    support_rate: float
    attempts: int
    trace: list[dict]


def _log(state: State, node: str, t0: float, **extra) -> list[dict]:
    return state.get("trace", []) + [{"node": node, "ms": round(1000 * (time.perf_counter() - t0), 1), **extra}]


def split_question(q: str) -> list[str]:
    """Offline planner: separate compared items and conjunctions into their own queries."""
    m = re.search(r"(?:compare|difference between|versus|vs\.?)\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)[?.]?$", q, re.I)
    if m:
        return [q, m.group(1), m.group(2)]
    parts = [p.strip() for p in re.split(r"\?\s+|;\s+|\band (?:also |then )?(?:how|what|which|why|when)\b", q) if len(p.split()) > 3]
    return [q] + parts[1:] if len(parts) > 1 else [q]


def supported(sentence: str, passage: str, threshold: float = 0.6) -> bool:
    """Lexical support check: most content words of the claim must appear in the cited passage."""
    claim = set(tokenize(CITE_RE.sub("", sentence)))
    if not claim:
        return True
    return len(claim & set(tokenize(passage))) / len(claim) >= threshold


class ResearchAgent:
    def __init__(self, retriever: Retriever, llm=None, k_per_query: int = 4, max_attempts: int = 2,
                 min_support: float = 0.7):
        self.r, self.llm = retriever, llm
        self.k, self.max_attempts, self.min_support = k_per_query, max_attempts, min_support
        self.reranker = HeuristicReranker()
        g = StateGraph(State)
        g.add_node("plan", self.plan)
        g.add_node("retrieve", self.retrieve)
        g.add_node("synthesize", self.synthesize)
        g.add_node("verify", self.verify)
        g.add_node("finalize", self.finalize)
        g.add_edge(START, "plan")
        g.add_edge("plan", "retrieve")
        g.add_edge("retrieve", "synthesize")
        g.add_edge("synthesize", "verify")
        g.add_conditional_edges("verify", self.route, {"retrieve": "retrieve", "finalize": "finalize"})
        g.add_edge("finalize", END)
        self.graph = g.compile()

    # ---- nodes -------------------------------------------------------------------------------
    def plan(self, s: State) -> State:
        t0 = time.perf_counter()
        q = s["question"]
        plan = split_question(q)
        if self.llm:
            r = self.llm.complete(
                "Break this research question into 1 to 4 short search queries that together cover it. "
                f"Return a JSON list of strings only.\n\nQuestion: {q}")
            try:
                items = json.loads(re.search(r"\[.*\]", r.text, re.S).group(0))
                plan = [q] + [str(x) for x in items if str(x).strip()][:4]
            except (AttributeError, json.JSONDecodeError):
                pass  # keep the rule-based plan
        return {"plan": plan, "attempts": 0, "trace": _log(s, "plan", t0, queries=plan)}

    def retrieve(self, s: State) -> State:
        t0 = time.perf_counter()
        filters = Filters(**s.get("filters", {}))
        queries = list(s["plan"])
        if s.get("dropped"):  # second pass: search for the claims that failed verification
            queries += [d["sentence"] for d in s["dropped"][-3:]]
        seen, evidence = set(), []
        for q in queries:
            for h in self.r.search(q, k=self.k, mode="hybrid", filters=filters, reranker=self.reranker):
                if h.chunk.id in seen:
                    continue
                seen.add(h.chunk.id)
                evidence.append({"n": len(evidence) + 1, "id": h.chunk.id, "pep": h.chunk.pep,
                                 "title": h.chunk.title, "section": h.chunk.section, "text": h.chunk.text,
                                 "query": q})
        return {"evidence": evidence, "attempts": s.get("attempts", 0) + 1,
                "trace": _log(s, "retrieve", t0, passages=len(evidence))}

    def synthesize(self, s: State) -> State:
        t0 = time.perf_counter()
        ev = s["evidence"]
        if self.llm:
            ctx = "\n\n".join(f"[{e['n']}] PEP {e['pep']} ({e['title']} / {e['section']}): {e['text']}" for e in ev)
            r = self.llm.complete(
                f"Answer the question using only the numbered passages. Cite every sentence with the "
                f"passage number in brackets, like [3]. If the passages do not answer it, say so.\n\n"
                f"Question: {s['question']}\n\nPassages:\n{ctx}",
                system="You are a careful research assistant. Never state anything the passages do not support.")
            draft = r.text.strip()
        else:
            draft = self._extractive(s["question"], s["plan"], ev)
        return {"draft": draft, "trace": _log(s, "synthesize", t0)}

    def _extractive(self, question: str, plan: list[str], ev: list[dict]) -> str:
        """Offline answer: for each sub-query, the passage sentences that best match it, cited."""
        out, used = [], set()
        for q in plan:
            qt = set(tokenize(q))
            best = []
            for e in ev:
                header = set(tokenize(e["title"]))
                for sent in SENT_RE.split(e["text"]):
                    st = set(tokenize(sent))
                    if not 6 <= len(sent.split()) <= 50 or sent.count("*") > 1 or sent in used:
                        continue
                    score = len(qt & (st | header)) / (len(qt) or 1) + 0.15 * len(qt & st)
                    best.append((score, sent.strip(), e["n"]))
            for _score, sent, n in sorted(best, key=lambda x: -x[0])[:2]:
                used.add(sent)
                out.append(f"{sent.rstrip('.')} [{n}].")
        return " ".join(out) or "The indexed documents do not answer this question."

    def verify(self, s: State) -> State:
        t0 = time.perf_counter()
        by_n = {e["n"]: e["text"] for e in s["evidence"]}
        kept, dropped = [], list(s.get("dropped", []))
        sentences = [x for x in SENT_RE.split(s["draft"]) if x.strip()]
        for sent in sentences:
            cites = [int(c) for c in CITE_RE.findall(sent)]
            if not cites:
                if len(tokenize(sent)) > 3:  # a claim with no citation
                    dropped.append({"sentence": sent, "reason": "no citation"})
                    continue
                kept.append(sent)
                continue
            if any(c in by_n and supported(sent, by_n[c]) for c in cites):
                kept.append(sent)
            else:
                dropped.append({"sentence": sent, "reason": f"not supported by cited passage(s) {cites}"})
        rate = len(kept) / len(sentences) if sentences else 0.0
        return {"answer": " ".join(kept), "dropped": dropped, "support_rate": round(rate, 3),
                "trace": _log(s, "verify", t0, kept=len(kept), dropped=len(sentences) - len(kept))}

    def route(self, s: State) -> str:
        if s["support_rate"] < self.min_support and s["attempts"] < self.max_attempts:
            return "retrieve"
        return "finalize"

    def finalize(self, s: State) -> State:
        t0 = time.perf_counter()
        cited = {int(c) for c in CITE_RE.findall(s["answer"])}
        return {"evidence": [e for e in s["evidence"] if e["n"] in cited] or s["evidence"][:3],
                "trace": _log(s, "finalize", t0)}

    # ---- API ---------------------------------------------------------------------------------
    def run(self, question: str, filters: dict | None = None) -> dict[str, Any]:
        out = self.graph.invoke({"question": question, "filters": filters or {}, "trace": []})
        return {"question": question, "answer": out["answer"], "support_rate": out["support_rate"],
                "sources": [{"n": e["n"], "pep": e["pep"], "title": e["title"], "section": e["section"],
                             "url": f"https://peps.python.org/pep-{e['pep']:04d}/"} for e in out["evidence"]],
                "plan": out["plan"], "dropped": out.get("dropped", []), "trace": out["trace"]}
