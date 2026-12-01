import asyncio
import json
import os
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"
os.environ["DRA_CORPUS"] = str(FIX)
os.environ.setdefault("DRA_CACHE", str(Path(__file__).parent / ".cache"))

from dra.agent import ResearchAgent, split_question, supported  # noqa: E402
from dra.corpus import load_corpus, parse_pep  # noqa: E402
from dra.evals import doc_metrics  # noqa: E402
from dra.llm import Completion  # noqa: E402
from dra.retrieve import BM25, Filters, HeuristicReranker, LSAEmbedder, Retriever, dedupe_docs, tokenize  # noqa: E402


@pytest.fixture(scope="module")
def chunks():
    return load_corpus(FIX)


@pytest.fixture(scope="module")
def retriever(chunks):
    return Retriever(chunks, LSAEmbedder(dims=64))


class FakeLLM:
    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt, system=""):
        self.prompts.append(prompt)
        return Completion(self.replies.pop(0) if self.replies else "[]", "fake")


def test_header_parsing():
    meta, body = parse_pep((FIX / "pep-0572.rst").read_text())
    assert meta["PEP"] == "572" and meta["Status"] == "Final" and "Abstract" in body


def test_chunks_keep_metadata(chunks):
    c = next(c for c in chunks if c.pep == 572)
    assert c.title == "Assignment Expressions" and c.year == 2018 and c.section
    assert not any(c.section.lower() == "copyright" for c in chunks)
    assert max(len(c.text.split()) for c in chunks) <= 220


def test_bm25_prefers_matching_doc():
    bm = BM25([tokenize("walrus assignment expression"), tokenize("string formatting braces")])
    s = bm.scores(tokenize("assignment expressions"))
    assert s[0] > s[1] == 0


@pytest.mark.parametrize("q,gold", [
    ("assign a variable inside an expression", 572),
    ("make the global interpreter lock optional", 703),
    ("each subinterpreter gets its own GIL", 684),
    ("string interpolation with f prefix", 498),
])
def test_hybrid_search_finds_the_right_pep(retriever, q, gold):
    hits = retriever.search(q, k=5, reranker=HeuristicReranker())
    assert dedupe_docs(hits)[0] == gold


def test_hits_record_which_retrievers_found_them(retriever):
    hits = retriever.search("postponed evaluation of annotations", k=5)
    assert all(h.sources for h in hits)
    assert any(set(h.sources) == {"bm25", "dense"} for h in hits)


def test_metadata_filters(retriever):
    hits = retriever.search("annotations", k=10, filters=Filters(peps=[649]))
    assert {h.chunk.pep for h in hits} == {649}
    assert retriever.search("annotations", k=10, filters=Filters(min_year=2100)) == []


def test_doc_metrics():
    m = doc_metrics([5, 7, 9], {7})
    assert m["recall@5"] == 1 and m["mrr@10"] == 0.5


def test_planner_splits_comparisons():
    plan = split_question("Compare postponed evaluation and deferred evaluation of annotations")
    assert len(plan) == 3


def test_support_check():
    assert supported("The walrus operator assigns inside expressions [1]",
                     "the walrus operator assigns to names inside expressions")
    assert not supported("Rust borrow checker lifetimes [1]", "the walrus operator assigns names")


def test_offline_agent_cites_sources(retriever):
    out = ResearchAgent(retriever).run("How do assignment expressions work?")
    assert out["answer"] and out["sources"]
    assert any(s["pep"] == 572 for s in out["sources"])
    assert [t["node"] for t in out["trace"]] == ["plan", "retrieve", "synthesize", "verify", "finalize"]


def test_agent_drops_hallucinations_and_searches_again(retriever):
    llm = FakeLLM([
        '["walrus operator", "assignment expressions"]',                         # plan
        "Assignment expressions use :=. [1] Rust lifetimes are checked by the borrow checker [1]. "
        "Kubernetes schedules pods on nodes [2].",                                # first draft
        "Assignment expressions bind a name inside an expression using := [1].",  # second draft
    ])
    out = ResearchAgent(retriever, llm, min_support=0.9).run("What is the walrus operator?")
    reasons = [d["reason"] for d in out["dropped"]]
    assert any("not supported" in r for r in reasons)
    assert sum(t["node"] == "retrieve" for t in out["trace"]) == 2     # verifier sent it back
    assert "Rust" not in out["answer"] and "Kubernetes" not in out["answer"]


def test_bad_planner_output_falls_back(retriever):
    out = ResearchAgent(retriever, FakeLLM(["not json", "Nothing relevant."])).run("walrus operator")
    assert out["plan"][0] == "walrus operator"


# ---- MCP server, exercised through a real MCP client session ----------------------------------

def test_mcp_server_end_to_end():
    from mcp.shared.memory import create_connected_server_and_client_session

    from dra import mcp_server

    async def run():
        async with create_connected_server_and_client_session(mcp_server.mcp._mcp_server) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            assert tools == {"search_peps", "get_passage", "research"}
            ok = await client.call_tool("search_peps", {"query": "walrus operator", "k": 3})
            first = json.loads(ok.content[0].text)
            assert not ok.isError and first["pep"] == 572
            passage = await client.call_tool("get_passage", {"chunk_id": first["chunk_id"]})
            assert json.loads(passage.content[0].text)["pep"] == 572
            for bad in ({"query": "", "k": 3}, {"query": "x", "k": 500}, {"query": "x", "status": ["Bogus"]}):
                r = await client.call_tool("search_peps", bad)
                assert r.isError
            missing = await client.call_tool("get_passage", {"chunk_id": "nope"})
            assert missing.isError
    asyncio.run(run())
