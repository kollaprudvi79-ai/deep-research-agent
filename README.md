# deep-research-agent

A plan-and-execute research agent over the Python Enhancement Proposals: about 750
documents split into 16,000 passages. It breaks a question into sub-queries, retrieves with
hybrid search and reranking, writes an answer where every sentence cites a passage, then
verifies each sentence against its source. Unsupported sentences are removed, and if too many
fail, it searches again. The same index is served as an **MCP server**, so Claude Desktop,
Claude Code, Cursor or any other MCP client can use it as a tool.

Every retrieval choice is measured on a labelled question set, so each technique has to earn
its place.

```mermaid
flowchart LR
    Q[Question] --> P[plan<br/>sub-queries]
    P --> R[retrieve<br/>BM25 + dense, RRF,<br/>rerank, filters]
    R --> S[synthesize<br/>cited answer]
    S --> V{verify<br/>each sentence vs<br/>its cited passage}
    V -->|support below threshold,<br/>retry budget left| R
    V -->|ok| F[answer + sources<br/>+ dropped claims]
    R -.-> IDX[(PEP index<br/>16k passages)]
    IDX -.-> MCP[MCP server<br/>search_peps, get_passage, research]
```

## Quick start

```bash
pip install -e ".[dev]"
scripts/fetch_corpus.sh            # clones python/peps (public domain) into data/peps
dra ask "Compare postponed evaluation of annotations and deferred evaluation using descriptors"
dra search "type hints for a dict with fixed keys"
dra eval-retrieval                 # ablation table below
dra eval-answers                   # answer-level eval
pytest -q                          # 16 tests, runs on bundled fixtures, no network
```

It runs with no API key: an offline planner, an LSA embedder and an extractive writer. Add a
model for LLM planning and writing:

```bash
pip install -e ".[openai,anthropic]"
dra ask "How does the free-threaded build change reference counting?" --llm anthropic:<model-id>
DRA_EMBEDDER=openai:text-embedding-3-small dra eval-retrieval      # neural embeddings
DRA_VLLM_URL=http://localhost:8000/v1 dra ask "..." --llm vllm:<model>   # self-hosted
```

## Retrieval results

57 labelled questions, each with its gold PEP(s). The questions are written in plain language
on purpose ("assign a value inside an expression", not "PEP 572 assignment expressions") so
keyword overlap alone is not enough. Each row adds one technique to the row above.

| Configuration | Recall@5 | MRR@10 | nDCG@10 | ms / query |
|---|---|---|---|---|
| BM25 | 0.895 | 0.745 | 0.788 | 7 |
| + chunk headers (PEP title and section prepended) | 0.947 | 0.826 | 0.858 | 8 |
| Dense only (LSA) + headers | 0.842 | 0.805 | 0.825 | 126 |
| Hybrid (BM25 + dense, RRF) + headers | 0.912 | 0.825 | 0.860 | 133 |
| **+ rerank** | **0.947** | **0.860** | **0.884** | 134 |

What the numbers say:
- **Chunk headers were the biggest single gain**, worth 5 points of recall. A passage deep in
  a PEP often never names its own topic, and the header gives it that context.
- **Dense on its own was worse than BM25**, and hybrid fusion alone lost recall against BM25
  with headers. The offline embedder is LSA, not a neural model, so its vectors add noise. This
  is why fusion should be measured, not assumed. Re-run with `DRA_EMBEDDER=openai:...` or
  `st:...` to test a neural model on the same questions.
- **Reranking recovered the recall and gave the best ranking quality** (MRR 0.745 to 0.860).
  The bundled reranker is a heuristic stand-in; `CrossEncoderReranker` and `LLMReranker` plug
  into the same interface.

Full per-question results, including every miss, are in `reports/retrieval_ablation.json`.

## Answer results

`dra eval-answers` runs the whole agent on all 57 questions. Offline, a gold PEP is among the
cited sources for **82%** of answers. The offline writer quotes passages, so its support rate
is 100% by construction. The verifier only matters once an LLM writes the answer, so run
`dra eval-answers --llm <model>` to measure support rate, dropped claims and how often the
agent needs a second retrieval pass. `evals.judge_faithfulness` adds an LLM-as-judge score.

The test suite checks the verifier directly. A fake model writes one true sentence and two
invented ones. The agent removes the invented ones, searches again, and returns only what the
sources support.

## MCP server

```bash
dra-mcp                                   # stdio
DRA_MCP_TOKEN=secret dra-mcp --http       # streamable HTTP on 127.0.0.1:8765, bearer token required
```

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "pep-research": { "command": "dra-mcp", "env": { "DRA_CORPUS": "/path/to/data/peps/peps" } } } }
```

| Tool | What it does |
|---|---|
| `search_peps(query, k, status, min_year)` | Ranked passages with PEP, section, status and URL |
| `get_passage(chunk_id)` | Full text of one passage |
| `research(question)` | The full agent: plan, retrieve, cite, verify |

Inputs are validated: empty or overlong queries, `k` outside 1-20 and unknown status values
return clear tool errors instead of exceptions. The tests drive the server through a real MCP
client session, covering tool listing, a search, a passage fetch and four kinds of bad input.

## Design notes

- **Chunking** follows the document's own section headings, then 220-word windows with
  40-word overlap. Copyright and reference sections are skipped. Every chunk keeps PEP
  number, title, section, status, type and year for citations and filters.
- **BM25** is written out in full (`retrieve.py`) so the scoring is inspectable. The embedder
  and reranker are interfaces with offline, OpenAI, sentence-transformers and LLM backends.
- **Hybrid** uses reciprocal rank fusion. Each hit records which retriever found it and at
  what rank, which makes misses easy to debug.
- **Metadata filters** cover status, type, year range and specific PEPs, e.g.
  `dra ask ... --final-only`.
- **The graph** is LangGraph with a conditional edge from `verify` back to `retrieve`. When
  it retries, the failed claims become extra queries. The retry budget and support threshold
  are parameters.
- **Tracing**: every node records its timing and counts in `trace`, returned with each answer.

## Layout

```
dra/
  corpus.py      PEP parsing and section-aware chunking
  retrieve.py    BM25, embedders, RRF hybrid, filters, rerankers
  agent.py       LangGraph plan / retrieve / synthesize / verify loop
  evals.py       recall@k, MRR, nDCG, ablation, LLM-as-judge
  mcp_server.py  MCP tools with validation and optional bearer auth
  index.py       cached index build
  llm.py         OpenAI, Anthropic, OpenRouter and self-hosted adapters
evals/questions.jsonl   57 labelled questions
tests/                  16 tests on bundled public-domain PEP fixtures
```

PEP texts are in the public domain (see https://github.com/python/peps). Code is MIT licensed.
