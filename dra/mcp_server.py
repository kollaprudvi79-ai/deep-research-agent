"""MCP server: exposes the index and the research agent to any MCP client (Claude Desktop,
Claude Code, Cursor, or your own agent).

Tools
  search_peps(query, k, status, min_year)   ranked passages with citations
  get_passage(chunk_id)                      full text of one passage
  research(question)                         plan, retrieve, cite and verify, in one call

Production concerns handled here: input validation with clear error messages, bounded
result sizes, an optional bearer token for the HTTP transport, and lazy index loading so the
server starts quickly.

Run:  python -m dra.mcp_server                      (stdio, for desktop clients)
      DRA_MCP_TOKEN=secret python -m dra.mcp_server --http   (streamable HTTP on :8765)
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache

from mcp.server.fastmcp import FastMCP

from .agent import ResearchAgent
from .index import get_retriever
from .llm import get_llm
from .retrieve import Filters, HeuristicReranker

MAX_K = 20
MAX_QUERY_CHARS = 500
VALID_STATUS = {"Draft", "Active", "Accepted", "Provisional", "Final", "Deferred", "Rejected",
                "Withdrawn", "Superseded", "April Fool!"}

mcp = FastMCP("pep-research", instructions=(
    "Search and research the Python Enhancement Proposals. Use search_peps for quick lookups and "
    "research for questions that need several sources. Every result carries a citation."))


@lru_cache(maxsize=1)
def _retriever():
    return get_retriever()


@lru_cache(maxsize=1)
def _agent():
    return ResearchAgent(_retriever(), get_llm(None))


def _check_query(q: str) -> str:
    q = (q or "").strip()
    if not q:
        raise ValueError("query must not be empty")
    if len(q) > MAX_QUERY_CHARS:
        raise ValueError(f"query is {len(q)} characters; the limit is {MAX_QUERY_CHARS}")
    return q


@mcp.tool()
def search_peps(query: str, k: int = 5, status: list[str] | None = None, min_year: int | None = None) -> list[dict]:
    """Search Python Enhancement Proposals with hybrid retrieval and reranking.

    Args:
        query: what to look for, in plain language
        k: number of passages to return, 1 to 20
        status: only PEPs with these statuses, e.g. ["Final", "Accepted"]
        min_year: only PEPs created in or after this year
    """
    query = _check_query(query)
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}")
    if status and (bad := set(status) - VALID_STATUS):
        raise ValueError(f"unknown status {sorted(bad)}; valid: {sorted(VALID_STATUS)}")
    hits = _retriever().search(query, k=k, filters=Filters(status=status, min_year=min_year),
                               reranker=HeuristicReranker())
    return [{"chunk_id": h.chunk.id, "pep": h.chunk.pep, "title": h.chunk.title, "section": h.chunk.section,
             "status": h.chunk.status, "snippet": h.chunk.text[:400],
             "url": f"https://peps.python.org/pep-{h.chunk.pep:04d}/"} for h in hits]


@mcp.tool()
def get_passage(chunk_id: str) -> dict:
    """Full text of one passage, by the chunk_id returned from search_peps."""
    for c in _retriever().chunks:
        if c.id == chunk_id:
            return c.to_dict()
    raise ValueError(f"no passage with id {chunk_id!r}")


@mcp.tool()
def research(question: str) -> dict:
    """Answer a question from several PEPs. Every sentence is cited and checked against its
    source; unsupported sentences are removed and listed under 'dropped'."""
    out = _agent().run(_check_query(question))
    out.pop("trace", None)
    return out


def _http_app():
    """Streamable HTTP app with an optional bearer token check."""
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse

    token = os.environ.get("DRA_MCP_TOKEN")
    app = mcp.streamable_http_app()

    class Auth(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            if token and request.headers.get("authorization") != f"Bearer {token}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            return await call_next(request)

    app.add_middleware(Auth)
    return app


def main() -> None:
    if "--http" in sys.argv:
        import uvicorn
        uvicorn.run(_http_app(), host="127.0.0.1", port=int(os.environ.get("DRA_MCP_PORT", 8765)))
    else:
        mcp.run()


if __name__ == "__main__":
    main()
