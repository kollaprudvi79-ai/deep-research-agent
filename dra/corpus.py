"""Load Python Enhancement Proposals (PEPs) and split them into retrievable chunks.

PEPs are a good test corpus for research agents. There are about 800 long technical documents
with structured metadata (status, type, created year). Many of them discuss the same topic,
which makes retrieval hard: typing alone has dozens of PEPs that mention TypedDict or generics.
They are public domain, so the index can be shipped and shared.

Chunking follows the document's own section headings first, then splits long sections into
overlapping word windows. Each chunk keeps its PEP number, title and section so citations
point to a specific place, not just a file.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

HEADER_RE = re.compile(r"^([A-Za-z-]+):\s*(.*)$")
UNDERLINE_RE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")


@dataclass
class Chunk:
    id: str
    pep: int
    title: str
    status: str
    type: str
    year: int | None
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def citation(self) -> str:
        return f"PEP {self.pep}, {self.section}"


def parse_pep(text: str) -> tuple[dict, str]:
    """Split the RFC-822 style header from the body."""
    meta: dict[str, str] = {}
    lines = text.splitlines()
    i, last = 0, None
    while i < len(lines) and lines[i].strip():
        m = HEADER_RE.match(lines[i])
        if m:
            last = m.group(1)
            meta[last] = m.group(2).strip()
        elif last and lines[i].startswith((" ", "\t")):
            meta[last] += " " + lines[i].strip()
        i += 1
    return meta, "\n".join(lines[i:])


def _clean(s: str) -> str:
    s = re.sub(r"``([^`]+)``", r"\1", s)
    s = re.sub(r":[a-z]+:`([^`<]+?)(?:\s*<[^>]+>)?`", r"\1", s)    # :pep:`484`, :ref:`x <y>`
    s = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", s)               # `text <url>`_
    s = re.sub(r"^\.\. .*$", "", s, flags=re.M)                     # directives and comments
    s = re.sub(r"^\s*[*\-+] (.+)$", r"\1.", s, flags=re.M)              # bullets become sentences
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def sections(body: str) -> list[tuple[str, str]]:
    lines = body.splitlines()
    out, name, buf = [], "Preamble", []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and lines[i].strip() and UNDERLINE_RE.match(lines[i + 1]) \
                and len(lines[i + 1].strip()) >= len(lines[i].strip()) * 0.6:
            if any(l.strip() for l in buf):
                out.append((name, "\n".join(buf)))
            name, buf = lines[i].strip(), []
            i += 2
            continue
        buf.append(lines[i])
        i += 1
    if any(l.strip() for l in buf):
        out.append((name, "\n".join(buf)))
    return out


def chunk_pep(path: Path, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    meta, body = parse_pep(path.read_text(encoding="utf-8", errors="replace"))
    if "PEP" not in meta:
        return []
    pep = int(meta["PEP"])
    year_m = re.search(r"(\d{4})", meta.get("Created", ""))
    base = dict(pep=pep, title=_clean(meta.get("Title", "")), status=meta.get("Status", ""),
                type=meta.get("Type", ""), year=int(year_m.group(1)) if year_m else None)
    chunks = []
    for s_idx, (sec, text) in enumerate(sections(body)):
        if sec.lower() in {"copyright", "references", "footnotes"}:
            continue
        words = _clean(text).split()
        if len(words) < 12:
            continue
        step = max_words - overlap
        for w_idx, start in enumerate(range(0, max(len(words) - overlap, 1), step)):
            piece = " ".join(words[start:start + max_words])
            chunks.append(Chunk(id=f"pep{pep}-s{s_idx}-w{w_idx}", section=sec, text=piece, **base))
    return chunks


def load_corpus(pep_dir: str | Path) -> list[Chunk]:
    files = sorted(Path(pep_dir).glob("pep-*.rst"))
    if not files:
        raise FileNotFoundError(f"no pep-*.rst files under {pep_dir}; run scripts/fetch_corpus.sh")
    out: list[Chunk] = []
    for f in files:
        out.extend(chunk_pep(f))
    return out
