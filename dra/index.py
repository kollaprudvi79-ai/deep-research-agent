"""Build the retriever once and cache it on disk, keyed by corpus contents and settings."""
from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

from .corpus import load_corpus
from .retrieve import Retriever, make_embedder

DEFAULT_CORPUS = os.environ.get("DRA_CORPUS", "data/peps/peps")
CACHE_DIR = Path(os.environ.get("DRA_CACHE", ".cache"))


def _key(pep_dir: Path, embedder: str, headers: bool) -> str:
    h = hashlib.sha256(f"{embedder}|{headers}|v1".encode())
    for f in sorted(pep_dir.glob("pep-*.rst")):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}".encode())
    return h.hexdigest()[:16]


def get_retriever(pep_dir: str | Path = DEFAULT_CORPUS, embedder: str | None = None,
                  headers: bool = True) -> Retriever:
    pep_dir = Path(pep_dir)
    spec = embedder or os.environ.get("DRA_EMBEDDER", "lsa")
    path = CACHE_DIR / f"index-{_key(pep_dir, spec, headers)}.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    r = Retriever(load_corpus(pep_dir), make_embedder(spec), headers=headers)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if spec == "lsa":  # neural embedders hold API clients or model weights; rebuild those instead
        with path.open("wb") as f:
            pickle.dump(r, f)
    return r
