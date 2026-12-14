"""Hybrid retriever combining ChromaDB dense vector search and BM25 with RRF."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config
from ingest import get_collection

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_COLLECTION = None
_EMBEDDER: SentenceTransformer | None = None
_BM25: BM25Okapi | None = None
_CORPUS_DOCS: list[dict] = []


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


def _ensure_loaded() -> None:
    """Load persisted Chroma collection, embedder, and in-memory BM25 index once."""
    global _COLLECTION, _EMBEDDER, _BM25, _CORPUS_DOCS
    if _COLLECTION is None:
        _COLLECTION = get_collection(rebuild=False)
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(config.EMBED_MODEL)
    if _BM25 is None:
        raw = _COLLECTION.get(include=["documents", "metadatas"])
        ids = raw["ids"]
        docs = raw["documents"]
        metas = raw["metadatas"]
        _CORPUS_DOCS = [
            {
                "id": cid,
                "text": doc,
                "page": int(meta["page"]),
                "section": str(meta.get("section", "")),
            }
            for cid, doc, meta in zip(ids, docs, metas)
        ]
        tokenized = [_tokenize(item["text"]) for item in _CORPUS_DOCS]
        _BM25 = BM25Okapi(tokenized)


def get_chunk_count() -> int:
    """Return number of chunks in the loaded Chroma collection."""
    _ensure_loaded()
    assert _COLLECTION is not None
    return _COLLECTION.count()


def retrieve(question: str, top_k: int = config.FINAL_K) -> list[dict]:
    """Retrieve top chunks using dense + BM25 fused via Reciprocal Rank Fusion (k=60)."""
    _ensure_loaded()
    assert _COLLECTION is not None
    assert _EMBEDDER is not None
    assert _BM25 is not None

    total_docs = len(_CORPUS_DOCS)
    if total_docs == 0:
        return []

    # 1. Dense retrieval via ChromaDB cosine distance.
    query_vec = _EMBEDDER.encode(
        [question], normalize_embeddings=True, show_progress_bar=False
    )[0].tolist()
    dense_n = min(config.DENSE_K, total_docs)
    dense_res = _COLLECTION.query(
        query_embeddings=[query_vec],
        n_results=dense_n,
        include=["documents", "metadatas", "distances"],
    )
    dense_ids = dense_res["ids"][0]
    dense_dists = dense_res["distances"][0]

    dense_ranks: dict[str, int] = {}
    dense_sims: dict[str, float] = {}
    for rank, (cid, dist) in enumerate(zip(dense_ids, dense_dists), start=1):
        dense_ranks[cid] = rank
        dense_sims[cid] = 1.0 - float(dist)

    # 2. Sparse lexical retrieval via BM25Okapi.
    query_tokens = _tokenize(question)
    bm25_scores_arr = (
        _BM25.get_scores(query_tokens) if query_tokens else [0.0] * total_docs
    )
    bm25_by_id: dict[str, float] = {}
    scored_items = []
    for item, score in zip(_CORPUS_DOCS, bm25_scores_arr):
        fscore = float(score)
        bm25_by_id[item["id"]] = fscore
        scored_items.append((item["id"], fscore))

    scored_items.sort(key=lambda x: x[1], reverse=True)
    bm25_ranks: dict[str, int] = {}
    for rank, (cid, fscore) in enumerate(scored_items[: min(config.BM25_K, total_docs)], start=1):
        if fscore > 0.0:
            bm25_ranks[cid] = rank

    # 3. Reciprocal Rank Fusion (k=60).
    rrf_k = 60
    candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
    by_id = {item["id"]: item for item in _CORPUS_DOCS}

    fused: list[dict] = []
    for cid in candidate_ids:
        rrf_score = 0.0
        if cid in dense_ranks:
            rrf_score += 1.0 / (rrf_k + dense_ranks[cid])
        if cid in bm25_ranks:
            rrf_score += 1.0 / (rrf_k + bm25_ranks[cid])

        item = by_id[cid]
        fused.append(
            {
                "id": cid,
                "page": item["page"],
                "section": item["section"],
                "text": item["text"],
                "similarity": round(dense_sims.get(cid, 0.0), 4),
                "bm25": round(bm25_by_id.get(cid, 0.0), 4),
                "rrf": round(rrf_score, 6),
            }
        )

    fused.sort(key=lambda c: (c["rrf"], c["similarity"], c["bm25"]), reverse=True)
    return fused[:top_k]
