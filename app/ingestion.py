"""
ingestion.py
============
Handles:
  - Sentence-boundary chunking with char_start/char_end metadata
  - BM25 index building (lazy, per-contract, cached in session)
  - ChromaDB wrapper (upsert + query)
  - Hybrid BM25 + semantic + RRF retrieval

Used by: run_ingestion.py, extraction.py, qa.py
"""

import re
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from app.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    CHUNK_TARGET_CHARS,
    CHUNK_OVERLAP_CHARS,
    RRF_K,
    METADATA_FILE,
)

# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    text:          str
    contract_id:   str
    chunk_index:   int
    char_start:    int
    char_end:      int
    contract_type: str = "OTHER"
    company_name:  str = ""
    word_count:    int = 0

    @property
    def chunk_id(self) -> str:
        return f"{self.contract_id}_chunk_{self.chunk_index}"


# ──────────────────────────────────────────────────────────────────────────────
# Chunking
# ──────────────────────────────────────────────────────────────────────────────

# Sentence boundary pattern — splits on ". ", "! ", "? ", "\n\n"
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"])|(?:\n\s*\n)")


def chunk_contract(
    text: str,
    contract_id: str,
    contract_type: str = "OTHER",
    company_name:  str = "",
    word_count:    int = 0,
) -> list[Chunk]:
    """
    Split contract text into overlapping sentence-boundary chunks.
    Each chunk records char_start / char_end for ground truth evaluation.
    """
    # Split into sentences
    sentence_spans: list[tuple[int, int]] = []
    prev = 0
    for m in _SENT_BOUNDARY.finditer(text):
        end = m.start()
        if end > prev:
            sentence_spans.append((prev, end))
        prev = m.end()
    if prev < len(text):
        sentence_spans.append((prev, len(text)))

    chunks: list[Chunk] = []
    chunk_idx = 0
    i = 0

    while i < len(sentence_spans):
        start_char = sentence_spans[i][0]
        accumulated = ""

        j = i
        while j < len(sentence_spans):
            s, e = sentence_spans[j]
            piece = text[s:e]
            if accumulated and len(accumulated) + len(piece) > CHUNK_TARGET_CHARS:
                break
            accumulated += (" " if accumulated else "") + piece
            j += 1

        end_char = sentence_spans[j - 1][1]

        chunks.append(
            Chunk(
                text=accumulated.strip(),
                contract_id=contract_id,
                chunk_index=chunk_idx,
                char_start=start_char,
                char_end=end_char,
                contract_type=contract_type,
                company_name=company_name,
                word_count=word_count,
            )
        )
        chunk_idx += 1

        # Advance by all but the overlap portion
        overlap_chars = 0
        back = j - 1
        while back >= i and overlap_chars < CHUNK_OVERLAP_CHARS:
            overlap_chars += sentence_spans[back][1] - sentence_spans[back][0]
            back -= 1
        i = max(i + 1, back + 2)  # always advance at least one sentence

    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# ChromaDB
# ──────────────────────────────────────────────────────────────────────────────

_chroma_client = None
_chroma_collection = None
_embedder = None


def is_embedder_loaded() -> bool:
    return _embedder is not None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def _get_chroma():
    global _chroma_client, _chroma_collection
    if _chroma_client is None:
        import chromadb
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _chroma_collection = _chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
    return _chroma_collection


def upsert_chunks(chunks: list[Chunk], batch_size: int = 100) -> None:
    """Embed and upsert chunks into ChromaDB in batches."""
    col = _get_chroma()
    embedder = _get_embedder()

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c.text for c in batch]
        embeddings = embedder.encode(texts, show_progress_bar=False).tolist()
        col.upsert(
            ids=[c.chunk_id for c in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "contract_id":   c.contract_id,
                    "chunk_index":   c.chunk_index,
                    "char_start":    c.char_start,
                    "char_end":      c.char_end,
                    "contract_type": c.contract_type,
                    "company_name":  c.company_name,
                    "word_count":    c.word_count,
                }
                for c in batch
            ],
        )


def get_chunks_for_contract(contract_id: str) -> list[Chunk]:
    """Retrieve all chunks for a contract from ChromaDB (no embedding query)."""
    col = _get_chroma()
    result = col.get(
        where={"contract_id": contract_id},
        include=["documents", "metadatas"],
    )
    chunks = []
    for doc, meta in zip(result["documents"], result["metadatas"]):
        chunks.append(
            Chunk(
                text=doc,
                contract_id=meta["contract_id"],
                chunk_index=meta["chunk_index"],
                char_start=meta["char_start"],
                char_end=meta["char_end"],
                contract_type=meta.get("contract_type", "OTHER"),
                company_name=meta.get("company_name", ""),
                word_count=meta.get("word_count", 0),
            )
        )
    return sorted(chunks, key=lambda c: c.chunk_index)


def contract_is_indexed(contract_id: str) -> bool:
    """Check if a contract has any chunks in ChromaDB."""
    col = _get_chroma()
    result = col.get(
        where={"contract_id": contract_id},
        limit=1,
        include=[],
    )
    return len(result["ids"]) > 0


def get_indexed_contract_ids() -> list[str]:
    """Return all unique contract_ids currently in ChromaDB."""
    col = _get_chroma()
    result = col.get(include=["metadatas"])
    seen = set()
    ids = []
    for meta in result["metadatas"]:
        cid = meta["contract_id"]
        if cid not in seen:
            seen.add(cid)
            ids.append(cid)
    return ids


# ──────────────────────────────────────────────────────────────────────────────
# BM25
# ──────────────────────────────────────────────────────────────────────────────

_bm25_cache: dict[str, object] = {}  # contract_id → BM25Okapi instance
_bm25_chunks: dict[str, list[Chunk]] = {}  # contract_id → chunk list


def _get_or_build_bm25(contract_id: str):
    """Build BM25 index lazily for a contract. Cached in module-level dict."""
    if contract_id not in _bm25_cache:
        from rank_bm25 import BM25Okapi
        chunks = get_chunks_for_contract(contract_id)
        _bm25_chunks[contract_id] = chunks
        tokenized = [c.text.lower().split() for c in chunks]
        _bm25_cache[contract_id] = BM25Okapi(tokenized)
    return _bm25_cache[contract_id], _bm25_chunks[contract_id]


# ──────────────────────────────────────────────────────────────────────────────
# Hybrid RRF Retrieval
# ──────────────────────────────────────────────────────────────────────────────

def hybrid_retrieve(
    query: str,
    contract_id: str,
    top_k: int = 5,
    stage1_k: int = 20,
) -> list[Chunk]:
    """
    Hybrid BM25 + semantic retrieval fused with Reciprocal Rank Fusion.

    Returns top_k Chunk objects ranked by RRF score.
    """
    col = _get_chroma()
    embedder = _get_embedder()

    # ── 1. Semantic retrieval ──────────────────────────────────────────────
    query_embedding = embedder.encode([query]).tolist()[0]
    sem_result = col.query(
        query_embeddings=[query_embedding],
        n_results=min(stage1_k, 100),
        where={"contract_id": contract_id},
        include=["documents", "metadatas", "distances"],
    )

    sem_ids: list[str] = sem_result["ids"][0] if sem_result["ids"] else []

    # ── 2. BM25 retrieval ─────────────────────────────────────────────────
    bm25, chunks = _get_or_build_bm25(contract_id)
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_ranked = sorted(
        range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
    )[:stage1_k]
    bm25_ids = [chunks[i].chunk_id for i in bm25_ranked]

    # ── 3. RRF fusion ─────────────────────────────────────────────────────
    rrf_scores: dict[str, float] = {}
    for rank, chunk_id in enumerate(sem_ids):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, chunk_id in enumerate(bm25_ids):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

    # ── 4. Build result chunks ────────────────────────────────────────────
    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    # Map chunk_id → Chunk from BM25 cache
    chunk_map = {c.chunk_id: c for c in chunks}

    # Fetch any not in BM25 cache from ChromaDB (should be rare)
    missing_ids = [cid for cid in top_ids if cid not in chunk_map]
    if missing_ids:
        fetched = col.get(ids=missing_ids, include=["documents", "metadatas"])
        for doc, meta, cid in zip(
            fetched["documents"], fetched["metadatas"], fetched["ids"]
        ):
            chunk_map[cid] = Chunk(
                text=doc,
                contract_id=meta["contract_id"],
                chunk_index=meta["chunk_index"],
                char_start=meta["char_start"],
                char_end=meta["char_end"],
                contract_type=meta.get("contract_type", "OTHER"),
                company_name=meta.get("company_name", ""),
                word_count=meta.get("word_count", 0),
            )

    return [chunk_map[cid] for cid in top_ids if cid in chunk_map]


def invalidate_bm25_cache(contract_id: str) -> None:
    """Remove BM25 cache for a contract (e.g. after re-indexing)."""
    _bm25_cache.pop(contract_id, None)
    _bm25_chunks.pop(contract_id, None)
