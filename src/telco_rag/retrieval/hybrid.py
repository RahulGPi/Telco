"""Memory-mapped multi-shard FAISS + BM25 Reciprocal Rank Fusion retriever."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np
from pydantic import BaseModel

from telco_rag.retrieval.bm25_index import BM25Searcher

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/processed/chunks.sqlite")
DEFAULT_FAISS_DIR = Path("data/processed/faiss")
DEFAULT_BM25_DIR = Path("data/processed/bm25")
DEFAULT_MODEL_NAME = "farbodtavakkoli/OTel-Embedding-600M"


class RetrievedChunk(BaseModel):
    """Hydrated chunk returned by HybridRetriever with fusion & rank diagnostics."""

    chunk_id: str
    body: str
    doc_id: str
    release: str = ""
    rel_path: str = ""
    section_path: str = ""
    text: str
    token_count: int
    rrf_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    shard: str | None = None


class _FaissShard:
    """Single memory-mapped FAISS index paired with its chunk_id lookup list."""

    def __init__(self, name: str, index_path: Path, ids_path: Path) -> None:
        self.name = name
        self.index_path = index_path
        self.ids_path = ids_path
        self.index = faiss.read_index(str(index_path), faiss.IO_FLAG_MMAP)
        self.chunk_ids: list[str] = json.loads(ids_path.read_text(encoding="utf-8"))
        if int(self.index.ntotal) != len(self.chunk_ids):
            raise ValueError(
                f"FAISS shard '{name}' ntotal ({self.index.ntotal}) != IDs ({len(self.chunk_ids)})."
            )

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[str, float, str]]:
        if top_k <= 0 or self.index.ntotal == 0:
            return []
        k = min(top_k, int(self.index.ntotal))
        scores, indices = self.index.search(query_vec, k)
        hits: list[tuple[str, float, str]] = []
        for idx, score in zip(indices[0], scores[0]):
            pos = int(idx)
            if pos < 0 or pos >= len(self.chunk_ids):
                continue
            hits.append((self.chunk_ids[pos], float(score), self.name))
        return hits


def _load_query_encoder(
    model_name: str,
    *,
    device: str | None = None,
    dtype_name: str | None = None,
) -> Any:
    from sentence_transformers import SentenceTransformer
    import torch

    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device
    if dtype_name is not None:
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if dtype_name not in dtype_map:
            raise ValueError(f"Unsupported dtype '{dtype_name}'.")
        kwargs["model_kwargs"] = {"torch_dtype": dtype_map[dtype_name]}
    return SentenceTransformer(model_name, **kwargs)


def encode_query(model: Any, query: str) -> np.ndarray:
    """Encode a query using model query prompt (if configured) and L2-normalize."""
    prompts = getattr(model, "prompts", None) or {}
    default_prompt_name = getattr(model, "default_prompt_name", None)

    prompt_name: str | None = None
    if isinstance(prompts, dict):
        if "Retrieval-query" in prompts:
            prompt_name = "Retrieval-query"
        elif "query" in prompts:
            prompt_name = "query"
        elif default_prompt_name and default_prompt_name in prompts:
            prompt_name = str(default_prompt_name)

    try:
        if prompt_name is not None:
            vec = model.encode(
                [query],
                prompt_name=prompt_name,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        else:
            vec = model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
    except TypeError:
        if prompt_name is not None:
            vec = model.encode([query], prompt_name=prompt_name, normalize_embeddings=True)
        else:
            vec = model.encode([query], normalize_embeddings=True)

    arr = np.ascontiguousarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    faiss.normalize_L2(arr)
    return arr


def fuse_rrf(
    dense_hits: Sequence[tuple[str, float, str]],
    bm25_hits: Sequence[tuple[str, float]],
    *,
    rrf_k: int = 60,
    w_dense: float = 1.0,
    w_bm25: float = 1.0,
) -> list[dict[str, Any]]:
    """Combine dense and BM25 rankings using Reciprocal Rank Fusion."""
    fused: dict[str, dict[str, Any]] = {}

    for rank_idx, (chunk_id, score, shard) in enumerate(dense_hits, start=1):
        entry = fused.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "dense_score": None,
                "dense_rank": None,
                "bm25_score": None,
                "bm25_rank": None,
                "shard": None,
            },
        )
        entry["rrf_score"] += w_dense / (rrf_k + rank_idx)
        entry["dense_score"] = score
        entry["dense_rank"] = rank_idx
        entry["shard"] = shard

    for rank_idx, (chunk_id, score) in enumerate(bm25_hits, start=1):
        entry = fused.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "dense_score": None,
                "dense_rank": None,
                "bm25_score": None,
                "bm25_rank": None,
                "shard": None,
            },
        )
        entry["rrf_score"] += w_bm25 / (rrf_k + rank_idx)
        entry["bm25_score"] = score
        entry["bm25_rank"] = rank_idx

    ranked = sorted(fused.values(), key=lambda item: (-item["rrf_score"], item["chunk_id"]))
    return ranked


class HybridRetriever:
    """Memory-mapped multi-shard FAISS + BM25 Reciprocal Rank Fusion retriever."""

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_DB_PATH,
        faiss_dir: Path | str | None = DEFAULT_FAISS_DIR,
        bm25_dir: Path | str | None = DEFAULT_BM25_DIR,
        model_name: str = DEFAULT_MODEL_NAME,
        query_encoder: Any | None = None,
        device: str | None = None,
        dtype_name: str | None = None,
        rrf_k: int = 60,
        w_dense: float = 1.0,
        w_bm25: float = 1.0,
        top_k_dense: int = 50,
        top_k_bm25: int = 50,
    ) -> None:
        self.db_path = Path(db_path)
        self.faiss_dir = Path(faiss_dir) if faiss_dir is not None else None
        self.bm25_dir = Path(bm25_dir) if bm25_dir is not None else None
        self.model_name = model_name
        self._query_encoder = query_encoder
        self._device = device
        self._dtype_name = dtype_name
        self.rrf_k = rrf_k
        self.w_dense = w_dense
        self.w_bm25 = w_bm25
        self.top_k_dense = top_k_dense
        self.top_k_bm25 = top_k_bm25

        self.shards: list[_FaissShard] = []
        if self.faiss_dir is not None and self.faiss_dir.exists():
            for index_path in sorted(self.faiss_dir.glob("*.index")):
                shard_name = index_path.stem
                ids_path = index_path.with_name(f"{shard_name}_ids.json")
                if not ids_path.exists():
                    raise FileNotFoundError(
                        f"Missing chunk ID mapping file for FAISS shard: {ids_path}"
                    )
                self.shards.append(_FaissShard(shard_name, index_path, ids_path))

        self.bm25: BM25Searcher | None = None
        if self.bm25_dir is not None and (self.bm25_dir / "chunk_ids.json").exists():
            self.bm25 = BM25Searcher(self.bm25_dir)

    def _get_query_encoder(self) -> Any:
        if self._query_encoder is None:
            self._query_encoder = _load_query_encoder(
                self.model_name,
                device=self._device,
                dtype_name=self._dtype_name,
            )
        return self._query_encoder

    def search_dense(
        self, query: str, *, top_k_dense: int | None = None
    ) -> list[tuple[str, float, str]]:
        """Query all mmap FAISS shards and merge into a global top-K list."""
        if not self.shards:
            return []
        limit = self.top_k_dense if top_k_dense is None else top_k_dense
        if limit <= 0:
            return []

        q_vec = encode_query(self._get_query_encoder(), query)
        best_by_id: dict[str, tuple[str, float, str]] = {}
        for shard in self.shards:
            for cid, score, shard_name in shard.search(q_vec, limit):
                prev = best_by_id.get(cid)
                if prev is None or score > prev[1]:
                    best_by_id[cid] = (cid, score, shard_name)

        merged = sorted(
            best_by_id.values(),
            key=lambda item: (-item[1], item[0]),
        )
        return merged[:limit]

    def search_bm25(
        self, query: str, *, top_k_bm25: int | None = None
    ) -> list[tuple[str, float]]:
        """Query mmap bm25s index."""
        if self.bm25 is None:
            return []
        limit = self.top_k_bm25 if top_k_bm25 is None else top_k_bm25
        return self.bm25.search(query, top_k=limit)

    def _hydrate_chunks(self, chunk_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Fetch full text and metadata for `chunk_ids` from SQLite via primary key lookup."""
        if not chunk_ids:
            return {}

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            hydrated: dict[str, dict[str, Any]] = {}
            for start in range(0, len(chunk_ids), 500):
                batch = list(chunk_ids[start : start + 500])
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"""
                    SELECT chunk_id, body, doc_id, release, rel_path, section_path, text, token_count
                    FROM chunks
                    WHERE chunk_id IN ({placeholders})
                    """,
                    batch,
                ).fetchall()
                for row in rows:
                    hydrated[str(row["chunk_id"])] = {
                        "chunk_id": str(row["chunk_id"]),
                        "body": str(row["body"]),
                        "doc_id": str(row["doc_id"]),
                        "release": str(row["release"] or ""),
                        "rel_path": str(row["rel_path"] or ""),
                        "section_path": str(row["section_path"] or ""),
                        "text": str(row["text"]),
                        "token_count": int(row["token_count"]),
                    }
            return hydrated
        finally:
            conn.close()

    def retrieve(self, query: str, *, top_k: int = 20) -> list[RetrievedChunk]:
        """Run dense + BM25 retrieval, fuse via RRF, and hydrate top_k chunks."""
        if top_k <= 0:
            return []

        dense_hits = self.search_dense(query)
        bm25_hits = self.search_bm25(query)
        fused = fuse_rrf(
            dense_hits,
            bm25_hits,
            rrf_k=self.rrf_k,
            w_dense=self.w_dense,
            w_bm25=self.w_bm25,
        )[:top_k]

        if not fused:
            return []

        hydrated = self._hydrate_chunks([item["chunk_id"] for item in fused])
        results: list[RetrievedChunk] = []
        for item in fused:
            meta = hydrated.get(item["chunk_id"])
            if meta is None:
                logger.warning("Chunk ID '%s' missing from SQLite %s", item["chunk_id"], self.db_path)
                continue
            results.append(
                RetrievedChunk(
                    **meta,
                    rrf_score=round(float(item["rrf_score"]), 8),
                    dense_score=item["dense_score"],
                    dense_rank=item["dense_rank"],
                    bm25_score=item["bm25_score"],
                    bm25_rank=item["bm25_rank"],
                    shard=item["shard"],
                )
            )
        return results
