#!/usr/bin/env python3
"""Convert a prebuilt GSMA 3GPP Chroma DB into unified SQLite WAL + L2-normalized FAISS IndexFlatIP."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import faiss
import numpy as np
import tiktoken

from telco_rag.corpus.chunker import ENCODING_NAME, init_chunks_db

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/processed/chunks.sqlite")
DEFAULT_INDEX_PATH = Path("data/processed/faiss/3gpp_prebuilt.index")
DEFAULT_IDS_PATH = Path("data/processed/faiss/3gpp_prebuilt_ids.json")
DEFAULT_DIM = 1024
DEFAULT_BATCH_SIZE = 2048
DEFAULT_BODY = "3gpp_prebuilt"


def deterministic_chunk_id(chroma_id: str, body: str = DEFAULT_BODY) -> str:
    """Return deterministic SHA-256 chunk_id for a prebuilt Chroma record."""
    return hashlib.sha256(f"{body}:{chroma_id}".encode("utf-8")).hexdigest()


def _extract_meta_field(meta: Mapping[str, Any] | None, keys: Sequence[str], default: str = "") -> str:
    if not meta:
        return default
    for key in keys:
        val = meta.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return default


def _iter_chroma_collection_batches(
    chroma_dir: Path,
    *,
    collection_name: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    client: Any | None = None,
) -> Iterator[tuple[list[str], list[str], list[dict[str, Any] | None], np.ndarray]]:
    """Yield `(ids, documents, metadatas, embeddings)` batches from Chroma."""
    if client is None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "chromadb is required to read Chroma directories directly. "
                "Install optional group via `uv sync --extra prebuilt`."
            ) from exc
        client = chromadb.PersistentClient(path=str(chroma_dir))

    if collection_name:
        collection = client.get_collection(name=collection_name)
    else:
        collections = client.list_collections()
        if not collections:
            raise ValueError(f"No Chroma collections found in {chroma_dir}.")
        first = collections[0]
        first_name = first if isinstance(first, str) else getattr(first, "name", None)
        collection = (
            client.get_collection(name=first_name)
            if first_name
            else first
        )

    total = int(collection.count())
    for offset in range(0, total, batch_size):
        batch = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas", "embeddings"],
        )
        ids = [str(x) for x in (batch.get("ids") or [])]
        if not ids:
            continue
        docs = [str(d or "") for d in (batch.get("documents") or [""] * len(ids))]
        metas = list(batch.get("metadatas") or [None] * len(ids))
        embs = np.ascontiguousarray(batch["embeddings"], dtype=np.float32)
        yield ids, docs, metas, embs


def import_prebuilt_chroma(
    chroma_dir: Path,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    index_path: Path = DEFAULT_INDEX_PATH,
    ids_path: Path = DEFAULT_IDS_PATH,
    collection_name: str | None = None,
    dim: int = DEFAULT_DIM,
    batch_size: int = DEFAULT_BATCH_SIZE,
    body: str = DEFAULT_BODY,
    client: Any | None = None,
) -> dict[str, int]:
    """Stream Chroma records into SQLite WAL and L2-normalized faiss.IndexFlatIP."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    init_chunks_db(conn)

    enc = tiktoken.get_encoding(ENCODING_NAME)
    index = faiss.IndexFlatIP(dim)
    exported_ids: list[str] = []
    imported_count = 0

    insert_sql = """
        INSERT OR REPLACE INTO chunks (
            chunk_id, body, doc_id, release, rel_path, section_path, text, token_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """

    try:
        for batch_ids, docs, metas, embs in _iter_chroma_collection_batches(
            chroma_dir,
            collection_name=collection_name,
            batch_size=batch_size,
            client=client,
        ):
            if embs.ndim != 2 or embs.shape[1] != dim:
                raise ValueError(
                    f"Expected embeddings shape (N, {dim}), got {embs.shape}."
                )
            if len(batch_ids) != embs.shape[0]:
                raise ValueError(
                    f"Batch ID count ({len(batch_ids)}) != embedding rows ({embs.shape[0]})."
                )

            faiss.normalize_L2(embs)
            index.add(embs)

            sql_rows: list[tuple[str, str, str, str, str, str, str, int]] = []
            for chroma_id, doc_text, meta in zip(batch_ids, docs, metas):
                chunk_id = deterministic_chunk_id(chroma_id, body=body)
                doc_id = _extract_meta_field(
                    meta, ("doc_id", "spec", "document_id", "title"), default=chroma_id
                )
                release = _extract_meta_field(meta, ("release", "rel"), default="Rel-19")
                rel_path = _extract_meta_field(
                    meta, ("rel_path", "source", "path", "file_path"), default=chroma_id
                )
                section_path = _extract_meta_field(
                    meta, ("section_path", "section", "heading", "breadcrumb"), default="Document"
                )
                raw_tok = meta.get("token_count") if isinstance(meta, Mapping) else None
                if isinstance(raw_tok, int) and raw_tok > 0:
                    token_count = raw_tok
                else:
                    token_count = len(enc.encode(doc_text, disallowed_special=()))

                sql_rows.append(
                    (
                        chunk_id,
                        body,
                        doc_id,
                        release,
                        rel_path,
                        section_path,
                        doc_text,
                        token_count,
                    )
                )
                exported_ids.append(chunk_id)

            conn.executemany(insert_sql, sql_rows)
            conn.commit()
            imported_count += len(sql_rows)
    finally:
        conn.close()

    faiss.write_index(index, str(index_path))
    ids_path.write_text(json.dumps(exported_ids), encoding="utf-8")

    return {"imported_count": imported_count, "index_ntotal": int(index.ntotal), "dim": dim}


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the prebuilt Chroma converter."""
    parser = argparse.ArgumentParser(
        description="Convert prebuilt Chroma DB into SQLite WAL + normalized FAISS IndexFlatIP."
    )
    parser.add_argument("--chroma-dir", type=Path, required=True)
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--index-path", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--ids-path", type=Path, default=DEFAULT_IDS_PATH)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--body", type=str, default=DEFAULT_BODY)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    stats = import_prebuilt_chroma(
        args.chroma_dir,
        db_path=args.db_path,
        index_path=args.index_path,
        ids_path=args.ids_path,
        collection_name=args.collection,
        dim=args.dim,
        batch_size=args.batch_size,
        body=args.body,
    )
    logger.info(
        "Imported %d chunks into %s and FAISS index %s (ntotal=%d, dim=%d)",
        stats["imported_count"],
        args.db_path,
        args.index_path,
        stats["index_ntotal"],
        stats["dim"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
