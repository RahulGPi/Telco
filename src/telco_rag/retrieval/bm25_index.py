"""Streaming BM25 index builder and memory-mapped searcher using bm25s."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path
from typing import Sequence

import bm25s
from bm25s.tokenization import Tokenized

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/processed/chunks.sqlite")
DEFAULT_INDEX_DIR = Path("data/processed/bm25")
DEFAULT_BATCH_SIZE = 5000

# Keep dotted telecom spec identifiers (e.g., 38.331, 23.501) and acronyms (RRC, 5QI, N3GPP) intact.
TELCO_TOKEN_PATTERN = r"(?u)\b\w+(?:\.\w+)+\b|\b\w\w+\b"


def tokenize_texts(texts: Sequence[str]) -> list[list[str]]:
    """Tokenize telecom texts with English stopwords removed and no stemming."""
    return bm25s.tokenize(  # type: ignore[return-value]
        list(texts),
        lower=True,
        token_pattern=TELCO_TOKEN_PATTERN,
        stopwords="en",
        stemmer=None,
        return_ids=False,
        show_progress=False,
    )


class BM25Builder:
    """Stream chunks from SQLite in bounded batches and write a corpus-free bm25s index."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        index_dir: Path | str = DEFAULT_INDEX_DIR,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        method: str = "lucene",
    ) -> None:
        self.db_path = Path(db_path)
        self.index_dir = Path(index_dir)
        self.batch_size = max(1, batch_size)
        self.method = method

    def build(self) -> dict[str, int]:
        """Build BM25 index from SQLite and persist index + chunk_ids.json."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        chunk_ids: list[str] = []
        vocab: dict[str, int] = {}
        token_id_docs: list[list[int]] = []

        conn = sqlite3.connect(str(self.db_path))
        try:
            cursor = conn.execute(
                "SELECT chunk_id, text FROM chunks ORDER BY rowid ASC"
            )
            while True:
                rows = cursor.fetchmany(self.batch_size)
                if not rows:
                    break
                batch_ids = [str(row[0]) for row in rows]
                batch_texts = [str(row[1]) for row in rows]
                tokenized_batch = tokenize_texts(batch_texts)
                del batch_texts

                chunk_ids.extend(batch_ids)
                for doc_tokens in tokenized_batch:
                    doc_ids: list[int] = []
                    for tok in doc_tokens:
                        tid = vocab.get(tok)
                        if tid is None:
                            tid = len(vocab)
                            vocab[tok] = tid
                        doc_ids.append(tid)
                    token_id_docs.append(doc_ids)
        finally:
            conn.close()

        if not chunk_ids:
            raise ValueError(f"No chunks found in {self.db_path}; cannot build empty BM25 index.")

        retriever = bm25s.BM25(method=self.method)
        retriever.index(Tokenized(ids=token_id_docs, vocab=vocab), show_progress=False)
        retriever.save(str(self.index_dir), corpus=None, show_progress=False)

        ids_path = self.index_dir / "chunk_ids.json"
        ids_path.write_text(json.dumps(chunk_ids), encoding="utf-8")

        return {"doc_count": len(chunk_ids), "vocab_size": len(vocab)}


class BM25Searcher:
    """Memory-mapped bm25s searcher returning `(chunk_id, score)` results."""

    def __init__(self, index_dir: Path | str = DEFAULT_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        ids_path = self.index_dir / "chunk_ids.json"
        self.chunk_ids: list[str] = json.loads(ids_path.read_text(encoding="utf-8"))
        self.retriever = bm25s.BM25.load(
            str(self.index_dir),
            load_corpus=False,
            mmap=True,
            show_progress=False,
        )

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        """Retrieve top_k `(chunk_id, score)` tuples ordered by descending BM25 score."""
        if top_k <= 0 or not self.chunk_ids:
            return []

        q_tokens = tokenize_texts([query])
        if not q_tokens or not q_tokens[0]:
            return []

        k = min(top_k, len(self.chunk_ids))
        doc_indices, scores = self.retriever.retrieve(
            q_tokens,
            k=k,
            show_progress=False,
        )
        return [
            (self.chunk_ids[int(idx)], float(score))
            for idx, score in zip(doc_indices[0], scores[0])
        ]


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for building the BM25 index."""
    parser = argparse.ArgumentParser(description="Build streaming bm25s index from SQLite.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    stats = BM25Builder(
        db_path=args.db_path,
        index_dir=args.index_dir,
        batch_size=args.batch_size,
    ).build()
    logger.info(
        "Built BM25 index at %s (%d docs, %d vocab terms)",
        args.index_dir,
        stats["doc_count"],
        stats["vocab_size"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
