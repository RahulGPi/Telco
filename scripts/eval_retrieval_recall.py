#!/usr/bin/env python3
"""Evaluate HybridRetriever Recall@5, Recall@20, and Recall@40 on val_300_hard.jsonl."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from telco_rag.retrieval.hybrid import (
    DEFAULT_BM25_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_FAISS_DIR,
    DEFAULT_MODEL_NAME,
    HybridRetriever,
)

logger = logging.getLogger(__name__)

DEFAULT_VAL_PATH = Path("data/processed/val_300_hard.jsonl")
DEFAULT_HISTORY_PATH = Path("configs/retrieval_history.jsonl")
RECALL_KS = (5, 20, 40)


def _get_git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_val_rows(val_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with val_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _format_query(row: dict[str, Any], *, include_options: bool = False) -> str:
    question = str(row.get("question") or "")
    if include_options and isinstance(row.get("options"), dict):
        opts = " ".join(f"{k}: {v}" for k, v in sorted(row["options"].items()))
        return f"{question}\n{opts}".strip()
    return question


def evaluate_retrieval_recall(
    val_path: Path,
    retriever: HybridRetriever,
    *,
    ks: Sequence[int] = RECALL_KS,
    include_options: bool = False,
    history_path: Path | None = None,
) -> dict[str, Any]:
    """Compute Recall@K against gold_chunk_id and optionally append to retrieval_history.jsonl."""
    rows = _load_val_rows(val_path)
    if not rows:
        raise ValueError(f"No validation records found in {val_path}.")

    max_k = max(ks)
    hits_at_k: dict[int, int] = {k: 0 for k in ks}
    body_totals: dict[str, int] = defaultdict(int)
    body_hits: dict[str, dict[int, int]] = defaultdict(lambda: {k: 0 for k in ks})

    for row in rows:
        gold_id = str(row["gold_chunk_id"])
        body = str(row.get("body") or "unknown")
        query = _format_query(row, include_options=include_options)
        retrieved = retriever.retrieve(query, top_k=max_k)
        retrieved_ids = [chunk.chunk_id for chunk in retrieved]

        body_totals[body] += 1
        for k in ks:
            if gold_id in retrieved_ids[:k]:
                hits_at_k[k] += 1
                body_hits[body][k] += 1

    total = len(rows)
    recalls = {f"recall_at_{k}": round(hits_at_k[k] / total, 6) for k in ks}
    by_body = {
        body: {
            "count": body_totals[body],
            **{f"recall_at_{k}": round(body_hits[body][k] / body_totals[body], 6) for k in ks},
        }
        for body in sorted(body_totals)
    }

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit_sha": _get_git_commit_sha(),
        "val_path": str(val_path),
        "num_queries": total,
        "rrf_k": retriever.rrf_k,
        "w_dense": retriever.w_dense,
        "w_bm25": retriever.w_bm25,
        "top_k_dense": retriever.top_k_dense,
        "top_k_bm25": retriever.top_k_bm25,
        **recalls,
        "by_body": by_body,
    }

    if history_path is not None:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(report) + "\n")

    return report


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for retrieval recall evaluation."""
    parser = argparse.ArgumentParser(
        description="Benchmark HybridRetriever Recall@5, Recall@20, and Recall@40."
    )
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--faiss-dir", type=Path, default=DEFAULT_FAISS_DIR)
    parser.add_argument("--bm25-dir", type=Path, default=DEFAULT_BM25_DIR)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--w-dense", type=float, default=1.0)
    parser.add_argument("--w-bm25", type=float, default=1.0)
    parser.add_argument("--top-k-dense", type=int, default=50)
    parser.add_argument("--top-k-bm25", type=int, default=50)
    parser.add_argument("--include-options", action="store_true", default=False)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--no-log-history", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    retriever = HybridRetriever(
        db_path=args.db_path,
        faiss_dir=args.faiss_dir,
        bm25_dir=args.bm25_dir,
        model_name=args.model_name,
        rrf_k=args.rrf_k,
        w_dense=args.w_dense,
        w_bm25=args.w_bm25,
        top_k_dense=args.top_k_dense,
        top_k_bm25=args.top_k_bm25,
    )
    history_path = None if args.no_log_history else args.history_path
    report = evaluate_retrieval_recall(
        args.val_path,
        retriever,
        include_options=args.include_options,
        history_path=history_path,
    )
    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
