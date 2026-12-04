#!/usr/bin/env python3
"""Export cached pruned contexts for validation JSONL or Zindi Test.csv."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Sequence

from telco_rag.rerank.pruner import ContextPruner, DEFAULT_MAX_CONTEXT_TOKENS, DEFAULT_TOP_CHUNKS
from telco_rag.rerank.reranker import DEFAULT_RERANKER_MODEL, OTelReranker
from telco_rag.retrieval.hybrid import (
    DEFAULT_BM25_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_FAISS_DIR,
    DEFAULT_MODEL_NAME,
    HybridRetriever,
)

logger = logging.getLogger(__name__)

DEFAULT_TOP_K_RRF = 40


def _parse_options(row: dict[str, Any]) -> dict[str, str] | None:
    raw_opts = row.get("options")
    if isinstance(raw_opts, dict):
        return {str(k): str(v) for k, v in raw_opts.items()}
    if isinstance(raw_opts, str) and raw_opts.strip():
        parsed = json.loads(raw_opts)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}

    # Fallback for split option_A..option_E or A..E columns in CSVs.
    opts: dict[str, str] = {}
    for letter in ("A", "B", "C", "D", "E"):
        val = row.get(f"option_{letter}") or row.get(f"option_{letter.lower()}") or row.get(letter)
        if isinstance(val, str) and val.strip():
            opts[letter] = val.strip()
    return opts or None


def load_question_rows(in_path: Path) -> list[dict[str, Any]]:
    """Load question rows from `.jsonl` or `.csv`."""
    rows: list[dict[str, Any]] = []
    if in_path.suffix.lower() == ".jsonl":
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    with in_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(dict(row))
    return rows


def _format_retrieval_query(
    question: str, options: dict[str, str] | None, *, include_options: bool
) -> str:
    if include_options and options:
        opts = " ".join(f"{k}: {v}" for k, v in sorted(options.items()))
        return f"{question}\n{opts}".strip()
    return question


def export_pruned_contexts(
    in_path: Path,
    out_path: Path,
    *,
    retriever: HybridRetriever,
    pruner: ContextPruner,
    top_k_rrf: int = DEFAULT_TOP_K_RRF,
    include_options: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run retrieval + two-stage pruning and cache compact JSONL context records."""
    rows = load_question_rows(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    if overwrite and out_path.exists():
        out_path.unlink()
    elif out_path.exists():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    existing = json.loads(stripped)
                    if existing.get("ID"):
                        seen_ids.add(str(existing["ID"]))
                except json.JSONDecodeError:
                    continue

    exported_count = 0
    token_lengths: list[int] = []
    gold_total = 0
    gold_hits = 0

    with out_path.open("a", encoding="utf-8") as out_fh:
        for row in rows:
            item_id = str(row["ID"])
            if item_id in seen_ids:
                continue

            question = str(row["question"])
            options = _parse_options(row)
            qtype = str(row.get("question_type") or ("MCQ" if options else "TF"))

            query_text = _format_retrieval_query(
                question, options, include_options=include_options
            )
            rrf_candidates = retriever.retrieve(query_text, top_k=top_k_rrf)
            pruned_context, meta = pruner.prune(question, rrf_candidates)

            record: dict[str, Any] = {
                "ID": item_id,
                "question_type": qtype,
                "question": question,
                "options": options,
                "pruned_context": pruned_context,
                "context_tokens": int(meta["context_tokens"]),
                "top_chunk_ids": list(meta["top_chunk_ids"]),
                "selected_chunk_ids": list(meta["selected_chunk_ids"]),
            }

            if row.get("answer") is not None and str(row.get("answer")).strip():
                record["answer"] = str(row["answer"]).strip()

            gold_chunk_id = row.get("gold_chunk_id")
            if gold_chunk_id is not None and str(gold_chunk_id).strip():
                gold_id_str = str(gold_chunk_id).strip()
                hit = gold_id_str in record["top_chunk_ids"]
                record["gold_chunk_id"] = gold_id_str
                record["gold_chunk_hit"] = hit
                gold_total += 1
                gold_hits += int(hit)

            out_fh.write(json.dumps(record) + "\n")
            out_fh.flush()
            seen_ids.add(item_id)
            exported_count += 1
            token_lengths.append(record["context_tokens"])

    mean_tokens = (sum(token_lengths) / len(token_lengths)) if token_lengths else 0.0
    summary: dict[str, Any] = {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "total_input_rows": len(rows),
        "exported_new_rows": exported_count,
        "mean_context_tokens": round(mean_tokens, 2),
        "max_context_tokens": max(token_lengths) if token_lengths else 0,
    }
    if gold_total > 0:
        summary["gold_chunk_hit_rate"] = round(gold_hits / gold_total, 6)
        summary["gold_hits"] = gold_hits
        summary["gold_total"] = gold_total
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for exporting cached pruned contexts."""
    parser = argparse.ArgumentParser(
        description="Run HybridRetriever + ContextPruner and export cached JSONL contexts."
    )
    parser.add_argument("--in-path", type=Path, required=True)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--faiss-dir", type=Path, default=DEFAULT_FAISS_DIR)
    parser.add_argument("--bm25-dir", type=Path, default=DEFAULT_BM25_DIR)
    parser.add_argument("--embed-model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--top-k-rrf", type=int, default=DEFAULT_TOP_K_RRF)
    parser.add_argument("--top-chunks", type=int, default=DEFAULT_TOP_CHUNKS)
    parser.add_argument("--max-context-tokens", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    parser.add_argument("--include-options", action="store_true", default=False)
    parser.add_argument("--overwrite", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    retriever = HybridRetriever(
        db_path=args.db_path,
        faiss_dir=args.faiss_dir,
        bm25_dir=args.bm25_dir,
        model_name=args.embed_model,
        top_k_dense=max(50, args.top_k_rrf),
        top_k_bm25=max(50, args.top_k_rrf),
    )
    reranker = OTelReranker(model_name_or_path=args.reranker_model)
    pruner = ContextPruner(
        reranker,
        top_chunks=args.top_chunks,
        max_context_tokens=args.max_context_tokens,
    )
    summary = export_pruned_contexts(
        args.in_path,
        args.out_path,
        retriever=retriever,
        pruner=pruner,
        top_k_rrf=args.top_k_rrf,
        include_options=args.include_options,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
