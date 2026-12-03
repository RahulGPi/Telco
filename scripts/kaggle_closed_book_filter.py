#!/usr/bin/env python3
"""Closed-book filter using Gemma 3n next-token logits (Kaggle 2x T4 / AMD ROCm)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel

from telco_rag.synth.generate_qa import ValidationCandidate

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "google/gemma-3n-e4b-it"
DEFAULT_IN_PATH = Path("data/processed/val_candidates.jsonl")
DEFAULT_OUT_JSONL = Path("data/processed/val_300_hard.jsonl")
DEFAULT_OUT_CSV = Path("data/processed/val_300_hard.csv")

ZINDI_CSV_COLUMNS: tuple[str, ...] = (
    "ID",
    "question_type",
    "question",
    "options",
    "answer",
)


class ScoredCandidate(BaseModel):
    """ValidationCandidate enriched with closed-book model prediction and margin."""

    candidate: ValidationCandidate
    closed_book_pred: str
    closed_book_correct: bool
    closed_book_margin: float
    label_logits: dict[str, float]


ScoredCandidate.model_rebuild(
    _types_namespace={"ValidationCandidate": ValidationCandidate}
)


def build_closed_book_prompt(
    candidate: ValidationCandidate,
    tokenizer: Any | None = None,
) -> str:
    """Format a zero-context prompt expecting only the answer label next token."""
    if candidate.question_type == "MCQ":
        assert candidate.options is not None
        option_lines = "\n".join(
            f"{k}: {v}" for k, v in sorted(candidate.options.items())
        )
        valid_keys = ", ".join(sorted(candidate.options.keys()))
        user_text = (
            f"Answer the following telecom standards multiple-choice question. "
            f"Reply with ONLY the single option letter ({valid_keys}).\n\n"
            f"Question: {candidate.question}\n"
            f"Options:\n{option_lines}\n"
            f"Answer:"
        )
    else:
        user_text = (
            "Answer the following telecom standards True/False question. "
            "Reply with ONLY TRUE or FALSE.\n\n"
            f"Question: {candidate.question}\n"
            "Answer:"
        )

    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except Exception:
            pass
    return user_text


def _candidate_surface_forms(label: str) -> list[str]:
    forms = [label, f" {label}"]
    if len(label) > 1:
        cap = label.capitalize()
        forms.extend([cap, f" {cap}"])
    seen: set[str] = set()
    unique: list[str] = []
    for form in forms:
        if form not in seen:
            seen.add(form)
            unique.append(form)
    return unique


def resolve_label_token_ids(
    tokenizer: Any,
    labels: Sequence[str],
) -> dict[str, list[int]]:
    """Map each valid label (A-E or TRUE/FALSE) to candidate vocabulary token IDs."""
    mapping: dict[str, list[int]] = {}
    for label in labels:
        single_ids: list[int] = []
        fallback_ids: list[int] = []
        for form in _candidate_surface_forms(label):
            encoded = tokenizer.encode(form, add_special_tokens=False)
            if not encoded:
                continue
            if len(encoded) == 1:
                single_ids.append(int(encoded[0]))
            else:
                fallback_ids.append(int(encoded[0]))
        chosen = single_ids if single_ids else fallback_ids
        if not chosen:
            raise ValueError(f"Tokenizer produced no token IDs for label '{label}'.")
        # Preserve order while deduplicating.
        mapping[label] = list(dict.fromkeys(chosen))
    return mapping


def _extract_last_token_logits(logits: Any) -> list[float]:
    """Extract 1D vocab logit vector from [batch, seq, vocab], [seq, vocab], or 1D tensor/list."""
    obj = logits
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "float"):
        obj = obj.float()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "tolist"):
        data = obj.tolist()
    else:
        data = list(obj)

    while isinstance(data, list) and data and isinstance(data[0], list):
        # For [batch, seq, vocab] take batch 0, then last sequence step (-1).
        if isinstance(data[0][0], list):
            data = data[0][-1]
        else:
            data = data[-1]

    return [float(x) for x in data]


def score_label_logits(
    next_token_logits: Any,
    label_token_ids: dict[str, list[int]],
) -> tuple[str, float, dict[str, float]]:
    """Select top label and compute (top1 - top2) logit margin over valid labels."""
    if not label_token_ids:
        raise ValueError("label_token_ids must not be empty.")

    vocab_logits = _extract_last_token_logits(next_token_logits)
    label_scores: dict[str, float] = {}
    for label, tids in label_token_ids.items():
        label_scores[label] = max(vocab_logits[tid] for tid in tids)

    ranked = sorted(label_scores.items(), key=lambda item: (-item[1], item[0]))
    top1_label, top1_score = ranked[0]
    margin = (top1_score - ranked[1][1]) if len(ranked) >= 2 else 0.0
    return top1_label, float(margin), label_scores


def valid_labels_for_candidate(candidate: ValidationCandidate) -> list[str]:
    """Return ordered valid answer labels for a ValidationCandidate."""
    if candidate.question_type == "MCQ":
        assert candidate.options is not None
        return sorted(candidate.options.keys())
    return ["TRUE", "FALSE"]


def load_model_and_tokenizer(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    dtype_name: str = "bfloat16",
    quant4bit: bool = False,
    device_map: str = "auto",
) -> tuple[Any, Any]:
    """Load Gemma 3n via pure transformers (4-bit optional on CUDA, bfloat16 default for ROCm)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Choose from {list(dtype_map)}.")
    torch_dtype = dtype_map[dtype_name]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "torch_dtype": torch_dtype,
    }

    if quant4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16 if dtype_name == "float16" else torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.eval()
    return model, tokenizer


def _forward_next_token_logits(model: Any, tokenizer: Any, prompt: str) -> Any:
    """Run a single forward pass without generation and return next-token logits."""
    encoded = tokenizer(prompt, return_tensors="pt")
    try:
        import torch

        device = getattr(model, "device", None)
        if device is not None and hasattr(encoded, "to"):
            encoded = encoded.to(device)
        with torch.no_grad():
            outputs = model(**encoded)
        return outputs.logits
    except ImportError:
        outputs = model(**encoded)
        return outputs.logits


def score_candidates_closed_book(
    candidates: Sequence[ValidationCandidate],
    *,
    model: Any,
    tokenizer: Any,
) -> tuple[list[ScoredCandidate], dict[str, float]]:
    """Score every candidate closed-book and return scored items + summary metrics."""
    scored: list[ScoredCandidate] = []
    label_cache: dict[tuple[str, ...], dict[str, list[int]]] = {}

    for cand in candidates:
        labels = valid_labels_for_candidate(cand)
        cache_key = tuple(labels)
        if cache_key not in label_cache:
            label_cache[cache_key] = resolve_label_token_ids(tokenizer, labels)

        prompt = build_closed_book_prompt(cand, tokenizer=tokenizer)
        logits = _forward_next_token_logits(model, tokenizer, prompt)
        pred, margin, label_logits = score_label_logits(logits, label_cache[cache_key])
        is_correct = pred == cand.answer

        scored.append(
            ScoredCandidate(
                candidate=cand,
                closed_book_pred=pred,
                closed_book_correct=is_correct,
                closed_book_margin=margin,
                label_logits=label_logits,
            )
        )

    total = len(scored)
    correct = sum(1 for s in scored if s.closed_book_correct)
    avg_margin = sum(s.closed_book_margin for s in scored) / total if total else 0.0
    metrics = {
        "total": float(total),
        "correct": float(correct),
        "accuracy": (correct / total) if total else 0.0,
        "avg_margin": avg_margin,
    }
    return scored, metrics


def select_hard_questions(
    scored: Sequence[ScoredCandidate],
    *,
    top_k: int = 300,
) -> list[ScoredCandidate]:
    """Prioritize wrong closed-book answers, then lowest-margin correct answers."""
    if top_k <= 0:
        return []
    ordered = sorted(
        scored,
        key=lambda item: (
            1 if item.closed_book_correct else 0,
            item.closed_book_margin,
            item.candidate.ID,
        ),
    )
    return ordered[:top_k]


def load_candidates_jsonl(path: Path) -> list[ValidationCandidate]:
    """Read ValidationCandidate rows from JSONL."""
    items: list[ValidationCandidate] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                items.append(ValidationCandidate.model_validate_json(stripped))
    return items


def write_hard_outputs(
    selected: Sequence[ScoredCandidate],
    *,
    out_jsonl: Path,
    out_csv: Path,
) -> None:
    """Write selected hard validation items to JSONL (full metadata) and Zindi CSV."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_jsonl.open("w", encoding="utf-8") as jfh:
        for item in selected:
            row = item.candidate.model_dump()
            row["closed_book_pred"] = item.closed_book_pred
            row["closed_book_correct"] = item.closed_book_correct
            row["closed_book_margin"] = item.closed_book_margin
            jfh.write(json.dumps(row) + "\n")

    with out_csv.open("w", encoding="utf-8", newline="") as cfh:
        writer = csv.DictWriter(cfh, fieldnames=list(ZINDI_CSV_COLUMNS))
        writer.writeheader()
        for item in selected:
            c = item.candidate
            writer.writerow(
                {
                    "ID": c.ID,
                    "question_type": c.question_type,
                    "question": c.question,
                    "options": json.dumps(c.options) if c.options is not None else "",
                    "answer": c.answer,
                }
            )


def run_closed_book_filter(
    *,
    in_path: Path,
    out_jsonl: Path,
    out_csv: Path,
    top_k: int = 300,
    model: Any | None = None,
    tokenizer: Any | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    dtype_name: str = "bfloat16",
    quant4bit: bool = False,
    device_map: str = "auto",
) -> dict[str, float]:
    """Load candidates, score closed-book with Gemma 3n, and export hardest top_k."""
    candidates = load_candidates_jsonl(in_path)
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer(
            model_id=model_id,
            dtype_name=dtype_name,
            quant4bit=quant4bit,
            device_map=device_map,
        )

    scored, metrics = score_candidates_closed_book(
        candidates, model=model, tokenizer=tokenizer
    )
    hard = select_hard_questions(scored, top_k=top_k)
    write_hard_outputs(hard, out_jsonl=out_jsonl, out_csv=out_csv)

    logger.info(
        "Closed-book accuracy: %.2f%% (%d/%d), avg_margin=%.4f, exported=%d",
        metrics["accuracy"] * 100.0,
        int(metrics["correct"]),
        int(metrics["total"]),
        metrics["avg_margin"],
        len(hard),
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Kaggle/ROCm closed-book filtering."""
    parser = argparse.ArgumentParser(
        description="Filter val_candidates.jsonl via closed-book Gemma 3n logit scoring."
    )
    parser.add_argument("--in-path", type=Path, default=DEFAULT_IN_PATH)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--top-k", type=int, default=300)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    parser.add_argument(
        "--quant4bit",
        action="store_true",
        default=False,
        help="Load 4-bit quantized model via BitsAndBytes (Kaggle T4 only).",
    )
    parser.add_argument("--device-map", type=str, default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    metrics = run_closed_book_filter(
        in_path=args.in_path,
        out_jsonl=args.out_jsonl,
        out_csv=args.out_csv,
        top_k=args.top_k,
        model_id=args.model_id,
        dtype_name=args.dtype,
        quant4bit=args.quant4bit,
        device_map=args.device_map,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
