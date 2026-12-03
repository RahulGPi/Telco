"""Multi-metric Zindi Accuracy + Token Efficiency scorer with 80% eligibility gate."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import tiktoken
from pydantic import BaseModel, Field

from telco_rag.eval.validator import (
    ENCODING_NAME,
    MAX_PROMPT_TOKENS,
    ValidationReport,
    count_tokens,
    validate_submission,
)

logger = logging.getLogger(__name__)

ACCURACY_THRESHOLD = 0.80
DEFAULT_HISTORY_PATH = Path("configs/eval_history.jsonl")


class TruthRecord(BaseModel):
    """Normalized ground-truth evaluation record."""

    ID: str
    question_type: str = "UNKNOWN"
    question: str = ""
    answer: str
    body: str = "unknown"


class BreakdownStats(BaseModel):
    """Accuracy breakdown for a slice (standards body or question type)."""

    count: int
    correct: int
    accuracy: float


class EvalReport(BaseModel):
    """Structured multi-metric evaluation report."""

    valid: bool
    eligible: bool
    eligibility_status: str
    accuracy: float
    correct_count: int
    total_count: int
    total_tokens: int
    mean_tokens: float
    p50_tokens: float
    p95_tokens: float
    max_tokens: int
    token_efficiency: float
    token_efficiency_curves: dict[str, float]
    combined_score: float
    combined_scores: dict[str, float]
    by_body: dict[str, BreakdownStats] = Field(default_factory=dict)
    by_question_type: dict[str, BreakdownStats] = Field(default_factory=dict)
    validation: ValidationReport


def _percentile(sorted_vals: Sequence[int], q: float) -> float:
    """Compute linear-interpolated percentile in [0, 1] over sorted integers."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def compute_token_efficiency_curves(mean_tokens: float) -> dict[str, float]:
    """Compute baseline-850, linear-4096, and draft-2000 token efficiency curves."""
    b_850 = 850.0 / (850.0 + mean_tokens) if mean_tokens >= 0 else 0.0
    linear_4096 = max(0.0, min(1.0, 1.0 - (mean_tokens / 4096.0)))
    draft_2000 = 2000.0 / (2000.0 + mean_tokens) if mean_tokens >= 0 else 0.0
    return {
        "baseline_850": round(b_850, 6),
        "linear_4096": round(linear_4096, 6),
        "draft_2000": round(draft_2000, 6),
    }


def load_truth_records(truth_path: Path) -> list[TruthRecord]:
    """Load ground-truth records from CSV or JSONL."""
    if truth_path.suffix.lower() == ".jsonl":
        records: list[TruthRecord] = []
        with truth_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                records.append(
                    TruthRecord(
                        ID=str(row["ID"]),
                        question_type=str(row.get("question_type") or "UNKNOWN"),
                        question=str(row.get("question") or ""),
                        answer=str(row["answer"]),
                        body=str(row.get("body") or "unknown"),
                    )
                )
        return records

    with truth_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "ID" not in reader.fieldnames or "answer" not in reader.fieldnames:
            raise ValueError(
                f"Truth CSV must contain 'ID' and 'answer' columns: {truth_path}"
            )
        records = []
        for row in reader:
            records.append(
                TruthRecord(
                    ID=str(row["ID"]),
                    question_type=str(row.get("question_type") or "UNKNOWN"),
                    question=str(row.get("question") or ""),
                    answer=str(row["answer"]),
                    body=str(row.get("body") or "unknown"),
                )
            )
        return records


def _validate_against_truth(
    pred_path: Path,
    truth_path: Path,
    truth_records: Sequence[TruthRecord],
    *,
    max_tokens: int = MAX_PROMPT_TOKENS,
) -> ValidationReport:
    """Validate submission CSV against either a CSV or JSONL truth file."""
    if truth_path.suffix.lower() != ".jsonl":
        return validate_submission(pred_path, truth_path, max_tokens=max_tokens)

    # Materialize a sibling-free in-memory reference CSV check via temp file only if needed;
    # simpler: write normalized ref rows to a temporary CSV in memory? No, reuse validator cleanly
    # by writing a transient CSV inside truth_path's parent? Avoid touching disk; instead use tempfile.
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".csv", newline="", delete=True
    ) as tmp:
        writer = csv.writer(tmp)
        writer.writerow(["ID", "question"])
        for rec in truth_records:
            writer.writerow([rec.ID, rec.question])
        tmp.flush()
        return validate_submission(pred_path, Path(tmp.name), max_tokens=max_tokens)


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


def append_eval_history(
    report: EvalReport,
    *,
    history_path: Path,
    pred_path: Path,
    truth_path: Path,
) -> dict[str, Any]:
    """Append an experiment summary record to configs/eval_history.jsonl."""
    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit_sha": _get_git_commit_sha(),
        "pred_path": str(pred_path),
        "truth_path": str(truth_path),
        "valid": report.valid,
        "eligible": report.eligible,
        "eligibility_status": report.eligibility_status,
        "accuracy": report.accuracy,
        "mean_tokens": report.mean_tokens,
        "token_efficiency": report.token_efficiency,
        "combined_score": report.combined_score,
        "combined_scores": report.combined_scores,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def score_submission(
    pred_path: Path,
    truth_path: Path,
    *,
    max_tokens: int = MAX_PROMPT_TOKENS,
    accuracy_threshold: float = ACCURACY_THRESHOLD,
    history_path: Path | None = None,
) -> EvalReport:
    """Validate and score a submission CSV against ground truth."""
    truth_records = load_truth_records(truth_path)
    truth_by_id = {rec.ID: rec for rec in truth_records}
    validation = _validate_against_truth(
        pred_path, truth_path, truth_records, max_tokens=max_tokens
    )

    enc = tiktoken.get_encoding(ENCODING_NAME)
    token_counts: list[int] = []
    correct_count = 0
    total_count = 0

    body_buckets: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    qtype_buckets: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    with pred_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames and set(reader.fieldnames) >= {"ID", "input_prompt", "answer"}:
            for row in reader:
                row_id = row.get("ID") or ""
                truth = truth_by_id.get(row_id)
                if truth is None:
                    continue
                total_count += 1
                prompt = row.get("input_prompt") or ""
                tok_len = count_tokens(prompt, encoding=enc) if prompt else 0
                token_counts.append(tok_len)

                is_correct = (row.get("answer") or "") == truth.answer
                if is_correct:
                    correct_count += 1

                body_buckets[truth.body][0] += 1
                body_buckets[truth.body][1] += int(is_correct)
                qtype_buckets[truth.question_type][0] += 1
                qtype_buckets[truth.question_type][1] += int(is_correct)

    accuracy = (correct_count / total_count) if total_count else 0.0
    sorted_tokens = sorted(token_counts)
    total_tokens = sum(sorted_tokens)
    mean_tokens = (total_tokens / len(sorted_tokens)) if sorted_tokens else 0.0
    p50_tokens = _percentile(sorted_tokens, 0.50)
    p95_tokens = _percentile(sorted_tokens, 0.95)
    max_toks = max(sorted_tokens) if sorted_tokens else 0

    eff_curves = compute_token_efficiency_curves(mean_tokens)
    combined_scores = {
        name: round(0.7 * accuracy + 0.3 * eff, 6)
        for name, eff in eff_curves.items()
    }

    eligible = bool(validation.valid and accuracy >= accuracy_threshold)
    if not validation.valid:
        eligibility_status = "DISQUALIFIED_INVALID_SUBMISSION"
    elif accuracy < accuracy_threshold:
        eligibility_status = "DISQUALIFIED"
    else:
        eligibility_status = "ELIGIBLE"

    by_body = {
        k: BreakdownStats(
            count=counts[0],
            correct=counts[1],
            accuracy=round(counts[1] / counts[0], 6) if counts[0] else 0.0,
        )
        for k, counts in sorted(body_buckets.items())
    }
    by_question_type = {
        k: BreakdownStats(
            count=counts[0],
            correct=counts[1],
            accuracy=round(counts[1] / counts[0], 6) if counts[0] else 0.0,
        )
        for k, counts in sorted(qtype_buckets.items())
    }

    report = EvalReport(
        valid=validation.valid,
        eligible=eligible,
        eligibility_status=eligibility_status,
        accuracy=round(accuracy, 6),
        correct_count=correct_count,
        total_count=total_count,
        total_tokens=total_tokens,
        mean_tokens=round(mean_tokens, 4),
        p50_tokens=round(p50_tokens, 4),
        p95_tokens=round(p95_tokens, 4),
        max_tokens=max_toks,
        token_efficiency=eff_curves["baseline_850"],
        token_efficiency_curves=eff_curves,
        combined_score=combined_scores["baseline_850"],
        combined_scores=combined_scores,
        by_body=by_body,
        by_question_type=by_question_type,
        validation=validation,
    )

    if history_path is not None:
        append_eval_history(
            report,
            history_path=history_path,
            pred_path=pred_path,
            truth_path=truth_path,
        )

    return report


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the Zindi scorer."""
    parser = argparse.ArgumentParser(
        description="Score TelcoRetrieve submission CSV for accuracy, token efficiency, and 80% gate."
    )
    parser.add_argument("--pred", type=Path, required=True, help="Submission CSV path.")
    parser.add_argument("--truth", type=Path, required=True, help="Truth CSV or JSONL path.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path.")
    parser.add_argument(
        "--history-path",
        type=Path,
        default=DEFAULT_HISTORY_PATH,
        help="Experiment log JSONL path (default: configs/eval_history.jsonl).",
    )
    parser.add_argument(
        "--no-log-history",
        action="store_true",
        default=False,
        help="Disable appending to eval_history.jsonl.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    history_path = None if args.no_log_history else args.history_path

    report = score_submission(
        args.pred,
        args.truth,
        history_path=history_path,
    )

    rendered = json.dumps(report.model_dump(), indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")

    print(rendered)
    if not report.valid:
        logger.error("Submission failed validation: %s", report.validation.issue_counts)
        return 1
    if not report.eligible:
        logger.warning(
            "DISQUALIFIED: accuracy %.2f%% is below 80.0%% gate.",
            report.accuracy * 100.0,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
