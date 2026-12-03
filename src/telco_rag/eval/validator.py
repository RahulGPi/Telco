"""Strict Zindi submission CSV validator and prompt-integrity gatekeeper."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import tiktoken
from pydantic import BaseModel, Field

REQUIRED_COLUMNS: list[str] = ["ID", "input_prompt", "answer"]
VALID_ANSWERS: frozenset[str] = frozenset({"A", "B", "C", "D", "E", "TRUE", "FALSE"})
MAX_PROMPT_TOKENS: int = 4096
ENCODING_NAME: str = "cl100k_base"

# Allow large prompt cells without hitting Python's 131 KB csv default limit.
csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))


class ValidationIssue(BaseModel):
    """Single validation violation found in a submission CSV."""

    code: str
    row_id: str | None = None
    message: str


class ValidationReport(BaseModel):
    """Structured result returned by validate_submission."""

    valid: bool
    pred_path: str
    ref_path: str
    pred_row_count: int
    ref_row_count: int
    max_prompt_tokens: int
    mean_prompt_tokens: float
    issues: list[ValidationIssue] = Field(default_factory=list)
    issue_counts: dict[str, int] = Field(default_factory=dict)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def count_tokens(text: str, encoding: tiktoken.Encoding | None = None) -> int:
    """Count tokens using cl100k_base without failing on special-token literals."""
    enc = encoding or tiktoken.get_encoding(ENCODING_NAME)
    return len(enc.encode(text, disallowed_special=()))


def load_reference_questions(ref_path: Path) -> tuple[list[str], dict[str, str]]:
    """Load ordered IDs and ID -> question mapping from reference Test/Val CSV."""
    with ref_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Reference CSV is empty: {ref_path}")
        if "ID" not in reader.fieldnames or "question" not in reader.fieldnames:
            raise ValueError(
                f"Reference CSV must contain 'ID' and 'question' columns; got {reader.fieldnames}"
            )
        ref_ids: list[str] = []
        id_to_question: dict[str, str] = {}
        for row in reader:
            row_id = row.get("ID") or ""
            ref_ids.append(row_id)
            id_to_question[row_id] = row.get("question") or ""
    return ref_ids, id_to_question


def validate_submission(
    pred_path: Path,
    ref_path: Path,
    *,
    max_tokens: int = MAX_PROMPT_TOKENS,
) -> ValidationReport:
    """Validate submission CSV schema, IDs, answers, token budget, and question integrity."""
    issues: list[ValidationIssue] = []

    ref_ids, id_to_question = load_reference_questions(ref_path)
    ref_id_set = set(ref_ids)

    with pred_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            issues.append(
                ValidationIssue(code="empty_file", message="Submission CSV is empty.")
            )
            return ValidationReport(
                valid=False,
                pred_path=str(pred_path),
                ref_path=str(ref_path),
                pred_row_count=0,
                ref_row_count=len(ref_ids),
                max_prompt_tokens=0,
                mean_prompt_tokens=0.0,
                issues=issues,
                issue_counts={"empty_file": 1},
            )

        if header != REQUIRED_COLUMNS:
            issues.append(
                ValidationIssue(
                    code="invalid_header",
                    message=f"Expected exact header {REQUIRED_COLUMNS}, got {header}.",
                )
            )
            counts = Counter(i.code for i in issues)
            return ValidationReport(
                valid=False,
                pred_path=str(pred_path),
                ref_path=str(ref_path),
                pred_row_count=0,
                ref_row_count=len(ref_ids),
                max_prompt_tokens=0,
                mean_prompt_tokens=0.0,
                issues=issues,
                issue_counts=dict(counts),
            )

        enc = tiktoken.get_encoding(ENCODING_NAME)
        seen_ids: set[str] = set()
        duplicate_ids: set[str] = set()
        pred_row_count = 0
        token_counts: list[int] = []

        for line_num, raw_row in enumerate(reader, start=2):
            if len(raw_row) != len(REQUIRED_COLUMNS):
                issues.append(
                    ValidationIssue(
                        code="malformed_row",
                        message=f"Line {line_num} has {len(raw_row)} columns; expected 3.",
                    )
                )
                continue

            pred_row_count += 1
            row_id, input_prompt, answer = raw_row

            if not row_id or row_id != row_id.strip():
                issues.append(
                    ValidationIssue(
                        code="invalid_id",
                        row_id=row_id,
                        message=f"Line {line_num}: ID '{row_id}' is empty or has surrounding whitespace.",
                    )
                )

            if row_id in seen_ids:
                duplicate_ids.add(row_id)
                issues.append(
                    ValidationIssue(
                        code="duplicate_id",
                        row_id=row_id,
                        message=f"Duplicate ID '{row_id}' at line {line_num}.",
                    )
                )
            seen_ids.add(row_id)

            if row_id not in ref_id_set:
                issues.append(
                    ValidationIssue(
                        code="extra_id",
                        row_id=row_id,
                        message=f"ID '{row_id}' is not present in reference CSV.",
                    )
                )

            if not input_prompt or not input_prompt.strip():
                issues.append(
                    ValidationIssue(
                        code="empty_prompt",
                        row_id=row_id,
                        message=f"ID '{row_id}' has an empty input_prompt.",
                    )
                )
                tok_len = 0
            else:
                tok_len = count_tokens(input_prompt, encoding=enc)
                if tok_len > max_tokens:
                    issues.append(
                        ValidationIssue(
                            code="token_limit_exceeded",
                            row_id=row_id,
                            message=(
                                f"ID '{row_id}' input_prompt has {tok_len} tokens "
                                f"(limit {max_tokens})."
                            ),
                        )
                    )

                ref_q = id_to_question.get(row_id, "")
                if ref_q:
                    norm_q = _normalize_text(ref_q)
                    norm_p = _normalize_text(input_prompt)
                    if norm_q and norm_q not in norm_p:
                        issues.append(
                            ValidationIssue(
                                code="missing_question_text",
                                row_id=row_id,
                                message=(
                                    f"ID '{row_id}' input_prompt does not contain "
                                    "the reference question text."
                                ),
                            )
                        )
            token_counts.append(tok_len)

            if answer not in VALID_ANSWERS:
                issues.append(
                    ValidationIssue(
                        code="invalid_answer",
                        row_id=row_id,
                        message=(
                            f"ID '{row_id}' answer {answer!r} is not strictly in "
                            f"{sorted(VALID_ANSWERS)}."
                        ),
                    )
                )

    missing_ids = sorted(ref_id_set - seen_ids)
    for missing_id in missing_ids:
        issues.append(
            ValidationIssue(
                code="missing_id",
                row_id=missing_id,
                message=f"Reference ID '{missing_id}' is missing from submission.",
            )
        )

    issue_counts = dict(Counter(issue.code for issue in issues))
    max_pt = max(token_counts) if token_counts else 0
    mean_pt = (sum(token_counts) / len(token_counts)) if token_counts else 0.0

    return ValidationReport(
        valid=len(issues) == 0 and not duplicate_ids,
        pred_path=str(pred_path),
        ref_path=str(ref_path),
        pred_row_count=pred_row_count,
        ref_row_count=len(ref_ids),
        max_prompt_tokens=max_pt,
        mean_prompt_tokens=round(mean_pt, 4),
        issues=issues,
        issue_counts=issue_counts,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for the submission validator."""
    parser = argparse.ArgumentParser(
        description="Validate Zindi TelcoRetrieve submission CSV against schema & prompt rules."
    )
    parser.add_argument("--pred", type=Path, required=True, help="Submission CSV path.")
    parser.add_argument("--ref", type=Path, required=True, help="Reference Test/Val CSV path.")
    parser.add_argument("--max-tokens", type=int, default=MAX_PROMPT_TOKENS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on valid submission, 1 on any violation."""
    args = build_parser().parse_args(argv)
    report = validate_submission(args.pred, args.ref, max_tokens=args.max_tokens)
    print(json.dumps(report.model_dump(), indent=2))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
