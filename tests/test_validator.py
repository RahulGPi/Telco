from __future__ import annotations

import csv
from pathlib import Path

import tiktoken

from telco_rag.eval.validator import main, validate_submission


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _make_ref(tmp_path: Path) -> Path:
    ref_path = tmp_path / "ref.csv"
    _write_csv(
        ref_path,
        ["ID", "question_type", "question", "options", "answer"],
        [
            ["VAL_0001", "MCQ", "Which timer starts on reconfigurationWithSync?", '{"A":"T300","B":"T304"}', "B"],
            ["VAL_0002", "TF", "Does T304 expiry trigger re-establishment?", "", "TRUE"],
        ],
    )
    return ref_path


def test_validator_accepts_valid_submission_and_exact_4096_tokens(tmp_path: Path) -> None:
    ref_path = _make_ref(tmp_path)
    enc = tiktoken.get_encoding("cl100k_base")
    base_q = "Context: TS 38.331. Question: Which timer starts on reconfigurationWithSync? Answer:"
    base_tokens = enc.encode(base_q, disallowed_special=())
    filler_tokens = enc.encode(" word", disallowed_special=()) * (4096 - len(base_tokens))
    exact_4096_prompt = base_q + enc.decode(filler_tokens)
    assert len(enc.encode(exact_4096_prompt, disallowed_special=())) == 4096

    pred_path = tmp_path / "sub.csv"
    _write_csv(
        pred_path,
        ["ID", "input_prompt", "answer"],
        [
            ["VAL_0001", exact_4096_prompt, "B"],
            ["VAL_0002", "Question: Does T304 expiry trigger re-establishment?", "TRUE"],
        ],
    )

    report = validate_submission(pred_path, ref_path)
    assert report.valid is True
    assert report.max_prompt_tokens == 4096
    assert report.issues == []
    assert main(["--pred", str(pred_path), "--ref", str(ref_path)]) == 0


def test_validator_rejects_bad_header(tmp_path: Path) -> None:
    ref_path = _make_ref(tmp_path)
    pred_path = tmp_path / "sub.csv"
    _write_csv(
        pred_path,
        ["id", "input_prompt", "answer"],
        [
            ["VAL_0001", "Which timer starts on reconfigurationWithSync?", "B"],
            ["VAL_0002", "Does T304 expiry trigger re-establishment?", "TRUE"],
        ],
    )

    report = validate_submission(pred_path, ref_path)
    assert report.valid is False
    assert "invalid_header" in report.issue_counts
    assert main(["--pred", str(pred_path), "--ref", str(ref_path)]) == 1


def test_validator_rejects_id_mismatch_and_duplicates(tmp_path: Path) -> None:
    ref_path = _make_ref(tmp_path)
    pred_path = tmp_path / "sub.csv"
    _write_csv(
        pred_path,
        ["ID", "input_prompt", "answer"],
        [
            ["VAL_0001", "Which timer starts on reconfigurationWithSync?", "B"],
            ["VAL_0001", "Which timer starts on reconfigurationWithSync?", "B"],
            ["VAL_9999", "Extra row?", "A"],
        ],
    )

    report = validate_submission(pred_path, ref_path)
    assert report.valid is False
    assert report.issue_counts["duplicate_id"] == 1
    assert report.issue_counts["extra_id"] == 1
    assert report.issue_counts["missing_id"] == 1


def test_validator_rejects_4097_tokens_invalid_answers_and_stripped_question(
    tmp_path: Path,
) -> None:
    ref_path = _make_ref(tmp_path)
    enc = tiktoken.get_encoding("cl100k_base")
    q1 = "Which timer starts on reconfigurationWithSync?"
    q1_len = len(enc.encode(q1, disallowed_special=()))
    over_prompt = q1 + enc.decode(enc.encode(" pad", disallowed_special=()) * (4097 - q1_len))
    assert len(enc.encode(over_prompt, disallowed_special=())) == 4097

    pred_path = tmp_path / "sub.csv"
    _write_csv(
        pred_path,
        ["ID", "input_prompt", "answer"],
        [
            ["VAL_0001", over_prompt, "B "],
            ["VAL_0002", "Just some unrelated context without the question", "true"],
        ],
    )

    report = validate_submission(pred_path, ref_path)
    assert report.valid is False
    assert report.issue_counts["token_limit_exceeded"] == 1
    assert report.issue_counts["invalid_answer"] == 2
    assert report.issue_counts["missing_question_text"] == 1
