from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import tiktoken

from telco_rag.eval.scorer import main, score_submission


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _make_dataset(
    tmp_path: Path, *, total: int, correct: int
) -> tuple[Path, Path]:
    truth_rows: list[list[str]] = []
    pred_rows: list[list[str]] = []
    for i in range(total):
        item_id = f"VAL_{i:04d}"
        qtype = "TF" if i % 4 == 3 else "MCQ"
        gold = "TRUE" if qtype == "TF" else "B"
        wrong = "FALSE" if qtype == "TF" else "A"
        pred = gold if i < correct else wrong
        q_text = f"Question {i} parameter value?"
        truth_rows.append([item_id, qtype, q_text, "", gold])
        pred_rows.append([item_id, f"Context: info. {q_text} Answer:", pred])

    truth_path = tmp_path / f"truth_{total}_{correct}.csv"
    pred_path = tmp_path / f"pred_{total}_{correct}.csv"
    _write_csv(truth_path, ["ID", "question_type", "question", "options", "answer"], truth_rows)
    _write_csv(pred_path, ["ID", "input_prompt", "answer"], pred_rows)
    return pred_path, truth_path


def test_scorer_79_9_percent_disqualified_vs_80_0_eligible(tmp_path: Path) -> None:
    pred_799, truth_799 = _make_dataset(tmp_path, total=1000, correct=799)
    report_799 = score_submission(pred_799, truth_799)
    assert report_799.valid is True
    assert report_799.accuracy == pytest.approx(0.799, abs=1e-6)
    assert report_799.eligible is False
    assert report_799.eligibility_status == "DISQUALIFIED"

    pred_800, truth_800 = _make_dataset(tmp_path, total=1000, correct=800)
    report_800 = score_submission(pred_800, truth_800)
    assert report_800.valid is True
    assert report_800.accuracy == pytest.approx(0.800, abs=1e-6)
    assert report_800.eligible is True
    assert report_800.eligibility_status == "ELIGIBLE"


def test_scorer_4097_token_prompt_fails_validation_and_cli_exits_1(tmp_path: Path) -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    q = "Which timer starts?"
    q_len = len(enc.encode(q, disallowed_special=()))
    over_prompt = q + enc.decode(enc.encode(" tok", disallowed_special=()) * (4097 - q_len))
    assert len(enc.encode(over_prompt, disallowed_special=())) == 4097

    truth_path = tmp_path / "truth.csv"
    pred_path = tmp_path / "pred.csv"
    _write_csv(
        truth_path,
        ["ID", "question_type", "question", "options", "answer"],
        [["VAL_0001", "MCQ", q, '{"A":"T300","B":"T304"}', "B"]],
    )
    _write_csv(
        pred_path,
        ["ID", "input_prompt", "answer"],
        [["VAL_0001", over_prompt, "B"]],
    )

    out_report = tmp_path / "report.json"
    history_path = tmp_path / "eval_history.jsonl"
    rc = main(
        [
            "--pred",
            str(pred_path),
            "--truth",
            str(truth_path),
            "--out",
            str(out_report),
            "--history-path",
            str(history_path),
        ]
    )
    assert rc == 1
    payload = json.loads(out_report.read_text(encoding="utf-8"))
    assert payload["valid"] is False
    assert payload["eligible"] is False
    assert payload["max_tokens"] == 4097
    assert "token_limit_exceeded" in payload["validation"]["issue_counts"]


def test_scorer_exact_token_counts_curves_breakdowns_and_history(tmp_path: Path) -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    prompts = [
        "Context A. Question 1?",
        "Context B with extra specification text. Question 2?",
        "Context C with more details on RRC timer T304. Question 3?",
        "Context D. Question 4?",
        "Context E. Question 5?",
    ]
    expected_lengths = [len(enc.encode(p, disallowed_special=())) for p in prompts]

    truth_path = tmp_path / "truth.jsonl"
    truth_rows = [
        {"ID": "VAL_0001", "question_type": "MCQ", "question": "Question 1?", "answer": "A", "body": "3GPP"},
        {"ID": "VAL_0002", "question_type": "MCQ", "question": "Question 2?", "answer": "B", "body": "3GPP"},
        {"ID": "VAL_0003", "question_type": "MCQ", "question": "Question 3?", "answer": "C", "body": "ETSI"},
        {"ID": "VAL_0004", "question_type": "TF", "question": "Question 4?", "answer": "TRUE", "body": "ETSI"},
        {"ID": "VAL_0005", "question_type": "TF", "question": "Question 5?", "answer": "FALSE", "body": "CAMARA"},
    ]
    truth_path.write_text(
        "\n".join(json.dumps(r) for r in truth_rows) + "\n", encoding="utf-8"
    )

    pred_path = tmp_path / "pred.csv"
    _write_csv(
        pred_path,
        ["ID", "input_prompt", "answer"],
        [
            ["VAL_0001", prompts[0], "A"],
            ["VAL_0002", prompts[1], "B"],
            ["VAL_0003", prompts[2], "C"],
            ["VAL_0004", prompts[3], "TRUE"],
            ["VAL_0005", prompts[4], "TRUE"],  # 4/5 = 80%
        ],
    )

    history_path = tmp_path / "eval_history.jsonl"
    out_report = tmp_path / "report.json"
    rc = main(
        [
            "--pred",
            str(pred_path),
            "--truth",
            str(truth_path),
            "--out",
            str(out_report),
            "--history-path",
            str(history_path),
        ]
    )
    assert rc == 0

    report = json.loads(out_report.read_text(encoding="utf-8"))
    mean_tok = sum(expected_lengths) / len(expected_lengths)
    assert report["valid"] is True
    assert report["eligible"] is True
    assert report["accuracy"] == pytest.approx(0.8, abs=1e-6)
    assert report["total_tokens"] == sum(expected_lengths)
    assert report["mean_tokens"] == pytest.approx(mean_tok, abs=1e-4)
    assert report["max_tokens"] == max(expected_lengths)

    exp_850 = 850.0 / (850.0 + mean_tok)
    exp_lin = max(0.0, min(1.0, 1.0 - (mean_tok / 4096.0)))
    exp_2000 = 2000.0 / (2000.0 + mean_tok)
    assert report["token_efficiency_curves"]["baseline_850"] == pytest.approx(exp_850, abs=1e-5)
    assert report["token_efficiency_curves"]["linear_4096"] == pytest.approx(exp_lin, abs=1e-5)
    assert report["token_efficiency_curves"]["draft_2000"] == pytest.approx(exp_2000, abs=1e-5)
    assert report["combined_score"] == pytest.approx(0.7 * 0.8 + 0.3 * exp_850, abs=1e-5)

    assert report["by_body"]["3GPP"]["accuracy"] == 1.0
    assert report["by_body"]["ETSI"]["accuracy"] == 1.0
    assert report["by_body"]["CAMARA"]["accuracy"] == 0.0
    assert report["by_question_type"]["MCQ"]["accuracy"] == 1.0
    assert report["by_question_type"]["TF"]["accuracy"] == 0.5

    history_lines = history_path.read_text(encoding="utf-8").splitlines()
    assert len(history_lines) == 1
    hist_entry = json.loads(history_lines[0])
    assert hist_entry["eligible"] is True
    assert hist_entry["accuracy"] == pytest.approx(0.8, abs=1e-6)
