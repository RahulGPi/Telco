from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from telco_rag.synth.generate_qa import ValidationCandidate

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "kaggle_closed_book_filter.py"
)
_SPEC = importlib.util.spec_from_file_location("kaggle_closed_book_filter", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cbf = importlib.util.module_from_spec(_SPEC)
sys.modules["kaggle_closed_book_filter"] = cbf
_SPEC.loader.exec_module(cbf)


class _DummyTensor:
    """Minimal tensor-like object mimicking PyTorch logits without requiring torch."""

    def __init__(self, data: object) -> None:
        self._data = data

    def detach(self) -> "_DummyTensor":
        return self

    def float(self) -> "_DummyTensor":
        return self

    def cpu(self) -> "_DummyTensor":
        return self

    def tolist(self) -> object:
        return self._data


class _DummyTokenizer:
    VOCAB = {
        "A": 0,
        " A": 1,
        "B": 2,
        " B": 3,
        "C": 4,
        " C": 5,
        "D": 6,
        " D": 7,
        "E": 8,
        " E": 9,
        "TRUE": 10,
        " TRUE": 11,
        "True": 12,
        "FALSE": 13,
        " FALSE": 14,
        "False": 15,
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.VOCAB:
            return [self.VOCAB[text]]
        return [16, 17]

    def __call__(self, prompt: str, return_tensors: str = "pt") -> dict[str, object]:
        return {"prompt": prompt, "return_tensors": return_tensors}


class _DummyModel:
    def __init__(self, prompt_to_logits: dict[str, list[float]]) -> None:
        self.prompt_to_logits = prompt_to_logits

    def __call__(self, **inputs: object) -> SimpleNamespace:
        prompt = str(inputs["prompt"])
        for key, vec in self.prompt_to_logits.items():
            if key in prompt:
                return SimpleNamespace(logits=_DummyTensor([[vec]]))
        return SimpleNamespace(logits=_DummyTensor([[[0.0] * 18]]))


def _make_candidate(
    item_id: str,
    *,
    qtype: str = "MCQ",
    question: str,
    answer: str,
) -> ValidationCandidate:
    options = (
        {"A": "T300", "B": "T304", "C": "T310", "D": "T311", "E": "T321"}
        if qtype == "MCQ"
        else None
    )
    return ValidationCandidate(
        ID=item_id,
        question_type=qtype,  # type: ignore[arg-type]
        question=question,
        options=options,
        answer=answer,
        evidence_quote="exact verbatim evidence quote from chunk",
        gold_chunk_id=f"chk_{item_id}",
        body="3GPP",
        doc_id="38331",
        hard_negative_chunk_ids=[],
    )


def test_score_label_logits_picks_top_label_and_margin() -> None:
    tok = _DummyTokenizer()
    label_ids = cbf.resolve_label_token_ids(tok, ["A", "B", "C", "D", "E"])

    vec = [-2.0] * 18
    vec[tok.VOCAB["C"]] = 3.5
    vec[tok.VOCAB[" B"]] = 2.0  # Space-prefixed variant should also be checked.
    logits = _DummyTensor([[vec, vec]])

    pred, margin, scores = cbf.score_label_logits(logits, label_ids)
    assert pred == "C"
    assert abs(margin - 1.5) < 1e-6
    assert scores["B"] == 2.0
    assert scores["C"] == 3.5


def test_run_closed_book_filter_dry_run_prioritizes_wrong_and_low_margin(
    tmp_path: Path,
) -> None:
    c1 = _make_candidate("VAL_0001", qtype="MCQ", question="Q1 wrong high conf?", answer="B")
    c2 = _make_candidate("VAL_0002", qtype="MCQ", question="Q2 right high margin?", answer="A")
    c3 = _make_candidate("VAL_0003", qtype="TF", question="Q3 right low margin?", answer="TRUE")
    c4 = _make_candidate("VAL_0004", qtype="TF", question="Q4 wrong TF?", answer="FALSE")

    in_path = tmp_path / "val_candidates.jsonl"
    in_path.write_text(
        "\n".join(c.model_dump_json() for c in (c1, c2, c3, c4)) + "\n",
        encoding="utf-8",
    )

    tok = _DummyTokenizer()
    vec_q1 = [0.0] * 18
    vec_q1[tok.VOCAB["A"]] = 5.0  # Gold is B -> WRONG
    vec_q1[tok.VOCAB["B"]] = 1.0

    vec_q2 = [0.0] * 18
    vec_q2[tok.VOCAB["A"]] = 6.0  # Gold is A -> RIGHT, margin 5.0
    vec_q2[tok.VOCAB["B"]] = 1.0

    vec_q3 = [0.0] * 18
    vec_q3[tok.VOCAB["True"]] = 1.2  # Gold is TRUE -> RIGHT, margin 0.2
    vec_q3[tok.VOCAB["FALSE"]] = 1.0

    vec_q4 = [0.0] * 18
    vec_q4[tok.VOCAB["TRUE"]] = 3.0  # Gold is FALSE -> WRONG
    vec_q4[tok.VOCAB["FALSE"]] = 0.5

    model = _DummyModel(
        {
            "Q1 wrong high conf?": vec_q1,
            "Q2 right high margin?": vec_q2,
            "Q3 right low margin?": vec_q3,
            "Q4 wrong TF?": vec_q4,
        }
    )

    out_jsonl = tmp_path / "val_300_hard.jsonl"
    out_csv = tmp_path / "val_300_hard.csv"
    metrics = cbf.run_closed_book_filter(
        in_path=in_path,
        out_jsonl=out_jsonl,
        out_csv=out_csv,
        top_k=3,
        model=model,
        tokenizer=tok,
    )

    assert metrics["total"] == 4.0
    assert metrics["correct"] == 2.0
    assert abs(metrics["accuracy"] - 0.5) < 1e-6

    exported_jsonl = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Wrong answers (VAL_0004 margin 2.5, VAL_0001 margin 4.0) come before right low-margin (VAL_0003 margin 0.2).
    # VAL_0002 (right, margin 5.0) is excluded by top_k=3.
    assert [row["ID"] for row in exported_jsonl] == ["VAL_0004", "VAL_0001", "VAL_0003"]
    assert exported_jsonl[0]["closed_book_correct"] is False
    assert exported_jsonl[2]["closed_book_correct"] is True

    with out_csv.open("r", encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
    assert list(reader[0].keys()) == ["ID", "question_type", "question", "options", "answer"]
    assert [row["ID"] for row in reader] == ["VAL_0004", "VAL_0001", "VAL_0003"]
    assert reader[0]["options"] == ""
    assert json.loads(reader[1]["options"])["B"] == "T304"
