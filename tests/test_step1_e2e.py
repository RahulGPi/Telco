from __future__ import annotations

import asyncio
import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

from telco_rag.corpus.chunker import chunk_corpus_to_sqlite
from telco_rag.eval.scorer import score_submission
from telco_rag.eval.validator import validate_submission
from telco_rag.synth.generate_qa import generate_qa_candidates
from telco_rag.synth.sampler import sample_chunks_from_db

_CBF_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "kaggle_closed_book_filter.py"
)
_CBF_SPEC = importlib.util.spec_from_file_location("kaggle_closed_book_filter", _CBF_PATH)
assert _CBF_SPEC is not None and _CBF_SPEC.loader is not None
_cbf = importlib.util.module_from_spec(_CBF_SPEC)
sys.modules["kaggle_closed_book_filter"] = _cbf
_CBF_SPEC.loader.exec_module(_cbf)


class _DummyTensor:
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
        "B": 1,
        "C": 2,
        "D": 3,
        "E": 4,
        "TRUE": 5,
        "FALSE": 6,
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.VOCAB:
            return [self.VOCAB[text]]
        return [7]

    def __call__(self, prompt: str, return_tensors: str = "pt") -> dict[str, object]:
        return {"prompt": prompt}


class _DummyModel:
    def __call__(self, **inputs: object) -> SimpleNamespace:
        # Predict A / FALSE so base model is wrong on our B / TRUE questions.
        vec = [0.0] * 8
        vec[0] = 3.0
        vec[6] = 3.0
        return SimpleNamespace(logits=_DummyTensor([[vec]]))


def test_step1_end_to_end_pipeline(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    specs = [
        (
            raw_dir / "GSMA" / "3GPP" / "marked" / "Rel-19" / "38_series" / "38331" / "raw.md",
            "## 5.3.5 RRC reconfiguration\n"
            + " ".join(
                f"Upon reception of RRCReconfiguration step {i}, the UE starts timer T304 with value ms1000 and sets parameter maxHARQ-Tx to 4 on interface Uu."
                for i in range(18)
            )
            + "\n\n## 2 Normative references\n[1] 3GPP TS 38.300\n[2] 3GPP TS 38.321\n[3] 3GPP TS 38.331\n",
        ),
        (
            raw_dir / "GSMA" / "etsi" / "marked" / "TS103" / "raw.md",
            "## 6.2 Security Profile\n"
            + " ".join(
                f"Clause {i} requires mutual TLS 1.3 authentication with cipher suite TLS_AES_256_GCM_SHA384 and certificate rotation every 90 days."
                for i in range(18)
            ),
        ),
        (
            raw_dir / "GSMA" / "camara" / "marked" / "QoD" / "raw.md",
            "## 4.1 Quality on Demand API\n"
            + " ".join(
                f"Endpoint POST /sessions/{i} returns HTTP 201 when qosProfile is QOS_L and duration is between 60 and 86400 seconds."
                for i in range(18)
            ),
        ),
    ]
    for path, content in specs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    # 1. Chunk dummy raw.md files into temporary SQLite WAL DB.
    db_path = tmp_path / "chunks.sqlite"
    chunk_stats = chunk_corpus_to_sqlite(raw_dir=raw_dir, db_path=db_path)
    assert chunk_stats["doc_count"] == 3
    assert chunk_stats["chunk_count"] >= 5

    # 2. Sample stratified high-information chunks.
    sampled = sample_chunks_from_db(db_path, n=5, min_tokens=120, seed=42)
    assert len(sampled) >= 4
    assert all("Normative references" not in c.section_path for c in sampled)

    # 3. Mock OpenAI-compatible QA generation with verbatim evidence from each chunk.
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        # Extract verbatim quote inside Source Chunk triple-quotes.
        chunk_body = user_msg.split('"""\n', 1)[1].rsplit('\n"""', 1)[0]
        quote_line = [ln for ln in chunk_body.splitlines() if not ln.startswith("[")][0][:90]

        if "Question Type: TF" in user_msg:
            payload = {
                "question": f"True or False: Does the specification state '{quote_line[:40]}'?",
                "options": None,
                "answer": "TRUE",
                "evidence_quote": quote_line,
            }
        else:
            payload = {
                "question": f"Which specification condition matches '{quote_line[:35]}'?",
                "options": {
                    "A": "Incorrect timer ms50",
                    "B": "Exact documented threshold or cipher rule",
                    "C": "Deprecated TLS 1.0 fallback",
                    "D": "Disabled interface Uu",
                },
                "answer": "B",
                "evidence_quote": quote_line,
            }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    val_candidates_path = tmp_path / "val_candidates.jsonl"
    created = asyncio.run(
        generate_qa_candidates(
            sampled,
            val_candidates_path,
            base_url="https://mock.llm/v1",
            api_key="test-key",
            model="test-model",
            concurrency=2,
            transport=httpx.MockTransport(handler),
        )
    )
    assert len(created) == len(sampled)

    # 4. Run closed-book filter with dummy model/tokenizer -> val_300_hard.{jsonl,csv}.
    val_hard_jsonl = tmp_path / "val_300_hard.jsonl"
    val_hard_csv = tmp_path / "val_300_hard.csv"
    cbf_metrics = _cbf.run_closed_book_filter(
        in_path=val_candidates_path,
        out_jsonl=val_hard_jsonl,
        out_csv=val_hard_csv,
        top_k=300,
        model=_DummyModel(),
        tokenizer=_DummyTokenizer(),
    )
    assert cbf_metrics["total"] == float(len(created))
    assert cbf_metrics["accuracy"] == 0.0

    # 5. Build grounded submission CSV from retrieved chunk text + question, validate & score.
    chunk_by_id = {c.chunk_id: c.text for c in sampled}
    sub_csv = tmp_path / "submission.csv"
    with sub_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ID", "input_prompt", "answer"])
        for item in created:
            ctx = chunk_by_id[item.gold_chunk_id]
            prompt = f"Context:\n{ctx}\n\nQuestion: {item.question}\nAnswer:"
            writer.writerow([item.ID, prompt, item.answer])

    val_report = validate_submission(sub_csv, val_hard_csv)
    assert val_report.valid is True

    history_path = tmp_path / "eval_history.jsonl"
    score_report = score_submission(
        sub_csv, val_hard_jsonl, history_path=history_path
    )
    report_path = tmp_path / "report.json"
    report_path.write_text(score_report.model_dump_json(indent=2), encoding="utf-8")

    loaded_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded_report["valid"] is True
    assert loaded_report["eligible"] is True
    assert loaded_report["accuracy"] == 1.0
    assert loaded_report["max_tokens"] <= 4096
    assert history_path.exists()
