from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import faiss
import numpy as np
import tiktoken

from telco_rag.corpus.chunker import chunk_corpus_to_sqlite
from telco_rag.rerank.pruner import ContextPruner
from telco_rag.retrieval.bm25_index import BM25Builder
from telco_rag.retrieval.hybrid import HybridRetriever

_EXPORT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "export_pruned_contexts.py"
)
_SPEC = importlib.util.spec_from_file_location("export_pruned_contexts", _EXPORT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
epc = importlib.util.module_from_spec(_SPEC)
sys.modules["export_pruned_contexts"] = epc
_SPEC.loader.exec_module(epc)


class _MockEmbedder:
    prompts = {"Retrieval-query": "Instruct: ...\nQuery:", "Retrieval-document": ""}
    default_prompt_name = "Retrieval-query"

    def encode(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vec = np.zeros((len(texts), 4), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            if "t304" in low or "38331" in low:
                vec[i, 0] = 1.0
            elif "tls" in low or "cipher" in low:
                vec[i, 1] = 1.0
            elif "qod" in low or "sessions" in low:
                vec[i, 2] = 1.0
            else:
                vec[i, 3] = 1.0
        return vec


class _MockCrossEncoder:
    def score_pairs(
        self, pairs: list[tuple[str, str]], *, batch_size: int | None = None
    ) -> list[float]:
        scores: list[float] = []
        for query, passage in pairs:
            q_terms = {w.strip("?.!,:") for w in query.lower().split() if len(w) >= 3}
            p_low = passage.lower()
            overlap = sum(1.0 for term in q_terms if term in p_low)
            scores.append(overlap)
        return scores


def test_step2_end_to_end_retrieval_rerank_prune_and_export(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    docs = [
        (
            raw_dir / "GSMA" / "3GPP" / "marked" / "Rel-19" / "38_series" / "38331" / "raw.md",
            "## 5.3.5 RRC reconfiguration\n"
            "Upon receiving RRCReconfiguration, the UE starts timer T304 with value ms1000. "
            "Timer T304 stops when random access succeeds.\n\n"
            "| Parameter | Value | Condition |\n"
            "| --- | --- | --- |\n"
            "| T304 | ms1000 | Sync reconfiguration |\n"
            "| N310 | n10 | Out-of-sync threshold |\n",
        ),
        (
            raw_dir / "GSMA" / "etsi" / "marked" / "TS103" / "raw.md",
            "## 6.2 Security Profile\n"
            "Mutual TLS 1.3 requires cipher suite TLS_AES_256_GCM_SHA384 for control plane links. "
            "Certificates rotate every 90 days.",
        ),
        (
            raw_dir / "GSMA" / "camara" / "marked" / "QoD" / "raw.md",
            "## 4.1 Quality on Demand API\n"
            "Endpoint POST /sessions creates a QoD session with qosProfile QOS_L up to 86400 seconds.",
        ),
    ]
    for path, text in docs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    # 1. Chunk raw markdown into SQLite WAL.
    db_path = tmp_path / "chunks.sqlite"
    chunk_corpus_to_sqlite(raw_dir=raw_dir, db_path=db_path)

    # 2. Build BM25 index.
    bm25_dir = tmp_path / "bm25"
    BM25Builder(db_path=db_path, index_dir=bm25_dir).build()

    # 3. Build FAISS shard from SQLite chunks.
    faiss_dir = tmp_path / "faiss"
    faiss_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT chunk_id, text FROM chunks ORDER BY rowid ASC").fetchall()
    conn.close()

    embedder = _MockEmbedder()
    cids = [str(r[0]) for r in rows]
    embs = embedder.encode([str(r[1]) for r in rows])
    faiss.normalize_L2(embs)
    idx = faiss.IndexFlatIP(4)
    idx.add(embs)
    faiss.write_index(idx, str(faiss_dir / "all.index"))
    (faiss_dir / "all_ids.json").write_text(json.dumps(cids), encoding="utf-8")

    # Locate exact gold chunk IDs from SQLite for validation benchmark.
    conn = sqlite3.connect(str(db_path))
    gold_t304 = conn.execute(
        "SELECT chunk_id FROM chunks WHERE text LIKE '%T304%'"
    ).fetchone()[0]
    gold_qod = conn.execute(
        "SELECT chunk_id FROM chunks WHERE text LIKE '%QOS_L%'"
    ).fetchone()[0]
    conn.close()

    retriever = HybridRetriever(
        db_path=db_path,
        faiss_dir=faiss_dir,
        bm25_dir=bm25_dir,
        query_encoder=embedder,
        top_k_dense=40,
        top_k_bm25=40,
    )
    pruner = ContextPruner(
        _MockCrossEncoder(),
        top_chunks=3,
        max_context_tokens=320,
    )

    # 4a. Export pruned contexts for JSONL validation file (with gold_chunk_id).
    val_jsonl = tmp_path / "val_300_hard.jsonl"
    val_records = [
        {
            "ID": "VAL_0001",
            "question_type": "MCQ",
            "question": "What value is configured for timer T304 during sync reconfiguration?",
            "options": {"A": "ms50", "B": "ms1000", "C": "ms2000", "D": "ms5000"},
            "answer": "B",
            "gold_chunk_id": gold_t304,
        },
        {
            "ID": "VAL_0002",
            "question_type": "TF",
            "question": "True or False: POST /sessions creates a QoD session with QOS_L.",
            "options": None,
            "answer": "TRUE",
            "gold_chunk_id": gold_qod,
        },
    ]
    val_jsonl.write_text(
        "\n".join(json.dumps(r) for r in val_records) + "\n", encoding="utf-8"
    )

    val_out = tmp_path / "val_pruned.jsonl"
    summary = epc.export_pruned_contexts(
        val_jsonl,
        val_out,
        retriever=retriever,
        pruner=pruner,
        top_k_rrf=40,
    )
    assert summary["exported_new_rows"] == 2
    assert summary["gold_chunk_hit_rate"] == 1.0
    assert summary["max_context_tokens"] <= 320

    enc = tiktoken.get_encoding("cl100k_base")
    cached_rows = [
        json.loads(line)
        for line in val_out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cached_rows) == 2
    assert cached_rows[0]["gold_chunk_hit"] is True
    assert "ms1000" in cached_rows[0]["pruned_context"]
    assert cached_rows[0]["context_tokens"] == len(
        enc.encode(cached_rows[0]["pruned_context"], disallowed_special=())
    )
    assert cached_rows[1]["gold_chunk_hit"] is True
    assert "QOS_L" in cached_rows[1]["pruned_context"]

    # 4b. Verify Test.csv export without truth/gold_chunk_id works and resume skips existing IDs.
    test_csv = tmp_path / "Test.csv"
    with test_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ID", "question_type", "question", "options"])
        writer.writerow(
            [
                "TEST_0001",
                "MCQ",
                "Which cipher suite is required by mutual TLS 1.3?",
                json.dumps({"A": "TLS_AES_256_GCM_SHA384", "B": "RC4"}),
            ]
        )
    test_out = tmp_path / "test_pruned.jsonl"
    test_summary = epc.export_pruned_contexts(
        test_csv, test_out, retriever=retriever, pruner=pruner
    )
    assert test_summary["exported_new_rows"] == 1
    assert "gold_chunk_hit_rate" not in test_summary
    test_cached = json.loads(test_out.read_text(encoding="utf-8").strip())
    assert "gold_chunk_hit" not in test_cached
    assert "TLS_AES_256_GCM_SHA384" in test_cached["pruned_context"]

    # Resume call must export 0 new rows.
    resumed_summary = epc.export_pruned_contexts(
        test_csv, test_out, retriever=retriever, pruner=pruner
    )
    assert resumed_summary["exported_new_rows"] == 0
