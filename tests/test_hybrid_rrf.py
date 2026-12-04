from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

from telco_rag.corpus.chunker import init_chunks_db
from telco_rag.retrieval.bm25_index import BM25Builder
from telco_rag.retrieval.hybrid import HybridRetriever, fuse_rrf

_EVAL_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "eval_retrieval_recall.py"
)
_SPEC = importlib.util.spec_from_file_location("eval_retrieval_recall", _EVAL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
err_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["eval_retrieval_recall"] = err_mod
_SPEC.loader.exec_module(err_mod)


class _MockQueryEncoder:
    prompts = {"Retrieval-query": "Instruct: ...\nQuery:", "Retrieval-document": ""}
    default_prompt_name = "Retrieval-query"

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.seen_prompt_names: list[str | None] = []

    def encode(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.seen_prompt_names.append(prompt_name)
        q = texts[0].lower()
        out = np.zeros((1, self.dim), dtype=np.float32)
        if "t304" in q:
            out[0, 0] = 1.0
        elif "qod" in q:
            out[0, 1] = 1.0
        elif "n3iwf" in q:
            out[0, 2] = 1.0
        else:
            out[0, 3] = 1.0
        return out


def _setup_multi_shard_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    db_path = tmp_path / "chunks.sqlite"
    faiss_dir = tmp_path / "faiss"
    bm25_dir = tmp_path / "bm25"
    faiss_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    init_chunks_db(conn)
    rows = [
        (
            "chk_etsi_1",
            "etsi",
            "TS103",
            "",
            "marked/TS103/raw.md",
            "5.3.5",
            "[etsi TS103 | 5.3.5] Timer T304 starts upon RRCReconfiguration with ms1000.",
            20,
        ),
        (
            "chk_etsi_2",
            "etsi",
            "TS104",
            "",
            "marked/TS104/raw.md",
            "4.2",
            "[etsi TS104 | 4.2] N3IWF establishes IPsec tunnel to AMF in non-3GPP access.",
            20,
        ),
        (
            "chk_camara_1",
            "camara",
            "QoD",
            "",
            "marked/QoD/raw.md",
            "4.1",
            "[camara QoD | 4.1] QoD API POST /sessions reserves QOS_L profile for 3600 seconds.",
            20,
        ),
        (
            "chk_camara_2",
            "camara",
            "SimSwap",
            "",
            "marked/SimSwap/raw.md",
            "2.1",
            "[camara SimSwap | 2.1] Checks latest SIM swap timestamp over mobile network.",
            16,
        ),
    ]
    conn.executemany(
        """
        INSERT INTO chunks (chunk_id, body, doc_id, release, rel_path, section_path, text, token_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()

    # Build BM25 index.
    BM25Builder(db_path=db_path, index_dir=bm25_dir).build()

    # Build 2 separate FAISS IndexFlatIP(8) shards.
    dim = 8
    idx_etsi = faiss.IndexFlatIP(dim)
    v_etsi = np.zeros((2, dim), dtype=np.float32)
    v_etsi[0, 0] = 1.0  # chk_etsi_1 (T304)
    v_etsi[1, 2] = 1.0  # chk_etsi_2 (N3IWF)
    idx_etsi.add(v_etsi)
    faiss.write_index(idx_etsi, str(faiss_dir / "etsi.index"))
    (faiss_dir / "etsi_ids.json").write_text(
        json.dumps(["chk_etsi_1", "chk_etsi_2"]), encoding="utf-8"
    )

    idx_camara = faiss.IndexFlatIP(dim)
    v_camara = np.zeros((2, dim), dtype=np.float32)
    v_camara[0, 1] = 1.0  # chk_camara_1 (QoD)
    v_camara[1, 3] = 1.0  # chk_camara_2 (SimSwap)
    idx_camara.add(v_camara)
    faiss.write_index(idx_camara, str(faiss_dir / "camara.index"))
    (faiss_dir / "camara_ids.json").write_text(
        json.dumps(["chk_camara_1", "chk_camara_2"]), encoding="utf-8"
    )

    return db_path, faiss_dir, bm25_dir


def test_fuse_rrf_exact_scoring() -> None:
    dense = [("d1", 0.95, "s1"), ("d2", 0.80, "s2")]
    bm25 = [("d2", 10.0), ("d3", 7.5)]
    fused = fuse_rrf(dense, bm25, rrf_k=60, w_dense=1.0, w_bm25=1.0)

    by_id = {row["chunk_id"]: row for row in fused}
    assert by_id["d2"]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61, abs=1e-9)
    assert by_id["d1"]["rrf_score"] == pytest.approx(1 / 61, abs=1e-9)
    assert by_id["d3"]["rrf_score"] == pytest.approx(1 / 62, abs=1e-9)
    assert fused[0]["chunk_id"] == "d2"


def test_hybrid_retriever_mmap_multi_shard_and_bm25_hydration(tmp_path: Path) -> None:
    db_path, faiss_dir, bm25_dir = _setup_multi_shard_fixture(tmp_path)
    encoder = _MockQueryEncoder(dim=8)
    retriever = HybridRetriever(
        db_path=db_path,
        faiss_dir=faiss_dir,
        bm25_dir=bm25_dir,
        query_encoder=encoder,
        rrf_k=60,
        top_k_dense=50,
        top_k_bm25=50,
    )
    assert len(retriever.shards) == 2

    hits_qod = retriever.retrieve("Which QoD profile is reserved by POST /sessions?", top_k=4)
    assert encoder.seen_prompt_names[-1] == "Retrieval-query"
    assert hits_qod[0].chunk_id == "chk_camara_1"
    assert hits_qod[0].shard == "camara"
    assert hits_qod[0].dense_rank == 1
    assert hits_qod[0].bm25_rank == 1
    assert hits_qod[0].rrf_score == pytest.approx(2.0 / 61.0, abs=1e-6)
    assert "QOS_L" in hits_qod[0].text

    hits_t304 = retriever.retrieve("What value is assigned to timer T304?", top_k=2)
    assert len(hits_t304) == 2
    assert hits_t304[0].chunk_id == "chk_etsi_1"
    assert hits_t304[0].shard == "etsi"


def test_eval_retrieval_recall_computes_k_metrics_and_logs_history(
    tmp_path: Path,
) -> None:
    db_path, faiss_dir, bm25_dir = _setup_multi_shard_fixture(tmp_path)
    encoder = _MockQueryEncoder(dim=8)
    retriever = HybridRetriever(
        db_path=db_path,
        faiss_dir=faiss_dir,
        bm25_dir=bm25_dir,
        query_encoder=encoder,
    )

    val_path = tmp_path / "val_300_hard.jsonl"
    val_rows = [
        {"ID": "VAL_0001", "body": "etsi", "question": "timer T304 value?", "gold_chunk_id": "chk_etsi_1"},
        {"ID": "VAL_0002", "body": "camara", "question": "QoD QOS_L duration?", "gold_chunk_id": "chk_camara_1"},
        {"ID": "VAL_0003", "body": "etsi", "question": "N3IWF tunnel?", "gold_chunk_id": "chk_etsi_2"},
        {"ID": "VAL_0004", "body": "camara", "question": "missing chunk?", "gold_chunk_id": "chk_nonexistent"},
    ]
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    history_path = tmp_path / "retrieval_history.jsonl"
    report = err_mod.evaluate_retrieval_recall(
        val_path,
        retriever,
        ks=(1, 5, 20, 40),
        history_path=history_path,
    )
    assert report["num_queries"] == 4
    assert report["recall_at_1"] == pytest.approx(0.75, abs=1e-6)
    assert report["recall_at_5"] == pytest.approx(0.75, abs=1e-6)
    assert report["recall_at_20"] == pytest.approx(0.75, abs=1e-6)
    assert report["recall_at_40"] == pytest.approx(0.75, abs=1e-6)
    assert report["by_body"]["etsi"]["recall_at_5"] == 1.0
    assert report["by_body"]["camara"]["recall_at_5"] == 0.5

    hist_lines = history_path.read_text(encoding="utf-8").splitlines()
    assert len(hist_lines) == 1
    assert json.loads(hist_lines[0])["recall_at_20"] == pytest.approx(0.75, abs=1e-6)
