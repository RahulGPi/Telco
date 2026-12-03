from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "import_prebuilt_chroma.py"
)
_SPEC = importlib.util.spec_from_file_location("import_prebuilt_chroma", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ipc = importlib.util.module_from_spec(_SPEC)
sys.modules["import_prebuilt_chroma"] = ipc
_SPEC.loader.exec_module(ipc)


class _MockChromaCollection:
    def __init__(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        self._ids = ids
        self._docs = documents
        self._metas = metadatas
        self._embs = embeddings

    def count(self) -> int:
        return len(self._ids)

    def get(
        self,
        *,
        limit: int,
        offset: int,
        include: list[str],
    ) -> dict[str, Any]:
        end = offset + limit
        return {
            "ids": self._ids[offset:end],
            "documents": self._docs[offset:end],
            "metadatas": self._metas[offset:end],
            "embeddings": self._embs[offset:end],
        }


class _MockChromaClient:
    def __init__(self, collection: _MockChromaCollection) -> None:
        self._col = collection

    def list_collections(self) -> list[str]:
        return ["telco_prebuilt"]

    def get_collection(self, name: str) -> _MockChromaCollection:
        assert name == "telco_prebuilt"
        return self._col


def test_import_prebuilt_chroma_normalizes_faiss_and_aligns_sqlite_ids(
    tmp_path: Path,
) -> None:
    dim = 1024
    # Create unnormalized 1024-dim embeddings (different magnitudes to test L2 normalization).
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 10.0
    e1 = np.zeros(dim, dtype=np.float32)
    e1[1] = 5.0
    e2 = np.zeros(dim, dtype=np.float32)
    e2[0] = 0.6
    e2[2] = 0.8

    col = _MockChromaCollection(
        ids=["chroma_0", "chroma_1", "chroma_2"],
        documents=[
            "TS 38.331 timer T304 reconfiguration procedure.",
            "TS 23.501 5QI QoS flow mapping rules.",
            "TS 38.300 NR NG-RAN architecture overview.",
        ],
        metadatas=[
            {"doc_id": "38331", "release": "Rel-19", "section_path": "5.3.5"},
            {"doc_id": "23501", "release": "Rel-19", "section_path": "5.7.1"},
            {"doc_id": "38300", "release": "Rel-19", "section_path": "4.1"},
        ],
        embeddings=np.stack([e0, e1, e2], axis=0),
    )
    client = _MockChromaClient(col)

    db_path = tmp_path / "chunks.sqlite"
    index_path = tmp_path / "faiss" / "3gpp_prebuilt.index"
    ids_path = tmp_path / "faiss" / "3gpp_prebuilt_ids.json"

    stats = ipc.import_prebuilt_chroma(
        tmp_path / "chroma_export",
        db_path=db_path,
        index_path=index_path,
        ids_path=ids_path,
        dim=dim,
        batch_size=2,
        client=client,
    )
    assert stats == {"imported_count": 3, "index_ntotal": 3, "dim": 1024}

    # Verify FAISS index type, dimension, normalization, and dot-product ranking.
    loaded_index = faiss.read_index(str(index_path))
    assert isinstance(loaded_index, faiss.IndexFlatIP)
    assert loaded_index.d == 1024
    assert loaded_index.ntotal == 3

    stored_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    assert stored_ids == [
        ipc.deterministic_chunk_id("chroma_0"),
        ipc.deterministic_chunk_id("chroma_1"),
        ipc.deterministic_chunk_id("chroma_2"),
    ]

    # Query aligned with e1 (axis 1) -> must rank chroma_1 first with IP == 1.0.
    q = np.zeros((1, dim), dtype=np.float32)
    q[0, 1] = 3.0
    faiss.normalize_L2(q)
    scores, indices = loaded_index.search(q, k=3)
    assert int(indices[0, 0]) == 1
    assert abs(float(scores[0, 0]) - 1.0) < 1e-5

    # Query aligned with e0 (axis 0) -> must rank chroma_0 first (IP=1.0), chroma_2 second (IP=0.6).
    q0 = np.zeros((1, dim), dtype=np.float32)
    q0[0, 0] = 1.0
    scores0, indices0 = loaded_index.search(q0, k=3)
    assert list(map(int, indices0[0])) == [0, 2, 1]
    assert abs(float(scores0[0, 0]) - 1.0) < 1e-5
    assert abs(float(scores0[0, 1]) - 0.6) < 1e-5

    # Verify SQLite alignment and body="3gpp_prebuilt".
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT chunk_id, body, doc_id, release, section_path, text, token_count FROM chunks"
        ).fetchall()
        assert len(rows) == 3
        row_map = {r[0]: r for r in rows}
        for cid in stored_ids:
            assert cid in row_map
            assert row_map[cid][1] == "3gpp_prebuilt"
            assert row_map[cid][5]
            assert row_map[cid][6] > 0
        assert row_map[stored_ids[1]][2] == "23501"
    finally:
        conn.close()
