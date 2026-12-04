from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import faiss
import numpy as np

from telco_rag.corpus.chunker import init_chunks_db

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "kaggle_build_faiss_shards.py"
)
_SPEC = importlib.util.spec_from_file_location("kaggle_build_faiss_shards", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
kbf = importlib.util.module_from_spec(_SPEC)
sys.modules["kaggle_build_faiss_shards"] = kbf
_SPEC.loader.exec_module(kbf)


class _DeterministicMockEncoder:
    """Top-level picklable mock encoder mapping text index tokens to orthogonal 1024-d vectors."""

    def encode(
        self,
        texts: list[str],
        *,
        prompt: str | None = None,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        assert prompt == "", f"Document encoding must use empty prompt, got {prompt!r}"
        assert normalize_embeddings is True
        dim = 1024
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            # Extract integer marker "DOC_<k>" to assign deterministic unnormalized vector.
            marker = int(text.split("DOC_")[1].split()[0])
            out[row_idx, marker] = 7.0 + float(marker)
            out[row_idx, marker + 100] = 2.0
        return out


def _mock_encoder_factory(
    model_name: str, *, device: str, dtype_name: str
) -> _DeterministicMockEncoder:
    assert device in ("cpu", "cuda:0", "cuda:1")
    return _DeterministicMockEncoder()


def _seed_db(db_path: Path, body: str = "etsi", count: int = 5) -> list[str]:
    conn = sqlite3.connect(str(db_path))
    init_chunks_db(conn)
    cids: list[str] = []
    for i in range(count):
        cid = f"chk_{body}_{i}"
        cids.append(cid)
        conn.execute(
            """
            INSERT INTO chunks (chunk_id, body, doc_id, release, rel_path, section_path, text, token_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                body,
                f"TS10{i}",
                "",
                f"marked/TS10{i}/raw.md",
                "4.1",
                f"[{body} TS10{i} | 4.1] DOC_{i} specification text.",
                40,
            ),
        )
    conn.commit()
    conn.close()
    return cids


def test_build_body_shard_two_workers_deterministic_order_and_l2_norm(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "chunks.sqlite"
    out_dir = tmp_path / "faiss"
    expected_cids = _seed_db(db_path, body="etsi", count=5)

    res = kbf.build_body_shard(
        "etsi",
        db_path=db_path,
        out_dir=out_dir,
        dim=1024,
        batch_size=2,
        num_workers=2,
        mp_method="serial",
        encoder_factory=_mock_encoder_factory,
    )
    assert res["status"] == "built"
    assert res["ntotal"] == 5
    assert res["workers"] == 2

    index_path = out_dir / "etsi.index"
    ids_path = out_dir / "etsi_ids.json"
    assert index_path.exists()
    assert ids_path.exists()

    stored_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    assert stored_ids == expected_cids

    index = faiss.read_index(str(index_path))
    assert isinstance(index, faiss.IndexFlatIP)
    assert index.d == 1024
    assert index.ntotal == 5

    # Verify reconstructed vectors are unit L2-normalized.
    reconstructed = np.vstack([index.reconstruct(i) for i in range(5)])
    norms = np.linalg.norm(reconstructed, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    # Query vector aligned with DOC_3 -> must retrieve index 3 first.
    q = np.zeros((1, 1024), dtype=np.float32)
    q[0, 3] = 1.0
    scores, idxs = index.search(q, k=2)
    assert int(idxs[0, 0]) == 3
    assert stored_ids[int(idxs[0, 0])] == "chk_etsi_3"
    assert float(scores[0, 0]) > 0.9

    # Subsequent call must skip existing valid shard.
    res_skip = kbf.build_body_shard(
        "etsi",
        db_path=db_path,
        out_dir=out_dir,
        dim=1024,
        num_workers=2,
        encoder_factory=_mock_encoder_factory,
    )
    assert res_skip["status"] == "skipped"


def test_build_body_shard_hf_upload_and_cleanup(tmp_path: Path) -> None:
    db_path = tmp_path / "chunks.sqlite"
    out_dir = tmp_path / "faiss"
    _seed_db(db_path, body="camara", count=3)
    mock_api = MagicMock()

    res = kbf.build_body_shard(
        "camara",
        db_path=db_path,
        out_dir=out_dir,
        dim=1024,
        num_workers=1,
        hf_upload_repo="user/telco-faiss",
        cleanup_after_upload=True,
        encoder_factory=_mock_encoder_factory,
        hf_api=mock_api,
    )
    assert res["uploaded"] is True
    assert res["cleaned_up"] is True
    mock_api.upload_folder.assert_called_once()
    kwargs = mock_api.upload_folder.call_args.kwargs
    assert kwargs["repo_id"] == "user/telco-faiss"
    assert kwargs["repo_type"] == "dataset"
    assert kwargs["allow_patterns"] == ["camara.index", "camara_ids.json"]
    assert not (out_dir / "camara.index").exists()
    assert not (out_dir / "camara_ids.json").exists()


def test_build_body_shard_auto_detects_two_gpus_and_uses_spawn(
    tmp_path: Path, monkeypatch: Any
) -> None:
    db_path = tmp_path / "chunks.sqlite"
    out_dir = tmp_path / "faiss"
    _seed_db(db_path, body="itu", count=4)

    monkeypatch.setattr(kbf.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(kbf.torch.cuda, "device_count", lambda: 2)

    spawned_devices: list[str] = []

    class _FakeProcess:
        exitcode = 0

        def __init__(self, target: Any, args: tuple[Any, ...]) -> None:
            self._target = target
            self._args = args
            spawned_devices.append(str(args[9]))

        def start(self) -> None:
            # Execute with injected mock encoder factory instead of downloading OTel model.
            args = list(self._args)
            args[10] = _mock_encoder_factory
            self._target(*args)

        def join(self) -> None:
            return None

    class _FakeCtx:
        def Process(self, target: Any, args: tuple[Any, ...]) -> _FakeProcess:
            return _FakeProcess(target, args)

    called_methods: list[str] = []

    def _fake_get_context(method: str) -> _FakeCtx:
        called_methods.append(method)
        return _FakeCtx()

    monkeypatch.setattr(kbf.mp, "get_context", _fake_get_context)

    res = kbf.build_body_shard("itu", db_path=db_path, out_dir=out_dir, dim=1024)
    assert res["status"] == "built"
    assert res["workers"] == 2
    assert res["ntotal"] == 4
    assert called_methods == ["spawn"]
    assert spawned_devices == ["cuda:0", "cuda:1"]

