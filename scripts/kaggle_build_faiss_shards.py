#!/usr/bin/env python3
"""Multi-GPU sharded OTel-Embedding-600M FAISS builder (Kaggle 2x T4 / AMD ROCm)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import faiss
import numpy as np
import torch
import torch.multiprocessing as mp
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/processed/chunks.sqlite")
DEFAULT_OUT_DIR = Path("data/processed/faiss")
DEFAULT_BODIES = ("etsi", "itu", "oran", "gsma", "tmforum", "camara")
DEFAULT_MODEL_NAME = "farbodtavakkoli/OTel-Embedding-600M"
DEFAULT_BATCH_SIZE = 64
DEFAULT_DTYPE = "float16"
DEFAULT_DIM = 1024
SQL_FETCH_BATCH = 512
MERGE_BATCH_ROWS = 4096


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    """Resolve CLI dtype string to torch.dtype."""
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Choose from {list(mapping)}.")
    return mapping[dtype_name]


def load_sentence_transformer(
    model_name: str,
    *,
    device: str,
    dtype_name: str,
) -> Any:
    """Load SentenceTransformer embedding model on target device and dtype."""
    from sentence_transformers import SentenceTransformer

    torch_dtype = resolve_torch_dtype(dtype_name)
    model = SentenceTransformer(
        model_name,
        device=device,
        model_kwargs={"torch_dtype": torch_dtype},
    )
    return model


def encode_documents(
    model: Any,
    texts: Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """Encode raw document chunks without any query instruction prefix."""
    try:
        embs = model.encode(
            list(texts),
            prompt="",
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except TypeError:
        # Support simplified mock encoders in tests that do not accept all kwargs.
        embs = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
        )
    arr = np.ascontiguousarray(embs, dtype=np.float32)
    faiss.normalize_L2(arr)
    return arr


def shard_is_valid(index_path: Path, ids_path: Path) -> bool:
    """Check whether an existing FAISS index + IDs JSON shard is non-empty and aligned."""
    if not index_path.exists() or not ids_path.exists():
        return False
    try:
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if not isinstance(ids, list) or not ids:
            return False
        index = faiss.read_index(str(index_path), faiss.IO_FLAG_MMAP)
        return int(index.ntotal) == len(ids) and int(index.ntotal) > 0
    except Exception:
        return False


def _fetch_body_rowids(db_path: Path, body: str) -> tuple[list[int], str]:
    """Fetch ordered SQLite rowids for `body` (exact match first, then case-insensitive)."""
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT rowid FROM chunks WHERE body = ? ORDER BY rowid ASC",
            (body,),
        ).fetchall()
        if rows:
            return [int(r[0]) for r in rows], body

        rows_ci = conn.execute(
            "SELECT rowid FROM chunks WHERE LOWER(body) = LOWER(?) ORDER BY rowid ASC",
            (body,),
        ).fetchall()
        return [int(r[0]) for r in rows_ci], body
    finally:
        conn.close()


def split_rowids_evenly(rowids: Sequence[int], num_workers: int) -> list[list[int]]:
    """Partition rowids contiguously across `num_workers` ranks preserving order."""
    if num_workers <= 1 or len(rowids) <= 1:
        return [list(rowids)] if rowids else []
    n = len(rowids)
    actual_workers = min(num_workers, n)
    slices: list[list[int]] = []
    for rank in range(actual_workers):
        start = (rank * n) // actual_workers
        end = ((rank + 1) * n) // actual_workers
        if end > start:
            slices.append(list(rowids[start:end]))
    return slices


def _encode_worker_shard(
    rank: int,
    db_path_str: str,
    rowids: list[int],
    memmap_path_str: str,
    ids_json_path_str: str,
    model_name: str,
    batch_size: int,
    dtype_name: str,
    dim: int,
    device: str,
    encoder_factory: Callable[..., Any] | None = None,
) -> None:
    """Worker entrypoint: stream rowids from SQLite, encode, and write float16 memmap."""
    if not rowids:
        return

    factory = encoder_factory or load_sentence_transformer
    model = factory(model_name, device=device, dtype_name=dtype_name)

    memmap = np.memmap(
        memmap_path_str,
        dtype=np.float16,
        mode="w+",
        shape=(len(rowids), dim),
    )
    worker_chunk_ids: list[str] = []

    conn = sqlite3.connect(db_path_str)
    try:
        write_offset = 0
        for sql_start in range(0, len(rowids), SQL_FETCH_BATCH):
            batch_rids = rowids[sql_start : sql_start + SQL_FETCH_BATCH]
            placeholders = ",".join("?" for _ in batch_rids)
            rows = conn.execute(
                f"SELECT rowid, chunk_id, text FROM chunks WHERE rowid IN ({placeholders}) ORDER BY rowid ASC",
                batch_rids,
            ).fetchall()

            batch_cids = [str(r[1]) for r in rows]
            batch_texts = [str(r[2]) for r in rows]
            embs_f32 = encode_documents(model, batch_texts, batch_size=batch_size)
            if embs_f32.ndim != 2 or embs_f32.shape[1] != dim:
                raise ValueError(
                    f"Worker {rank}: expected dim={dim}, got shape {embs_f32.shape}."
                )

            n_rows = embs_f32.shape[0]
            memmap[write_offset : write_offset + n_rows] = embs_f32.astype(np.float16)
            worker_chunk_ids.extend(batch_cids)
            write_offset += n_rows
            del batch_texts, embs_f32

        memmap.flush()
    finally:
        conn.close()
        del memmap

    Path(ids_json_path_str).write_text(json.dumps(worker_chunk_ids), encoding="utf-8")


def _merge_worker_memmaps_to_faiss(
    worker_artifacts: Sequence[tuple[Path, Path, int]],
    *,
    dim: int,
    index_path: Path,
    ids_path: Path,
) -> int:
    """Stream float16 worker memmaps in rank order into a normalized FAISS IndexFlatIP."""
    index = faiss.IndexFlatIP(dim)
    merged_ids: list[str] = []

    for memmap_path, worker_ids_path, n_rows in worker_artifacts:
        worker_ids = json.loads(worker_ids_path.read_text(encoding="utf-8"))
        if len(worker_ids) != n_rows:
            raise ValueError(
                f"Worker ID count mismatch ({len(worker_ids)} != {n_rows}) in {worker_ids_path}."
            )
        merged_ids.extend(worker_ids)

        mm = np.memmap(memmap_path, dtype=np.float16, mode="r", shape=(n_rows, dim))
        try:
            for start in range(0, n_rows, MERGE_BATCH_ROWS):
                end = min(n_rows, start + MERGE_BATCH_ROWS)
                block = np.ascontiguousarray(mm[start:end], dtype=np.float32)
                faiss.normalize_L2(block)
                index.add(block)
        finally:
            del mm

    index_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    ids_path.write_text(json.dumps(merged_ids), encoding="utf-8")
    return int(index.ntotal)


def build_body_shard(
    body: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dtype_name: str = DEFAULT_DTYPE,
    dim: int = DEFAULT_DIM,
    num_workers: int | None = None,
    mp_method: str = "spawn",
    hf_upload_repo: str | None = None,
    cleanup_after_upload: bool = False,
    encoder_factory: Callable[..., Any] | None = None,
    hf_api: Any | None = None,
) -> dict[str, Any]:
    """Build (or skip) one body's FAISS shard, optionally splitting across 2 GPUs."""
    index_path = out_dir / f"{body}.index"
    ids_path = out_dir / f"{body}_ids.json"

    if shard_is_valid(index_path, ids_path):
        logger.info("Skipping '%s': valid shard already exists at %s", body, index_path)
        return {"body": body, "status": "skipped", "ntotal": len(json.loads(ids_path.read_text()))}

    rowids, _ = _fetch_body_rowids(db_path, body)
    if not rowids:
        logger.warning("Skipping '%s': 0 chunks found in %s", body, db_path)
        return {"body": body, "status": "empty", "ntotal": 0}

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if num_workers is None:
        workers = 2 if gpu_count >= 2 else 1
    else:
        workers = max(1, num_workers)

    slices = split_rowids_evenly(rowids, workers)
    devices = [
        f"cuda:{rank}" if gpu_count > rank else "cpu"
        for rank in range(len(slices))
    ]

    with tempfile.TemporaryDirectory(prefix=f"faiss_{body}_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        worker_artifacts: list[tuple[Path, Path, int]] = []

        if len(slices) == 1 or mp_method == "serial":
            for rank, slice_rids in enumerate(slices):
                mm_path = tmp_root / f"worker_{rank}.f16.dat"
                w_ids_path = tmp_root / f"worker_{rank}_ids.json"
                _encode_worker_shard(
                    rank,
                    str(db_path),
                    slice_rids,
                    str(mm_path),
                    str(w_ids_path),
                    model_name,
                    batch_size,
                    dtype_name,
                    dim,
                    devices[rank],
                    encoder_factory,
                )
                worker_artifacts.append((mm_path, w_ids_path, len(slice_rids)))
        else:
            scripts_dir = str(Path(__file__).resolve().parent)
            existing_pp = os.environ.get("PYTHONPATH", "")
            if scripts_dir not in existing_pp.split(os.pathsep):
                os.environ["PYTHONPATH"] = (
                    f"{scripts_dir}{os.pathsep}{existing_pp}" if existing_pp else scripts_dir
                )
            ctx = mp.get_context(mp_method)
            processes: list[Any] = []
            for rank, slice_rids in enumerate(slices):
                mm_path = tmp_root / f"worker_{rank}.f16.dat"
                w_ids_path = tmp_root / f"worker_{rank}_ids.json"
                worker_artifacts.append((mm_path, w_ids_path, len(slice_rids)))
                proc = ctx.Process(
                    target=_encode_worker_shard,
                    args=(
                        rank,
                        str(db_path),
                        slice_rids,
                        str(mm_path),
                        str(w_ids_path),
                        model_name,
                        batch_size,
                        dtype_name,
                        dim,
                        devices[rank],
                        encoder_factory,
                    ),
                )
                proc.start()
                processes.append(proc)

            for proc in processes:
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(
                        f"FAISS worker process exited with code {proc.exitcode} for body '{body}'."
                    )

        ntotal = _merge_worker_memmaps_to_faiss(
            worker_artifacts,
            dim=dim,
            index_path=index_path,
            ids_path=ids_path,
        )

    uploaded = False
    if hf_upload_repo:
        api = hf_api or HfApi()
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=hf_upload_repo,
            repo_type="dataset",
            path_in_repo=f"faiss/{body}",
            allow_patterns=[f"{body}.index", f"{body}_ids.json"],
        )
        uploaded = True
        if cleanup_after_upload:
            index_path.unlink(missing_ok=True)
            ids_path.unlink(missing_ok=True)

    return {
        "body": body,
        "status": "built",
        "ntotal": ntotal,
        "workers": len(slices),
        "uploaded": uploaded,
        "cleaned_up": bool(uploaded and cleanup_after_upload),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for multi-GPU sharded FAISS indexing."""
    parser = argparse.ArgumentParser(
        description="Build L2-normalized IndexFlatIP FAISS shards per standards body."
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--bodies",
        type=str,
        default=",".join(DEFAULT_BODIES),
        help="Comma-separated list of body partitions to embed.",
    )
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--dtype",
        type=str,
        default=DEFAULT_DTYPE,
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--hf-upload-repo", type=str, default=None)
    parser.add_argument("--cleanup-after-upload", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    bodies = [b.strip() for b in args.bodies.split(",") if b.strip()]
    results = []
    for body in bodies:
        res = build_body_shard(
            body,
            db_path=args.db_path,
            out_dir=args.out_dir,
            model_name=args.model_name,
            batch_size=args.batch_size,
            dtype_name=args.dtype,
            dim=args.dim,
            num_workers=args.num_workers,
            hf_upload_repo=args.hf_upload_repo,
            cleanup_after_upload=args.cleanup_after_upload,
        )
        results.append(res)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    # Avoid HuggingFace tokenizers fork/spawn deadlock warnings.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
