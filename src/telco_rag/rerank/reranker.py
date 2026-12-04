"""Cross-encoder reranker wrapper for OTel-Reranker-0.6B."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "farbodtavakkoli/OTel-Reranker-0.6B"
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 32


def resolve_default_dtype(dtype: str | torch.dtype | None = None) -> torch.dtype:
    """Select float16 on CUDA/T4, bfloat16 on AMD ROCm or CPU unless overridden."""
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        mapping = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if dtype not in mapping:
            raise ValueError(f"Unsupported dtype '{dtype}'. Choose from {list(mapping)}.")
        return mapping[dtype]

    is_cuda = torch.cuda.is_available()
    is_rocm = getattr(torch.version, "hip", None) is not None
    if is_cuda and not is_rocm:
        return torch.float16
    return torch.bfloat16


def resolve_devices(devices: Sequence[str] | None = None) -> list[str]:
    """Return target device list, enabling 2-way GPU parallelism when >= 2 GPUs are visible."""
    if devices is not None:
        return list(devices)
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        if count >= 2:
            return ["cuda:0", "cuda:1"]
        if count == 1:
            return ["cuda:0"]
    return ["cpu"]


class OTelReranker:
    """Sequence-classification cross-encoder scorer for `[query, passage]` pairs."""

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_RERANKER_MODEL,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        dtype: str | torch.dtype | None = None,
        devices: Sequence[str] | None = None,
        tokenizer: Any | None = None,
        models: Sequence[Any] | None = None,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        self.dtype = resolve_default_dtype(dtype)
        self.devices = resolve_devices(devices)

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

        if getattr(self.tokenizer, "pad_token", None) is None and getattr(
            self.tokenizer, "eos_token", None
        ) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if models is not None:
            self.models = list(models)
            if len(self.devices) != len(self.models):
                self.devices = [
                    str(getattr(m, "device", self.devices[0])) for m in self.models
                ]
        else:
            self.models = []
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            for dev in self.devices:
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name_or_path,
                    torch_dtype=self.dtype,
                )
                if pad_id is not None and getattr(model.config, "pad_token_id", None) is None:
                    model.config.pad_token_id = pad_id
                model.to(dev)
                model.eval()
                self.models.append(model)

    def _score_on_device(
        self,
        model: Any,
        device: str,
        pairs: Sequence[tuple[str, str]],
        batch_size: int,
    ) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            queries = [p[0] for p in batch]
            passages = [p[1] for p in batch]
            encoded = self.tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            if hasattr(encoded, "to"):
                encoded = encoded.to(device)
            else:
                encoded = {
                    k: (v.to(device) if hasattr(v, "to") else v)
                    for k, v in encoded.items()
                }

            with torch.inference_mode():
                outputs = model(**encoded)
                logits = outputs.logits
                if logits.ndim == 2 and logits.shape[-1] > 1:
                    logits = logits[:, -1]
                flat = logits.view(-1).float().cpu().tolist()
                scores.extend(float(x) for x in flat)
        return scores

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int | None = None,
    ) -> list[float]:
        """Score `[query, passage]` pairs returning floats in exact input order."""
        if not pairs:
            return []

        bs = max(1, batch_size or self.batch_size)
        if len(self.models) == 1 or len(pairs) < 2:
            return self._score_on_device(self.models[0], self.devices[0], pairs, bs)

        # Data-parallel split across visible GPUs/replicas.
        n_workers = min(len(self.models), len(pairs))
        shards: list[Sequence[tuple[str, str]]] = []
        for rank in range(n_workers):
            start = (rank * len(pairs)) // n_workers
            end = ((rank + 1) * len(pairs)) // n_workers
            shards.append(pairs[start:end])

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [
                pool.submit(
                    self._score_on_device,
                    self.models[rank],
                    self.devices[rank],
                    shards[rank],
                    bs,
                )
                for rank in range(n_workers)
            ]
            combined: list[float] = []
            for fut in futures:
                combined.extend(fut.result())
        return combined

    def rerank(
        self,
        query: str,
        passages: Sequence[str],
        *,
        top_k: int | None = None,
        batch_size: int | None = None,
    ) -> list[tuple[int, float]]:
        """Score `(query, passage)` pairs and return `(orig_idx, score)` sorted descending."""
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        scores = self.score_pairs(pairs, batch_size=batch_size)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: (-item[1], item[0]),
        )
        if top_k is not None:
            ranked = ranked[: max(0, top_k)]
        return ranked
