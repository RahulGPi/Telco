from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForSequenceClassification,
)

from telco_rag.rerank.reranker import OTelReranker, resolve_default_dtype, resolve_devices


def _build_tiny_sequence_classifier_dir(save_dir: Path) -> Path:
    vocab = {
        "<|endoftext|>": 0,
        "[UNK]": 1,
        "timer": 2,
        "t304": 3,
        "rrc": 4,
        "qod": 5,
        "profile": 6,
        "handover": 7,
        "value": 8,
        "ms1000": 9,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="<|endoftext|>",
        eos_token="<|endoftext|>",
    )
    fast_tok.save_pretrained(str(save_dir))

    cfg = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_labels=1,
        pad_token_id=0,
        eos_token_id=0,
    )
    model = Qwen3ForSequenceClassification(cfg)
    model.save_pretrained(str(save_dir))
    return save_dir


def test_dtype_and_multi_gpu_device_resolution(monkeypatch: Any) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert resolve_default_dtype() == torch.float16
    assert resolve_devices() == ["cuda:0", "cuda:1"]

    # AMD ROCm should default to bfloat16 even when torch.cuda.is_available() is True.
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    assert resolve_default_dtype() == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_default_dtype() == torch.bfloat16
    assert resolve_devices() == ["cpu"]


def test_otel_reranker_loads_tiny_seq_cls_batches_and_sorts(tmp_path: Path) -> None:
    model_dir = _build_tiny_sequence_classifier_dir(tmp_path / "tiny_reranker")
    reranker = OTelReranker(
        model_name_or_path=str(model_dir),
        max_length=32,
        batch_size=2,
        dtype="float32",
        devices=["cpu"],
    )

    passages = [
        "timer t304 value ms1000",
        "qod profile handover",
        "rrc timer t304 handover",
    ]
    scores = reranker.score_pairs([("timer t304", p) for p in passages], batch_size=2)
    assert len(scores) == 3
    assert all(isinstance(s, float) for s in scores)

    ranked = reranker.rerank("timer t304", passages, top_k=2)
    assert len(ranked) == 2
    assert ranked[0][1] >= ranked[1][1]
    assert {idx for idx, _ in ranked}.issubset({0, 1, 2})


def test_otel_reranker_two_replica_parallel_matches_single_replica(
    tmp_path: Path,
) -> None:
    model_dir = _build_tiny_sequence_classifier_dir(tmp_path / "tiny_reranker_mp")
    single = OTelReranker(
        model_name_or_path=str(model_dir),
        max_length=32,
        batch_size=2,
        dtype="float32",
        devices=["cpu"],
    )
    dual = OTelReranker(
        model_name_or_path=str(model_dir),
        max_length=32,
        batch_size=2,
        dtype="float32",
        devices=["cpu", "cpu"],
    )

    pairs = [
        ("timer t304", "timer t304 value ms1000"),
        ("timer t304", "qod profile"),
        ("rrc handover", "rrc timer t304 handover"),
        ("qod profile", "qod profile value"),
        ("rrc", "handover value ms1000"),
    ]
    s_single = single.score_pairs(pairs)
    s_dual = dual.score_pairs(pairs)
    assert len(s_dual) == len(s_single) == 5
    for a, b in zip(s_single, s_dual):
        assert abs(a - b) < 1e-5
