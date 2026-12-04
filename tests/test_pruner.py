from __future__ import annotations

import tiktoken

from telco_rag.rerank.pruner import (
    ContextPruner,
    decompose_chunk_to_micro_spans,
    split_sentences_telecom,
)


class _KeywordMockReranker:
    """Deterministic scorer rewarding target telecom keywords/markers."""

    def __init__(self, weights: dict[str, float]) -> None:
        self.weights = weights

    def score_pairs(self, pairs: list[tuple[str, str]], *, batch_size: int | None = None) -> list[float]:
        scores: list[float] = []
        for _, passage in pairs:
            score = 0.0
            for kw, w in self.weights.items():
                if kw in passage:
                    score += w
            scores.append(score)
        return scores


def test_split_sentences_preserves_clauses_ies_and_timers() -> None:
    text = (
        "Clause 5.3.5.1 specifies timer T310 (0.5 ms) and IE maxHARQ-Tx. "
        "See e.g. TS 38.331 Sec. 5.3.5 for details. "
        "Upon expiry, the UE initiates RRC re-establishment."
    )
    sentences = split_sentences_telecom(text)
    assert sentences == [
        "Clause 5.3.5.1 specifies timer T310 (0.5 ms) and IE maxHARQ-Tx.",
        "See e.g. TS 38.331 Sec. 5.3.5 for details.",
        "Upon expiry, the UE initiates RRC re-establishment.",
    ]


def test_decompose_markdown_table_rows_preserve_column_headers() -> None:
    chunk = (
        "[3GPP Rel-19 38331 | 5.3.5.1 Parameters]\n"
        "Introductory clause 5.3.5.1 defines timer T304.\n\n"
        "| Timer | MinValue | MaxValue |\n"
        "| --- | --- | --- |\n"
        "| T300 | ms100 | ms2000 |\n"
        "| T304 | ms50 | ms10000 |\n"
    )
    spans = decompose_chunk_to_micro_spans(chunk, chunk_id="c1", chunk_rank=0)
    assert len(spans) == 3
    assert spans[0].kind == "prose"
    assert spans[1].kind == "table_row"
    assert spans[2].kind == "table_row"
    assert "| Timer | MinValue | MaxValue |" in spans[1].text
    assert "| T300 | ms100 | ms2000 |" in spans[1].text
    assert "| Timer | MinValue | MaxValue |" in spans[2].text
    assert "| T304 | ms50 | ms10000 |" in spans[2].text


def test_context_pruner_respects_token_budget_groups_headers_and_restores_doc_order() -> None:
    # Build 4 candidate chunks; Stage 1 should pick top 3.
    # Within chunk 0, span_index 0 ("First sentence") has lower score than span_index 2 ("Third sentence"),
    # verifying Stage 3 restores original (chunk_rank, span_index) document order!
    chunk_a = {
        "chunk_id": "c_a",
        "text": (
            "[3GPP Rel-19 38331 | 5.3.5 RRC reconfiguration]\n"
            "First sentence mentions KEY_LOW timer T300. "
            "Second sentence mentions irrelevant padding words. "
            "Third sentence specifies KEY_HIGH timer T304 is set to ms1000.\n\n"
            "| Parameter | Value |\n"
            "| --- | --- |\n"
            "| maxHARQ-Tx | 4 |\n"
            "| KEY_TABLE | ms500 |\n"
        ),
    }
    chunk_b = {
        "chunk_id": "c_b",
        "text": (
            "[ETSI TS103 | 6.2 Security]\n"
            "KEY_MED TLS 1.3 cipher suite TLS_AES_256_GCM_SHA384 is mandatory. "
            "Filler sentence with extra tokens " + ("word " * 120) + "end."
        ),
    }
    chunk_c = {
        "chunk_id": "c_c",
        "text": "[CAMARA QoD | 4.1]\nBasic QoD endpoint overview with low score.",
    }
    chunk_d = {
        "chunk_id": "c_d",
        "text": "[ITU G.984 | 3.1]\nUnrelated GPON frame sync noise.",
    }

    reranker = _KeywordMockReranker(
        {
            "KEY_HIGH": 10.0,
            "KEY_TABLE": 8.0,
            "KEY_MED": 6.0,
            "KEY_LOW": 4.0,
            "QoD": 1.0,
        }
    )
    pruner = ContextPruner(reranker, top_chunks=3, max_context_tokens=90)
    pruned, meta = pruner.prune("What is T304 value?", [chunk_d, chunk_c, chunk_b, chunk_a])

    enc = tiktoken.get_encoding("cl100k_base")
    tok_len = len(enc.encode(pruned, disallowed_special=()))
    assert tok_len <= 90
    assert meta["context_tokens"] == tok_len
    assert meta["top_chunk_ids"] == ["c_a", "c_b", "c_c"]

    # Header for c_a must appear once (grouped), not repeated per span.
    assert pruned.count("[3GPP Rel-19 38331 | 5.3.5 RRC reconfiguration]") == 1
    assert "| Parameter | Value |" in pruned
    assert "| KEY_TABLE | ms500 |" in pruned

    # In original document order, KEY_LOW (span 0) must precede KEY_HIGH (span 2) and KEY_TABLE (span 4),
    # even though KEY_HIGH scored higher in Stage 3!
    if "KEY_LOW" in pruned:
        assert pruned.index("KEY_LOW") < pruned.index("KEY_HIGH")
    assert pruned.index("KEY_HIGH") < pruned.index("KEY_TABLE")
    if "KEY_MED" in pruned:
        assert pruned.index("KEY_TABLE") < pruned.index("KEY_MED")


def test_context_pruner_always_includes_top_span_if_over_budget() -> None:
    long_sent = "Clause 5.3.5.1 " + ("parameter " * 80) + "T304."
    chunk = {"chunk_id": "c_1", "text": f"[3GPP 38331 | 5.3.5]\n{long_sent}"}
    pruner = ContextPruner(_KeywordMockReranker({"T304": 5.0}), top_chunks=1, max_context_tokens=20)
    pruned, meta = pruner.prune("T304?", [chunk])
    assert meta["selected_span_count"] == 1
    assert "T304." in pruned
