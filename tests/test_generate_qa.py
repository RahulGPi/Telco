from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from telco_rag.synth.generate_qa import (
    ValidationCandidate,
    evidence_matches_chunk,
    generate_qa_candidates,
    validate_candidate_against_chunk,
)
from telco_rag.synth.sampler import SampledChunk


def _sample_chunk(chunk_id: str = "chk_1") -> SampledChunk:
    return SampledChunk(
        chunk_id=chunk_id,
        body="3GPP",
        doc_id="38331",
        release="Rel-19",
        rel_path="marked/Rel-19/38331/raw.md",
        section_path="5.3.5 RRC reconfiguration",
        text=(
            "[3GPP 38331 | 5.3.5 RRC reconfiguration]\n"
            "Upon receiving RRCReconfiguration including reconfigurationWithSync, "
            "the UE shall start timer T304 with the value set to t304 as included in "
            "reconfigurationWithSync, and if T304 expires the UE shall initiate the "
            "RRC connection re-establishment procedure."
        ),
        token_count=150,
        stratum="3GPP_REL19",
        hard_negative_chunk_ids=["chk_0", "chk_2"],
    )


def test_schema_validation_enforces_mcq_and_tf_rules() -> None:
    chunk = _sample_chunk()
    valid_mcq = ValidationCandidate(
        ID="VAL_0001",
        question_type="MCQ",
        question="Which timer is started when reconfigurationWithSync is received?",
        options={"A": "T300", "B": "T304", "C": "T310", "D": "T311"},
        answer="b",
        evidence_quote="the UE shall start timer T304 with the value set to t304",
        gold_chunk_id=chunk.chunk_id,
        body=chunk.body,
        doc_id=chunk.doc_id,
        hard_negative_chunk_ids=chunk.hard_negative_chunk_ids,
    )
    assert valid_mcq.answer == "B"

    valid_tf = ValidationCandidate(
        ID="VAL_0002",
        question_type="TF",
        question="True or False: Expiration of T304 triggers RRC connection re-establishment.",
        options=None,
        answer="true",
        evidence_quote="if T304 expires the UE shall initiate the RRC connection re-establishment procedure",
        gold_chunk_id=chunk.chunk_id,
        body=chunk.body,
        doc_id=chunk.doc_id,
    )
    assert valid_tf.answer == "TRUE"

    with pytest.raises(ValidationError):
        ValidationCandidate(
            ID="VAL_0003",
            question_type="MCQ",
            question="Which timer is started when reconfigurationWithSync is received?",
            options={"A": "T300", "B": "T304", "C": "T310", "D": "T311"},
            answer="E",
            evidence_quote="the UE shall start timer T304 with the value set to t304",
            gold_chunk_id=chunk.chunk_id,
            body=chunk.body,
            doc_id=chunk.doc_id,
        )

    with pytest.raises(ValidationError):
        ValidationCandidate(
            ID="VAL_0004",
            question_type="TF",
            question="True or False: T304 is stopped on expiry.",
            options={"A": "TRUE", "B": "FALSE"},
            answer="TRUE",
            evidence_quote="the UE shall start timer T304 with the value set to t304",
            gold_chunk_id=chunk.chunk_id,
            body=chunk.body,
            doc_id=chunk.doc_id,
        )


def test_post_validator_rejects_ungrounded_evidence() -> None:
    chunk = _sample_chunk()
    assert evidence_matches_chunk(
        "the UE shall start timer T304 with the value set to t304", chunk.text
    )
    assert not evidence_matches_chunk(
        "the UE shall start timer T399 with value ms5000 immediately", chunk.text
    )

    with pytest.raises(ValueError, match="evidence_quote"):
        validate_candidate_against_chunk(
            {
                "question": "What value is assigned to timer T399 upon handover failure?",
                "options": {"A": "ms100", "B": "ms200", "C": "ms500", "D": "ms1000"},
                "answer": "D",
                "evidence_quote": "timer T399 is always configured to ms1000 during handover",
            },
            item_id="VAL_0001",
            question_type="MCQ",
            chunk=chunk,
        )


def test_generate_qa_retries_filters_and_resumes_from_checkpoint(tmp_path: Path) -> None:
    chunks = [_sample_chunk(f"chk_{i}") for i in range(4)]
    out_path = tmp_path / "val_candidates.jsonl"

    # Pre-seed checkpoint with chk_0 already completed as VAL_0001.
    preseeded = ValidationCandidate(
        ID="VAL_0001",
        question_type="MCQ",
        question="Which timer is started upon receiving reconfigurationWithSync?",
        options={"A": "T300", "B": "T304", "C": "T310", "D": "T311", "E": "T321"},
        answer="B",
        evidence_quote="the UE shall start timer T304 with the value set to t304",
        gold_chunk_id="chk_0",
        body="3GPP",
        doc_id="38331",
        hard_negative_chunk_ids=["chk_0", "chk_2"],
    )
    out_path.write_text(preseeded.model_dump_json() + "\n", encoding="utf-8")

    request_count = 0
    saw_rate_limit = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count, saw_rate_limit
        request_count += 1
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]

        # Trigger one 429 rate-limit response to verify retry/backoff.
        if not saw_rate_limit:
            saw_rate_limit = True
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate"})

        if "Question Type: TF" in user_msg:
            payload = {
                "question": "True or False: Expiry of T304 triggers RRC connection re-establishment.",
                "options": None,
                "answer": "TRUE",
                "evidence_quote": "if T304 expires the UE shall initiate the RRC connection re-establishment procedure",
            }
        elif "chk_2" in user_msg or request_count == 3:
            # Verify invalid/hallucinated evidence is deterministically rejected.
            payload = {
                "question": "Which timer controls SCell deactivation in RRC_IDLE?",
                "options": {"A": "T300", "B": "T304", "C": "T399", "D": "T321"},
                "answer": "C",
                "evidence_quote": "completely fabricated quote not in the chunk text at all",
            }
        else:
            payload = {
                "question": "Which procedure does the UE initiate if timer T304 expires?",
                "options": {
                    "A": "RRC setup",
                    "B": "RRC connection re-establishment",
                    "C": "Paging reception",
                    "D": "NAS detach",
                },
                "answer": "B",
                "evidence_quote": "if T304 expires the UE shall initiate the RRC connection re-establishment procedure",
            }

        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    transport = httpx.MockTransport(handler)
    created = asyncio.run(
        generate_qa_candidates(
            chunks,
            out_path,
            base_url="https://mock.llm.local/v1",
            api_key="test-key",
            model="test-model",
            concurrency=1,
            max_retries=2,
            base_backoff=0.0,
            transport=transport,
        )
    )

    assert saw_rate_limit is True
    # chk_0 was skipped due to checkpoint; chk_1, chk_2, chk_3 queried (+1 retry for 429 = 4 requests).
    assert request_count == 4
    # chk_1 (MCQ) and chk_3 (TF) pass; chk_2 rejected for ungrounded evidence.
    assert len(created) == 2
    assert [c.ID for c in created] == ["VAL_0002", "VAL_0003"]
    assert [c.question_type for c in created] == ["MCQ", "TF"]

    lines = [
        ValidationCandidate.model_validate_json(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row.ID for row in lines] == ["VAL_0001", "VAL_0002", "VAL_0003"]
    assert [row.gold_chunk_id for row in lines] == ["chk_0", "chk_1", "chk_3"]
