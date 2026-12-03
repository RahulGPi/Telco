from __future__ import annotations

import hashlib
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from telco_rag.synth.sampler import (
    allocate_strata_quotas,
    is_low_information_chunk,
    sample_chunks_from_db,
)


def _make_in_memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            body TEXT,
            doc_id TEXT,
            release TEXT,
            rel_path TEXT,
            section_path TEXT,
            text TEXT,
            token_count INTEGER
        )
        """
    )
    conn.execute("CREATE INDEX idx_chunks_body ON chunks(body)")
    conn.execute("CREATE INDEX idx_chunks_doc_id ON chunks(doc_id)")
    return conn


def _insert_chunk(
    conn: sqlite3.Connection,
    *,
    body: str,
    doc_id: str,
    idx: int,
    release: str = "",
    section_path: str = "5.3 Procedure",
    text: str | None = None,
    token_count: int = 180,
) -> str:
    chunk_id = hashlib.sha256(f"{body}:{doc_id}:{idx}".encode()).hexdigest()
    body_text = text or (
        f"[{body} {doc_id} | {section_path}]\n"
        f"The UE shall start timer T310 with value ms1000 when N310 consecutive "
        f"out-of-sync indications are received from lower layers in state RRC_CONNECTED. "
        f"Procedure step {idx} sets parameter maxHARQ-Tx to 4 on interface Uu."
    )
    conn.execute(
        """
        INSERT INTO chunks (chunk_id, body, doc_id, release, rel_path, section_path, text, token_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            chunk_id,
            body,
            doc_id,
            release,
            f"marked/{release or 'main'}/{doc_id}/raw.md",
            section_path,
            body_text,
            token_count,
        ),
    )
    return chunk_id


def test_low_information_filters() -> None:
    assert is_low_information_chunk("short", "5.1", token_count=50) == (True, "too_short")
    assert is_low_information_chunk(
        "1.1 Scope ............ 4\n1.2 Architecture ............ 7\n2 References ............ 9\n3 Definitions ............ 12",
        "Table of Contents",
        token_count=150,
    )[0]
    assert is_low_information_chunk(
        "[1] 3GPP TS 38.331\n[2] 3GPP TS 38.300\n[3] ITU-T G.984",
        "2 Normative references",
        token_count=150,
    )[0]
    assert is_low_information_chunk(
        "Copyright 2025 3GPP. All rights reserved. No part may be reproduced without prior written permission.",
        "Notice",
        token_count=150,
    )[0]
    assert is_low_information_chunk(
        "AMF   Access and Mobility Management Function\nSMF   Session Management Function\nUPF   User Plane Function\nNRF   Network Repository Function",
        "3.2 Abbreviations",
        token_count=150,
    )[0]
    assert is_low_information_chunk(
        "[3GPP 38331 | 5.3.5]\nUpon reception of RRCReconfiguration, the UE sets timer T304 to ms1000.",
        "5.3.5 RRC reconfiguration",
        token_count=180,
    ) == (False, None)


def test_allocate_strata_quotas_renormalizes_missing_bodies() -> None:
    # Only 3GPP_REL19 (0.55) and TMFORUM_CAMARA (0.05) exist -> ~91.7% vs ~8.3%.
    quotas = allocate_strata_quotas(
        {"3GPP_REL19": 200, "TMFORUM_CAMARA": 50},
        target_n=120,
    )
    assert sum(quotas.values()) == 120
    assert quotas["3GPP_REL19"] == 110
    assert quotas["TMFORUM_CAMARA"] == 10


def test_sample_chunks_stratified_filtering_and_hard_negatives() -> None:
    conn = _make_in_memory_db()
    try:
        # Insert informative chunks across multiple strata.
        for i in range(40):
            _insert_chunk(conn, body="3GPP", release="Rel-19", doc_id=f"38331_{i // 5}", idx=i)
        # Non-Rel-19 3GPP should be ignored by 3GPP_REL19 stratum.
        for i in range(10):
            _insert_chunk(conn, body="3GPP", release="Rel-15", doc_id="36331", idx=100 + i)
        for i in range(20):
            _insert_chunk(conn, body="ETSI", doc_id=f"TS103_{i // 5}", idx=i)
        for i in range(15):
            _insert_chunk(conn, body="TMForum", doc_id=f"TMF620_{i // 5}", idx=i)
        for i in range(15):
            _insert_chunk(conn, body="CAMARA", doc_id=f"QoD_{i // 5}", idx=i)

        # Insert low-information chunks that must be filtered out.
        _insert_chunk(
            conn,
            body="ETSI",
            doc_id="TS103_0",
            idx=900,
            section_path="2 Normative references",
            text="[1] ETSI TS 103 000\n[2] ETSI TS 103 001\n[3] 3GPP TS 23.501",
            token_count=180,
        )
        _insert_chunk(
            conn,
            body="ETSI",
            doc_id="TS103_0",
            idx=901,
            section_path="5.1 Short",
            token_count=40,
        )
        conn.commit()

        sampled = sample_chunks_from_db(conn, n=40, min_tokens=120, seed=7)
        assert len(sampled) == 40

        strata_counts = Counter(c.stratum for c in sampled)
        assert set(strata_counts.keys()) == {"3GPP_REL19", "ETSI", "TMFORUM_CAMARA"}
        # 3GPP_REL19 has weight 0.55/(0.55+0.15+0.05) = 29/40 -> ~29
        assert strata_counts["3GPP_REL19"] >= 27
        assert all(c.release != "Rel-15" for c in sampled)
        assert all("references" not in c.section_path.lower() for c in sampled)
        assert all(c.token_count >= 120 for c in sampled)

        for item in sampled:
            assert 1 <= len(item.hard_negative_chunk_ids) <= 3
            assert item.chunk_id not in item.hard_negative_chunk_ids
    finally:
        conn.close()
