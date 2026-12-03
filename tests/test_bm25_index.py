from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from telco_rag.corpus.chunker import init_chunks_db
from telco_rag.retrieval.bm25_index import BM25Builder, BM25Searcher, tokenize_texts


def _seed_sqlite(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    init_chunks_db(conn)
    rows = [
        (
            "chk_n3gpp",
            "3GPP",
            "23501",
            "Rel-19",
            "marked/Rel-19/23501/raw.md",
            "4.2.8 Non-3GPP access",
            "[3GPP Rel-19 23501 | 4.2.8] N3GPP access connects via N3IWF to AMF as specified in TS 23.501.",
            20,
        ),
        (
            "chk_rrc",
            "3GPP",
            "38331",
            "Rel-19",
            "marked/Rel-19/38331/raw.md",
            "5.3.5 RRC reconfiguration",
            "[3GPP Rel-19 38331 | 5.3.5] RRC reconfiguration starts timer T304 and configures 5QI mapping in TS 38.331.",
            20,
        ),
        (
            "chk_other",
            "3GPP",
            "23502",
            "Rel-19",
            "marked/Rel-19/23502/raw.md",
            "4.3 Session management",
            "[3GPP Rel-19 23502 | 4.3] PDU session establishment procedure references TS 23.502 signaling flows.",
            18,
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


def test_tokenize_keeps_telecom_acronyms_and_spec_numbers_intact() -> None:
    tokens = tokenize_texts(["N3GPP over TS 23.501 with 5QI and RRC"])[0]
    assert "n3gpp" in tokens
    assert "23.501" in tokens
    assert "5qi" in tokens
    assert "rrc" in tokens


def test_bm25_builder_saves_without_corpus_and_mmap_searcher_ranks_exact_matches(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "chunks.sqlite"
    index_dir = tmp_path / "bm25"
    _seed_sqlite(db_path)

    stats = BM25Builder(db_path=db_path, index_dir=index_dir, batch_size=2).build()
    assert stats["doc_count"] == 3
    assert stats["vocab_size"] > 0

    # Must NOT duplicate corpus texts on disk.
    assert not (index_dir / "corpus.jsonl").exists()
    chunk_ids = json.loads((index_dir / "chunk_ids.json").read_text(encoding="utf-8"))
    assert chunk_ids == ["chk_n3gpp", "chk_rrc", "chk_other"]

    searcher = BM25Searcher(index_dir=index_dir)

    res_n3gpp = searcher.search("N3GPP N3IWF", top_k=10)
    assert len(res_n3gpp) == 3
    assert res_n3gpp[0][0] == "chk_n3gpp"
    assert res_n3gpp[0][1] > res_n3gpp[1][1]

    res_spec = searcher.search("TS 23.501", top_k=2)
    assert len(res_spec) == 2
    assert res_spec[0][0] == "chk_n3gpp"

    res_rrc = searcher.search("5QI TS 38.331", top_k=2)
    assert res_rrc[0][0] == "chk_rrc"

    assert searcher.search("the and or", top_k=5) == []
    assert searcher.search("N3GPP", top_k=0) == []
