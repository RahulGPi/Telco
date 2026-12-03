from __future__ import annotations

import sqlite3
from pathlib import Path

from telco_rag.corpus.chunker import chunk_corpus_to_sqlite


def test_chunker_nested_headers_oversized_table_and_idempotency(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    doc_dir = raw_dir / "GSMA" / "3GPP" / "marked" / "Rel-19" / "38_series" / "38331"
    doc_dir.mkdir(parents=True, exist_ok=True)

    # Build a doc with nested headings, long prose, and an oversized table (> 512 tokens).
    prose = " ".join(
        f"Timer T304 step {i} configures parameter maxHARQ-Tx on interface Uu."
        for i in range(90)
    )
    table_rows = "\n".join(
        f"| IE_Param_{i:03d} | ENUMERATED_VALUE_{i:03d} | Mandatory configuration rule number {i:03d} for RRC reconfiguration |"
        for i in range(45)
    )
    md_content = (
        "# 5 Procedures\n"
        "## 5.3 Connection control\n"
        "### 5.3.5 RRC reconfiguration\n"
        f"{prose}\n\n"
        "#### 5.3.5.1 Parameters\n"
        "| Parameter | Type | Description |\n"
        "| --- | --- | --- |\n"
        f"{table_rows}\n"
    )
    (doc_dir / "raw.md").write_text(md_content, encoding="utf-8")

    db_path = tmp_path / "chunks.sqlite"
    stats1 = chunk_corpus_to_sqlite(raw_dir=raw_dir, db_path=db_path, batch_size=2)
    assert stats1["doc_count"] == 1
    assert stats1["chunk_count"] >= 4

    # Idempotent re-run must keep exact same row count.
    stats2 = chunk_corpus_to_sqlite(raw_dir=raw_dir, db_path=db_path, batch_size=2)
    assert stats2 == stats1

    conn = sqlite3.connect(str(db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        rows = conn.execute(
            "SELECT chunk_id, body, doc_id, release, section_path, text, token_count FROM chunks ORDER BY rowid"
        ).fetchall()
        assert len(rows) == stats1["chunk_count"]

        for _, body, doc_id, release, section_path, text, token_count in rows:
            assert body == "3GPP"
            assert doc_id == "38331"
            assert release == "Rel-19"
            assert text.startswith(f"[3GPP Rel-19 38331 | {section_path}]")
            assert token_count <= 512

        table_chunks = [r for r in rows if "5.3.5.1 Parameters" in r[4]]
        assert len(table_chunks) >= 2
        for tc in table_chunks:
            assert "| Parameter | Type | Description |" in tc[5]
            assert "| --- | --- | --- |" in tc[5]
    finally:
        conn.close()
