"""Structure-aware streaming Markdown chunker writing directly into SQLite WAL."""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sqlite3
from pathlib import Path
from typing import Iterator, Sequence

import tiktoken

logger = logging.getLogger(__name__)

DEFAULT_IN_DIR = Path("data/raw")
DEFAULT_DB_PATH = Path("data/processed/chunks.sqlite")
ENCODING_NAME = "cl100k_base"
TARGET_CHUNK_TOKENS = 384
OVERLAP_TOKENS = 64
MAX_TABLE_TOKENS = 512
BATCH_SIZE = 1000

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")


def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str, enc: tiktoken.Encoding | None = None) -> int:
    """Count tokens using cl100k_base safely."""
    encoder = enc or _get_encoding()
    return len(encoder.encode(text, disallowed_special=()))


def parse_doc_metadata(raw_dir: Path, md_path: Path) -> tuple[str, str, str, str]:
    """Infer (body, release, doc_id, rel_path) from a downloaded raw.md path."""
    rel = md_path.relative_to(raw_dir)
    parts = rel.parts
    rel_path = rel.as_posix()

    body = "unknown"
    release = ""
    doc_id = md_path.parent.name or md_path.stem

    if len(parts) >= 2 and parts[0].upper() == "GSMA":
        body = parts[1]
        rest = parts[2:]
    else:
        body = parts[0] if len(parts) >= 2 else "unknown"
        rest = parts[1:]

    if "marked" in rest:
        idx = rest.index("marked")
        after_marked = rest[idx + 1 :]
    else:
        after_marked = rest

    for seg in after_marked:
        if re.match(r"^Rel-\d+", seg, re.IGNORECASE):
            release = seg
            break

    # Use deepest meaningful folder before raw.md as doc_id.
    if len(after_marked) >= 2:
        doc_id = after_marked[-2]
    elif after_marked:
        doc_id = after_marked[0]

    return body, release, doc_id, rel_path


def format_breadcrumb(body: str, doc_id: str, section_path: str, release: str = "") -> str:
    """Build compact chunk header `[body [release] doc_id | section_path]`."""
    prefix_parts = [body]
    if release:
        prefix_parts.append(release)
    prefix_parts.append(doc_id)
    left = " ".join(p for p in prefix_parts if p)
    sec = section_path or "Document"
    return f"[{left} | {sec}]"


def _split_text_blocks_and_tables(lines: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Partition section lines into ('text', lines) and ('table', lines) blocks."""
    blocks: list[tuple[str, list[str]]] = []
    i = 0
    n = len(lines)
    text_buf: list[str] = []

    def _flush_text() -> None:
        nonlocal text_buf
        if any(ln.strip() for ln in text_buf):
            blocks.append(("text", text_buf))
        text_buf = []

    while i < n:
        line = lines[i]
        if (
            i + 1 < n
            and _TABLE_ROW_RE.match(line)
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            _flush_text()
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < n and _TABLE_ROW_RE.match(lines[i]):
                table_lines.append(lines[i])
                i += 1
            blocks.append(("table", table_lines))
        else:
            text_buf.append(line)
            i += 1

    _flush_text()
    return blocks


def _chunk_table_lines(
    table_lines: Sequence[str],
    header_prefix: str,
    enc: tiktoken.Encoding,
    *,
    max_table_tokens: int = MAX_TABLE_TOKENS,
) -> list[str]:
    """Keep table whole if <= max_table_tokens; else split by rows repeating header."""
    full_table = "\n".join(table_lines).strip()
    full_chunk = f"{header_prefix}\n{full_table}"
    if count_tokens(full_chunk, enc) <= max_table_tokens or len(table_lines) <= 2:
        return [full_chunk]

    table_header = "\n".join(table_lines[:2])
    data_rows = table_lines[2:]
    chunks: list[str] = []
    current_rows: list[str] = []

    for row in data_rows:
        candidate_rows = [*current_rows, row]
        candidate_text = f"{header_prefix}\n{table_header}\n" + "\n".join(candidate_rows)
        if current_rows and count_tokens(candidate_text, enc) > max_table_tokens:
            chunks.append(
                f"{header_prefix}\n{table_header}\n" + "\n".join(current_rows)
            )
            current_rows = [row]
        else:
            current_rows = candidate_rows

    if current_rows:
        chunks.append(f"{header_prefix}\n{table_header}\n" + "\n".join(current_rows))

    return chunks


def _chunk_prose_text(
    text: str,
    header_prefix: str,
    enc: tiktoken.Encoding,
    *,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[str]:
    """Token-window chunk prose with overlap while accounting for breadcrumb header tokens."""
    cleaned = text.strip()
    if not cleaned:
        return []

    header_toks = count_tokens(header_prefix + "\n", enc)
    body_budget = max(64, target_tokens - header_toks)
    step_overlap = min(max(0, overlap_tokens), body_budget // 2)

    tokens = enc.encode(cleaned, disallowed_special=())
    if len(tokens) <= body_budget:
        return [f"{header_prefix}\n{cleaned}"]

    chunks: list[str] = []
    stride = max(1, body_budget - step_overlap)
    start = 0
    while start < len(tokens):
        end = min(len(tokens), start + body_budget)
        piece = enc.decode(tokens[start:end]).strip()
        if piece:
            chunks.append(f"{header_prefix}\n{piece}")
        if end >= len(tokens):
            break
        start += stride
    return chunks


def iter_markdown_sections(md_path: Path) -> Iterator[tuple[str, list[str]]]:
    """Stream sections `(section_path, lines)` from a Markdown file line by line."""
    heading_stack: list[tuple[int, str]] = []
    section_lines: list[str] = []

    def _current_section_path() -> str:
        if not heading_stack:
            return "Document"
        return " > ".join(title for _, title in heading_stack)

    with md_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n")
            match = _HEADING_RE.match(line)
            if match:
                if any(ln.strip() for ln in section_lines):
                    yield _current_section_path(), section_lines
                section_lines = []
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            else:
                section_lines.append(line)

    if any(ln.strip() for ln in section_lines):
        yield _current_section_path(), section_lines


def iter_chunks_for_file(
    md_path: Path,
    raw_dir: Path,
    *,
    enc: tiktoken.Encoding | None = None,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    max_table_tokens: int = MAX_TABLE_TOKENS,
) -> Iterator[tuple[str, str, str, str, str, str, str, int]]:
    """Yield SQLite row tuples for a single raw.md file in bounded RAM."""
    encoder = enc or _get_encoding()
    body, release, doc_id, rel_path = parse_doc_metadata(raw_dir, md_path)
    chunk_idx = 0

    for section_path, lines in iter_markdown_sections(md_path):
        breadcrumb = format_breadcrumb(body, doc_id, section_path, release=release)
        for kind, block_lines in _split_text_blocks_and_tables(lines):
            if kind == "table":
                pieces = _chunk_table_lines(
                    block_lines,
                    breadcrumb,
                    encoder,
                    max_table_tokens=max_table_tokens,
                )
            else:
                pieces = _chunk_prose_text(
                    "\n".join(block_lines),
                    breadcrumb,
                    encoder,
                    target_tokens=target_tokens,
                    overlap_tokens=overlap_tokens,
                )
            for piece in pieces:
                chunk_id = hashlib.sha256(
                    f"{rel_path}:{chunk_idx}".encode("utf-8")
                ).hexdigest()
                tok_count = count_tokens(piece, encoder)
                yield (
                    chunk_id,
                    body,
                    doc_id,
                    release,
                    rel_path,
                    section_path,
                    piece,
                    tok_count,
                )
                chunk_idx += 1


def init_chunks_db(conn: sqlite3.Connection) -> None:
    """Configure SQLite WAL pragmas and ensure the chunks table & indexes exist."""
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            body TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            release TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            section_path TEXT NOT NULL,
            text TEXT NOT NULL,
            token_count INTEGER NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_body ON chunks(body);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);")
    conn.commit()


def chunk_corpus_to_sqlite(
    raw_dir: Path = DEFAULT_IN_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    *,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    max_table_tokens: int = MAX_TABLE_TOKENS,
    batch_size: int = BATCH_SIZE,
) -> dict[str, int]:
    """Stream all raw.md files under raw_dir into SQLite in batches of 1,000."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    init_chunks_db(conn)

    enc = _get_encoding()
    doc_count = 0
    chunk_count = 0
    batch: list[tuple[str, str, str, str, str, str, str, int]] = []

    insert_sql = """
        INSERT OR REPLACE INTO chunks (
            chunk_id, body, doc_id, release, rel_path, section_path, text, token_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """

    try:
        for md_path in sorted(raw_dir.rglob("raw.md")):
            doc_count += 1
            for row in iter_chunks_for_file(
                md_path,
                raw_dir,
                enc=enc,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
                max_table_tokens=max_table_tokens,
            ):
                batch.append(row)
                chunk_count += 1
                if len(batch) >= batch_size:
                    conn.executemany(insert_sql, batch)
                    conn.commit()
                    batch.clear()

        if batch:
            conn.executemany(insert_sql, batch)
            conn.commit()
            batch.clear()
    finally:
        conn.close()

    return {"doc_count": doc_count, "chunk_count": chunk_count}


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the streaming Markdown chunker."""
    parser = argparse.ArgumentParser(
        description="Stream raw.md files into structure-aware SQLite WAL chunks."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--target-tokens", type=int, default=TARGET_CHUNK_TOKENS)
    parser.add_argument("--overlap-tokens", type=int, default=OVERLAP_TOKENS)
    parser.add_argument("--max-table-tokens", type=int, default=MAX_TABLE_TOKENS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    stats = chunk_corpus_to_sqlite(
        raw_dir=args.raw_dir,
        db_path=args.db_path,
        target_tokens=args.target_tokens,
        overlap_tokens=args.overlap_tokens,
        max_table_tokens=args.max_table_tokens,
        batch_size=args.batch_size,
    )
    logger.info(
        "Chunked %d docs into %d chunks at %s",
        stats["doc_count"],
        stats["chunk_count"],
        args.db_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
