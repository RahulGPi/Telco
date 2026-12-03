"""Stratified streaming chunk sampler across telecom standards bodies."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sqlite3
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/processed/chunks.sqlite")
DEFAULT_OUT_PATH = Path("data/processed/sampled_chunks.jsonl")

DEFAULT_STRATA_WEIGHTS: dict[str, float] = {
    "3GPP_REL19": 0.55,
    "ETSI": 0.15,
    "ITU": 0.10,
    "ORAN": 0.10,
    "GSMA": 0.05,
    "TMFORUM_CAMARA": 0.05,
}

_TOC_SECTION_RE = re.compile(
    r"\b(table\s+of\s+contents|contents|list\s+of\s+figures|list\s+of\s+tables)\b",
    re.IGNORECASE,
)
_REF_SECTION_RE = re.compile(
    r"(?:^|\||/)\s*(?:\d+(?:\.\d+)*\s+)?(?:normative\s+|informative\s+)?(?:references|bibliography)\s*(?:$|\||/)",
    re.IGNORECASE,
)
_ABBREV_SECTION_RE = re.compile(
    r"\b(abbreviations(?:\s+and\s+acronyms)?|acronyms(?:\s+and\s+abbreviations)?|symbols\s+and\s+abbreviations)\b",
    re.IGNORECASE,
)
_BOILERPLATE_SECTION_RE = re.compile(
    r"\b(copyright|legal\s+notice|intellectual\s+property|document\s+history|change\s+history)\b",
    re.IGNORECASE,
)
_TOC_LINE_RE = re.compile(r"(?:\.{3,}|\s{4,})\s*\d+\s*$")
_ABBREV_LINE_RE = re.compile(
    r"^(?:\|\s*\*?\*?[A-Z0-9][A-Z0-9\-/]{1,15}\*?\*?\s*\||[A-Z0-9][A-Z0-9\-/]{1,15}(?:\s{2,}|\t|\s+[-–:]\s+)\S+)"
)
_REF_LINE_RE = re.compile(
    r"^(?:\[\d+\]|\[[ivx]+\]|\*\s*(?:3GPP|ETSI|ITU|RFC|IEEE|TMF|GSMA|O-RAN)\b|(?:3GPP\s+T[SR]|ETSI\s+(?:TS|TR|ES|EN)|ITU-[TR]|IETF\s+RFC)\s+[\w\.\-]+)",
    re.IGNORECASE,
)
_COPYRIGHT_PHRASES = (
    "all rights reserved",
    "no part of this",
    "may be reproduced",
    "copyright",
    "©",
    "intellectual property rights",
    "notice of disclaimer",
    "without prior written permission",
    "the present document has been developed within",
)


class SampledChunk(BaseModel):
    """A sampled source chunk paired with adjacent hard-negative chunk IDs."""

    chunk_id: str
    body: str
    doc_id: str
    release: str = ""
    rel_path: str = ""
    section_path: str = ""
    text: str
    token_count: int
    stratum: str
    hard_negative_chunk_ids: list[str] = Field(default_factory=list)


def classify_stratum(body: str, release: str = "", rel_path: str = "") -> str | None:
    """Map a chunk's standards body/release metadata to a sampling stratum."""
    b = (body or "").strip().lower()
    r = (release or "").strip().lower()
    p = (rel_path or "").strip().lower()

    if "3gpp" in b:
        if "rel-19" in r or "rel-19" in b or "rel-19" in p:
            return "3GPP_REL19"
        return None
    if "etsi" in b:
        return "ETSI"
    if "itu" in b:
        return "ITU"
    if "o-ran" in b or "oran" in b:
        return "ORAN"
    if "tmforum" in b or "tm forum" in b or "tmf" in b or "camara" in b:
        return "TMFORUM_CAMARA"
    if "gsma" in b:
        return "GSMA"
    return None


def strip_breadcrumb_header(text: str) -> str:
    """Remove leading `[body doc_id | section]` header line if present."""
    stripped = text.lstrip()
    if stripped.startswith("[") and "\n" in stripped:
        first_line, rest = stripped.split("\n", 1)
        if first_line.endswith("]") and "|" in first_line:
            return rest.strip()
    return stripped.strip()


def is_low_information_chunk(
    text: str,
    section_path: str = "",
    token_count: int | None = None,
    min_tokens: int = 120,
) -> tuple[bool, str | None]:
    """Return (True, reason) if chunk is boilerplate/TOC/references/abbreviations/short."""
    if token_count is not None and token_count < min_tokens:
        return True, "too_short"

    body_text = strip_breadcrumb_header(text)
    if not body_text:
        return True, "empty"

    if token_count is None and len(body_text.split()) < int(min_tokens * 0.75):
        return True, "too_short"

    if section_path:
        if _TOC_SECTION_RE.search(section_path):
            return True, "toc_section"
        if _REF_SECTION_RE.search(section_path):
            return True, "references_section"
        if _ABBREV_SECTION_RE.search(section_path):
            return True, "abbreviations_section"
        if _BOILERPLATE_SECTION_RE.search(section_path):
            return True, "boilerplate_section"

    lines = [ln.strip() for ln in body_text.splitlines() if ln.strip()]
    if not lines:
        return True, "empty"

    # Table of contents detection via dot leaders / page numbers.
    toc_hits = sum(1 for ln in lines if _TOC_LINE_RE.search(ln))
    if len(lines) >= 4 and (toc_hits >= 3 and toc_hits / len(lines) >= 0.3):
        return True, "toc_lines"

    # Reference list detection.
    ref_hits = sum(1 for ln in lines if _REF_LINE_RE.match(ln))
    if len(lines) >= 3 and ref_hits / len(lines) >= 0.5:
        return True, "references_lines"

    # Abbreviation-only list detection (ignoring markdown table separator rows).
    content_lines = [ln for ln in lines if not re.match(r"^\|[\s\-:|]+\|$", ln)]
    if len(content_lines) >= 4:
        abbr_hits = sum(1 for ln in content_lines if _ABBREV_LINE_RE.match(ln))
        if abbr_hits / len(content_lines) >= 0.55:
            return True, "abbreviation_list"

    # Copyright / legal boilerplate detection.
    lowered = body_text.lower()
    copyright_hits = sum(1 for phrase in _COPYRIGHT_PHRASES if phrase in lowered)
    if copyright_hits >= 2:
        return True, "copyright_boilerplate"

    return False, None


def allocate_strata_quotas(
    available_counts: dict[str, int],
    target_n: int,
    weights: dict[str, float] | None = None,
) -> dict[str, int]:
    """Renormalize weights over available strata and allocate integer quotas <= available."""
    if target_n <= 0 or not available_counts:
        return {}

    base_weights = weights or DEFAULT_STRATA_WEIGHTS
    active = {k: v for k, v in available_counts.items() if v > 0 and base_weights.get(k, 0.0) > 0}
    if not active:
        return {}

    remaining_target = min(target_n, sum(active.values()))
    quotas = {k: 0 for k in active}

    # Iteratively distribute quota proportionally across unsaturated strata.
    while remaining_target > 0:
        unsaturated = {k: base_weights[k] for k in active if quotas[k] < active[k]}
        if not unsaturated:
            break
        weight_sum = sum(unsaturated.values())
        raw_alloc = {
            k: remaining_target * (w / weight_sum) for k, w in unsaturated.items()
        }
        added_this_round = 0
        remainders: list[tuple[float, str]] = []
        for k, val in raw_alloc.items():
            cap = active[k] - quotas[k]
            whole = min(cap, int(val))
            quotas[k] += whole
            added_this_round += whole
            if quotas[k] < active[k]:
                remainders.append((val - int(val), k))

        remaining_target -= added_this_round
        if remaining_target == 0:
            break

        # Distribute leftover units by largest fractional remainder.
        remainders.sort(key=lambda item: (-item[0], item[1]))
        progressed = False
        for _, k in remainders:
            if remaining_target == 0:
                break
            if quotas[k] < active[k]:
                quotas[k] += 1
                remaining_target -= 1
                progressed = True

        if not progressed:
            break

    return {k: v for k, v in quotas.items() if v > 0}


def _fetch_adjacent_hard_negatives(
    conn: sqlite3.Connection,
    doc_id: str,
    chunk_id: str,
    source_rowid: int,
    limit: int = 3,
) -> list[str]:
    """Fetch up to `limit` adjacent chunk_ids from the same doc_id."""
    rows = conn.execute(
        """
        SELECT chunk_id
        FROM chunks
        WHERE doc_id = ? AND chunk_id != ?
        ORDER BY ABS(rowid - ?) ASC, rowid ASC
        LIMIT ?
        """,
        (doc_id, chunk_id, source_rowid, limit),
    ).fetchall()
    return [str(r[0]) for r in rows]


def sample_chunks_from_db(
    db_or_conn: Path | str | sqlite3.Connection,
    *,
    n: int = 500,
    min_tokens: int = 120,
    seed: int = 42,
    weights: dict[str, float] | None = None,
    hard_negatives_per_chunk: int = 3,
) -> list[SampledChunk]:
    """Stream chunks from SQLite, filter low-info rows, and sample stratified candidates."""
    if n <= 0:
        return []

    owns_conn = not isinstance(db_or_conn, sqlite3.Connection)
    conn = db_or_conn if not owns_conn else sqlite3.connect(str(db_or_conn))
    prev_factory = conn.row_factory
    conn.row_factory = sqlite3.Row
    try:
        # Pass 1: stream row-by-row to compute informative counts per stratum in O(1) RAM.
        # Keep only lightweight rowid reservations per stratum via reservoir sampling?
        # Even simpler: first count per (body, release), OR single streaming pass with
        # per-stratum reservoir capped at `n` (never exceeding `n` rows in memory!).
        rng = random.Random(seed)
        reservoirs: dict[str, list[tuple[int, SampledChunk]]] = {}
        informative_counts: dict[str, int] = {}

        cursor = conn.execute(
            """
            SELECT rowid AS _rowid, chunk_id, body, doc_id, release, rel_path,
                   section_path, text, token_count
            FROM chunks
            WHERE token_count >= ?
            ORDER BY rowid ASC
            """,
            (min_tokens,),
        )
        for row in cursor:
            stratum = classify_stratum(
                row["body"], row["release"] or "", row["rel_path"] or ""
            )
            if stratum is None:
                continue

            is_low, _ = is_low_information_chunk(
                text=row["text"],
                section_path=row["section_path"] or "",
                token_count=int(row["token_count"]),
                min_tokens=min_tokens,
            )
            if is_low:
                continue

            count = informative_counts.get(stratum, 0) + 1
            informative_counts[stratum] = count
            bucket = reservoirs.setdefault(stratum, [])

            candidate = SampledChunk(
                chunk_id=str(row["chunk_id"]),
                body=str(row["body"]),
                doc_id=str(row["doc_id"]),
                release=str(row["release"] or ""),
                rel_path=str(row["rel_path"] or ""),
                section_path=str(row["section_path"] or ""),
                text=str(row["text"]),
                token_count=int(row["token_count"]),
                stratum=stratum,
            )
            entry = (int(row["_rowid"]), candidate)

            # Algorithm R reservoir capped at `n` per stratum -> bounded O(n) memory.
            if len(bucket) < n:
                bucket.append(entry)
            else:
                j = rng.randrange(count)
                if j < n:
                    bucket[j] = entry

        quotas = allocate_strata_quotas(informative_counts, target_n=n, weights=weights)
        if not quotas:
            return []

        selected: list[tuple[int, SampledChunk]] = []
        for stratum in sorted(quotas):
            quota = quotas[stratum]
            bucket = reservoirs.get(stratum, [])
            if len(bucket) > quota:
                chosen = rng.sample(bucket, quota)
            else:
                chosen = list(bucket)
            selected.extend(chosen)

        # Fetch adjacent hard-negatives for only the selected chunks.
        results: list[SampledChunk] = []
        for source_rowid, chunk in selected:
            if hard_negatives_per_chunk > 0:
                chunk.hard_negative_chunk_ids = _fetch_adjacent_hard_negatives(
                    conn,
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    source_rowid=source_rowid,
                    limit=hard_negatives_per_chunk,
                )
            results.append(chunk)

        rng.shuffle(results)
        return results
    finally:
        conn.row_factory = prev_factory
        if owns_conn:
            conn.close()


def write_sampled_chunks(chunks: Sequence[SampledChunk], out_path: Path) -> None:
    """Write sampled chunks to JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the stratified chunk sampler."""
    parser = argparse.ArgumentParser(
        description="Sample stratified high-information chunks from SQLite."
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--min-tokens", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    sampled = sample_chunks_from_db(
        args.db_path,
        n=args.n,
        min_tokens=args.min_tokens,
        seed=args.seed,
    )
    write_sampled_chunks(sampled, args.out_path)
    logger.info("Sampled %d chunks into %s", len(sampled), args.out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
