"""Two-stage reranker + structure-preserving sentence & table-row context pruner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import tiktoken

from telco_rag.eval.validator import ENCODING_NAME

DEFAULT_TOP_CHUNKS = 3
DEFAULT_MAX_CONTEXT_TOKENS = 320

_BREADCRUMB_RE = re.compile(r"^\s*(\[[^\]]+\|[^\]]+\])\s*\n?", re.MULTILINE)
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")

# Abbreviations that end with a period but should not trigger sentence splits.
_ABBREV_DOT_RE = re.compile(
    r"\b(?:e\.g|i\.e|etc|vs|fig|figs|tab|sec|secs|ref|refs|no|nos|approx|min|max|resp|art|cl)\.$",
    re.IGNORECASE,
)


class RerankerLike(Protocol):
    """Minimal protocol satisfied by OTelReranker and test doubles."""

    def score_pairs(
        self, pairs: Sequence[tuple[str, str]], *, batch_size: int | None = None
    ) -> list[float]: ...


@dataclass(frozen=True)
class MicroSpan:
    """Atomic sentence or header-attached table-row span extracted from a chunk."""

    chunk_id: str
    chunk_rank: int
    span_index: int
    breadcrumb: str
    kind: str  # "prose" or "table_row"
    text: str
    table_id: int | None = None
    table_header: str | None = None
    row_text: str | None = None


def _count_tokens(text: str, enc: tiktoken.Encoding) -> int:
    return len(enc.encode(text, disallowed_special=()))


def extract_breadcrumb_and_body(
    chunk_text: str,
    *,
    body: str = "",
    doc_id: str = "",
    release: str = "",
    section_path: str = "",
) -> tuple[str, str]:
    """Extract leading `[body doc_id | section_path]` header and remaining body text."""
    stripped = chunk_text.lstrip()
    if stripped.startswith("["):
        first_line, sep, rest = stripped.partition("\n")
        if first_line.endswith("]") and "|" in first_line:
            return first_line.strip(), rest.strip()
        if not sep and first_line.endswith("]") and "|" in first_line:
            return first_line.strip(), ""

    prefix_parts = [p for p in (body, release, doc_id) if p]
    left = " ".join(prefix_parts) if prefix_parts else "Document"
    sec = section_path or "Section"
    return f"[{left} | {sec}]", stripped.strip()


def split_sentences_telecom(paragraph: str) -> list[str]:
    """Split prose into sentences without breaking clause numbers, IEs, or timer values."""
    cleaned = re.sub(r"\s+", " ", paragraph).strip()
    if not cleaned:
        return []

    sentences: list[str] = []
    start = 0
    n = len(cleaned)
    i = 0

    while i < n:
        ch = cleaned[i]
        if ch in ".!?":
            # Only consider boundary if followed by whitespace.
            if i + 1 < n and cleaned[i + 1].isspace():
                # Never split inside numbers/clauses like 5.3.5.1 or 0.5 ms (no space after dot),
                # and protect common abbreviations ending in '.'.
                token_before = cleaned[start : i + 1].rsplit(" ", 1)[-1]
                if ch == "." and _ABBREV_DOT_RE.search(token_before):
                    i += 1
                    continue

                # Find next non-whitespace character.
                j = i + 1
                while j < n and cleaned[j].isspace():
                    j += 1
                if j < n:
                    next_ch = cleaned[j]
                    # Split if next sentence starts with uppercase, digit/clause, quote, or bracket.
                    if next_ch.isupper() or next_ch.isdigit() or next_ch in '(["\'`':
                        sent = cleaned[start : i + 1].strip()
                        if sent:
                            sentences.append(sent)
                        start = j
                        i = j
                        continue
        i += 1

    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def decompose_chunk_to_micro_spans(
    chunk_text: str,
    *,
    chunk_id: str,
    chunk_rank: int,
    body: str = "",
    doc_id: str = "",
    release: str = "",
    section_path: str = "",
) -> list[MicroSpan]:
    """Decompose a chunk into atomic sentence spans and header-attached table-row spans."""
    breadcrumb, body_text = extract_breadcrumb_and_body(
        chunk_text,
        body=body,
        doc_id=doc_id,
        release=release,
        section_path=section_path,
    )
    if not body_text:
        return []

    lines = body_text.splitlines()
    spans: list[MicroSpan] = []
    span_idx = 0
    table_counter = 0
    prose_buf: list[str] = []

    def _flush_prose() -> None:
        nonlocal span_idx
        if not prose_buf:
            return
        # Split on blank lines into paragraphs first, then sentences.
        para_lines: list[str] = []
        for ln in prose_buf:
            if not ln.strip():
                if para_lines:
                    for sent in split_sentences_telecom(" ".join(para_lines)):
                        spans.append(
                            MicroSpan(
                                chunk_id=chunk_id,
                                chunk_rank=chunk_rank,
                                span_index=span_idx,
                                breadcrumb=breadcrumb,
                                kind="prose",
                                text=sent,
                            )
                        )
                        span_idx += 1
                    para_lines = []
            else:
                para_lines.append(ln.strip())
        if para_lines:
            for sent in split_sentences_telecom(" ".join(para_lines)):
                spans.append(
                    MicroSpan(
                        chunk_id=chunk_id,
                        chunk_rank=chunk_rank,
                        span_index=span_idx,
                        breadcrumb=breadcrumb,
                        kind="prose",
                        text=sent,
                    )
                )
                span_idx += 1
        prose_buf.clear()

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if i + 1 < n and _TABLE_ROW_RE.match(ln) and _TABLE_SEP_RE.match(lines[i + 1]):
            _flush_prose()
            table_header = f"{ln.strip()}\n{lines[i + 1].strip()}"
            table_id = table_counter
            table_counter += 1
            i += 2
            has_data_rows = False
            while i < n and _TABLE_ROW_RE.match(lines[i]):
                row_str = lines[i].strip()
                has_data_rows = True
                spans.append(
                    MicroSpan(
                        chunk_id=chunk_id,
                        chunk_rank=chunk_rank,
                        span_index=span_idx,
                        breadcrumb=breadcrumb,
                        kind="table_row",
                        text=f"{table_header}\n{row_str}",
                        table_id=table_id,
                        table_header=table_header,
                        row_text=row_str,
                    )
                )
                span_idx += 1
                i += 1
            if not has_data_rows:
                spans.append(
                    MicroSpan(
                        chunk_id=chunk_id,
                        chunk_rank=chunk_rank,
                        span_index=span_idx,
                        breadcrumb=breadcrumb,
                        kind="table_row",
                        text=table_header,
                        table_id=table_id,
                        table_header=table_header,
                        row_text="",
                    )
                )
                span_idx += 1
        else:
            prose_buf.append(ln)
            i += 1

    _flush_prose()
    return spans


def render_grouped_context(selected_spans: Sequence[MicroSpan]) -> str:
    """Sort selected spans by `(chunk_rank, span_index)` and group shared breadcrumbs."""
    if not selected_spans:
        return ""

    ordered = sorted(selected_spans, key=lambda s: (s.chunk_rank, s.span_index))
    groups: list[str] = []
    cur_breadcrumb: str | None = None
    cur_lines: list[str] = []
    last_table_key: tuple[int, int] | None = None

    for span in ordered:
        if span.breadcrumb != cur_breadcrumb:
            if cur_breadcrumb is not None and cur_lines:
                groups.append(f"{cur_breadcrumb}\n" + "\n".join(cur_lines))
            cur_breadcrumb = span.breadcrumb
            cur_lines = []
            last_table_key = None

        if (
            span.kind == "table_row"
            and span.table_id is not None
            and span.row_text is not None
        ):
            tkey = (span.chunk_rank, span.table_id)
            if last_table_key == tkey and span.row_text:
                cur_lines.append(span.row_text)
            else:
                cur_lines.append(span.text)
                last_table_key = tkey
        else:
            cur_lines.append(span.text)
            last_table_key = None

    if cur_breadcrumb is not None and cur_lines:
        groups.append(f"{cur_breadcrumb}\n" + "\n".join(cur_lines))

    return "\n\n".join(groups)


def _get_field(obj: Any, key: str, default: Any = "") -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class ContextPruner:
    """Two-stage OTel-Reranker + structure-preserving micro-span pruner."""

    def __init__(
        self,
        reranker: RerankerLike,
        *,
        top_chunks: int = DEFAULT_TOP_CHUNKS,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    ) -> None:
        self.reranker = reranker
        self.top_chunks = max(1, top_chunks)
        self.max_context_tokens = max(1, max_context_tokens)
        self._enc = tiktoken.get_encoding(ENCODING_NAME)

    def prune(
        self,
        question: str,
        candidates: Sequence[Any],
    ) -> tuple[str, dict[str, Any]]:
        """Run Stage 1 chunk rerank, Stage 2 decomposition, and Stage 3 budgeted packing."""
        if not candidates:
            return "", {
                "top_chunk_ids": [],
                "stage1_scores": {},
                "num_candidate_chunks": 0,
                "num_micro_spans": 0,
                "selected_span_count": 0,
                "selected_chunk_ids": [],
                "context_tokens": 0,
                "max_context_tokens": self.max_context_tokens,
                "selected_spans": [],
            }

        # Stage 1: Chunk Rerank across all candidate chunks -> keep top_chunks.
        chunk_pairs = [(question, str(_get_field(c, "text", ""))) for c in candidates]
        chunk_scores = self.reranker.score_pairs(chunk_pairs)
        ranked_chunks = sorted(
            zip(candidates, chunk_scores),
            key=lambda item: (-item[1], str(_get_field(item[0], "chunk_id", ""))),
        )[: self.top_chunks]

        top_chunk_ids = [str(_get_field(c, "chunk_id", "")) for c, _ in ranked_chunks]
        stage1_scores = {
            str(_get_field(c, "chunk_id", "")): float(score)
            for c, score in ranked_chunks
        }

        # Stage 2: Micro-Span Decomposition across top-K chunks.
        all_spans: list[MicroSpan] = []
        for chunk_rank, (chunk_obj, _) in enumerate(ranked_chunks):
            all_spans.extend(
                decompose_chunk_to_micro_spans(
                    str(_get_field(chunk_obj, "text", "")),
                    chunk_id=str(_get_field(chunk_obj, "chunk_id", "")),
                    chunk_rank=chunk_rank,
                    body=str(_get_field(chunk_obj, "body", "")),
                    doc_id=str(_get_field(chunk_obj, "doc_id", "")),
                    release=str(_get_field(chunk_obj, "release", "")),
                    section_path=str(_get_field(chunk_obj, "section_path", "")),
                )
            )

        if not all_spans:
            return "", {
                "top_chunk_ids": top_chunk_ids,
                "stage1_scores": stage1_scores,
                "num_candidate_chunks": len(candidates),
                "num_micro_spans": 0,
                "selected_span_count": 0,
                "selected_chunk_ids": [],
                "context_tokens": 0,
                "max_context_tokens": self.max_context_tokens,
                "selected_spans": [],
            }

        # Stage 3: Micro-Span Rerank & Budgeted Packing.
        span_pairs = [(question, f"{sp.breadcrumb} {sp.text}") for sp in all_spans]
        span_scores = self.reranker.score_pairs(span_pairs)

        scored_spans = sorted(
            zip(all_spans, span_scores),
            key=lambda item: (-item[1], item[0].chunk_rank, item[0].span_index),
        )

        selected: list[tuple[MicroSpan, float]] = []
        for span, score in scored_spans:
            trial = [sp for sp, _ in selected] + [span]
            rendered_trial = render_grouped_context(trial)
            tok_len = _count_tokens(rendered_trial, self._enc)
            if not selected or tok_len <= self.max_context_tokens:
                selected.append((span, float(score)))
            else:
                continue

        # Sort back into original (chunk_rank, span_index) document order.
        selected_ordered = sorted(
            selected,
            key=lambda item: (item[0].chunk_rank, item[0].span_index),
        )
        pruned_context = render_grouped_context([sp for sp, _ in selected_ordered])
        context_tokens = _count_tokens(pruned_context, self._enc)

        selected_chunk_ids = list(
            dict.fromkeys(sp.chunk_id for sp, _ in selected_ordered)
        )
        metadata = {
            "top_chunk_ids": top_chunk_ids,
            "stage1_scores": stage1_scores,
            "num_candidate_chunks": len(candidates),
            "num_micro_spans": len(all_spans),
            "selected_span_count": len(selected_ordered),
            "selected_chunk_ids": selected_chunk_ids,
            "context_tokens": context_tokens,
            "max_context_tokens": self.max_context_tokens,
            "selected_spans": [
                {
                    "chunk_id": sp.chunk_id,
                    "chunk_rank": sp.chunk_rank,
                    "span_index": sp.span_index,
                    "kind": sp.kind,
                    "score": sc,
                }
                for sp, sc in selected_ordered
            ],
        }
        return pruned_context, metadata
