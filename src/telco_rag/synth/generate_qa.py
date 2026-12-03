"""Async OpenAI-compatible single-chunk MC/TF question generator with checkpoint resume."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Any, Literal, Sequence

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

from telco_rag.synth.sampler import SampledChunk

logger = logging.getLogger(__name__)

DEFAULT_IN_PATH = Path("data/processed/sampled_chunks.jsonl")
DEFAULT_OUT_PATH = Path("data/processed/val_candidates.jsonl")

SYSTEM_PROMPT = """You are a senior telecom standards engineer creating strict closed-domain retrieval evaluation questions.
Generate ONE technical question answerable STRICTLY and EXCLUSIVELY from the provided source chunk.

Rules:
1. The question MUST test exact parameter names, thresholds, timer values, protocol states, interface rules, error codes, or clause conditions present in the chunk.
2. NEVER write generic trivia, vague definitions, or questions about the document title/number.
3. Copy `evidence_quote` VERBATIM from the source chunk as an exact contiguous substring proving the answer.
4. Return ONLY valid JSON with keys: question, options, answer, evidence_quote.
"""


class ValidationCandidate(BaseModel):
    """Strict schema for a generated grounded MC/TF validation item."""

    ID: str
    question_type: Literal["MCQ", "TF"]
    question: str = Field(min_length=10)
    options: dict[str, str] | None = None
    answer: str
    evidence_quote: str = Field(min_length=10)
    gold_chunk_id: str
    body: str
    doc_id: str
    hard_negative_chunk_ids: list[str] = Field(default_factory=list)

    @field_validator("question", "evidence_quote", "answer")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def _validate_question_type_and_answer(self) -> "ValidationCandidate":
        if self.question_type == "MCQ":
            if not isinstance(self.options, dict):
                raise ValueError("MCQ items must include an options dict.")
            valid_4 = {"A", "B", "C", "D"}
            valid_5 = {"A", "B", "C", "D", "E"}
            keys = set(self.options.keys())
            if keys not in (valid_4, valid_5):
                raise ValueError(
                    f"MCQ options keys must be A-D or A-E; got {sorted(keys)}"
                )
            for k, v in self.options.items():
                if not isinstance(v, str) or not v.strip():
                    raise ValueError(f"MCQ option '{k}' must be a non-empty string.")
            ans = self.answer.strip().upper()
            if ans not in keys:
                raise ValueError(
                    f"MCQ answer '{self.answer}' must be one of {sorted(keys)}."
                )
            self.answer = ans
        else:
            if self.options is not None:
                raise ValueError("TF items must have options=null.")
            ans = self.answer.strip().upper()
            if ans not in {"TRUE", "FALSE"}:
                raise ValueError(
                    f"TF answer '{self.answer}' must be 'TRUE' or 'FALSE'."
                )
            self.answer = ans
        return self


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def evidence_matches_chunk(
    evidence_quote: str,
    source_text: str,
    *,
    min_chars: int = 10,
    min_similarity: float = 0.85,
) -> bool:
    """Verify evidence_quote is an exact or high-similarity fuzzy substring of source_text."""
    norm_quote = _normalize_ws(evidence_quote)
    norm_source = _normalize_ws(source_text)
    if len(norm_quote) < min_chars or not norm_source:
        return False

    if norm_quote in norm_source or norm_quote.casefold() in norm_source.casefold():
        return True

    # Sliding-window fuzzy match sized to the quote length.
    q_len = len(norm_quote)
    s_len = len(norm_source)
    if s_len <= q_len:
        ratio = difflib.SequenceMatcher(
            None, norm_quote.casefold(), norm_source.casefold()
        ).ratio()
        return ratio >= min_similarity

    step = max(1, q_len // 6)
    window_pad = max(12, int(q_len * 0.2))
    q_lower = norm_quote.casefold()
    s_lower = norm_source.casefold()

    best_ratio = 0.0
    for start in range(0, s_len - q_len + 1, step):
        end = min(s_len, start + q_len + window_pad)
        lo = max(0, start - window_pad // 2)
        candidate = s_lower[lo:end]
        ratio = difflib.SequenceMatcher(None, q_lower, candidate).ratio()
        if ratio >= min_similarity:
            return True
        if ratio > best_ratio:
            best_ratio = ratio

    return best_ratio >= min_similarity


def validate_candidate_against_chunk(
    raw_payload: dict[str, Any],
    *,
    item_id: str,
    question_type: Literal["MCQ", "TF"],
    chunk: SampledChunk,
    min_similarity: float = 0.85,
) -> ValidationCandidate:
    """Validate schema and verify evidence_quote against the source chunk."""
    options = raw_payload.get("options")
    if question_type == "TF":
        # Normalize explicit empty dict/list only if absent; reject non-null options?
        # Wait: prompt enforces options=null for TF; keep explicit value unless omitted.
        if "options" not in raw_payload:
            options = None

    candidate = ValidationCandidate(
        ID=item_id,
        question_type=question_type,
        question=str(raw_payload.get("question", "")),
        options=options,
        answer=str(raw_payload.get("answer", "")),
        evidence_quote=str(raw_payload.get("evidence_quote", "")),
        gold_chunk_id=chunk.chunk_id,
        body=chunk.body,
        doc_id=chunk.doc_id,
        hard_negative_chunk_ids=list(chunk.hard_negative_chunk_ids),
    )

    if not evidence_matches_chunk(
        candidate.evidence_quote,
        chunk.text,
        min_similarity=min_similarity,
    ):
        raise ValueError(
            "evidence_quote does not match or fuzzy-match the source chunk."
        )

    return candidate


def _extract_json_payload(content: str) -> dict[str, Any]:
    """Parse JSON object from chat completion content, stripping optional code fences."""
    cleaned = content.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM output JSON root must be an object.")
    return parsed


def _build_user_prompt(chunk: SampledChunk, question_type: Literal["MCQ", "TF"]) -> str:
    if question_type == "MCQ":
        format_spec = (
            'Generate a 4- or 5-option multiple-choice question (`options`: {"A": ..., "B": ..., "C": ..., "D": ..., "E": ...}) '
            'with plausible technical distractors and `answer` equal to one of the option keys ("A"-"E").'
        )
    else:
        format_spec = (
            'Generate a True/False technical statement or question with `options`: null '
            'and `answer` equal to strictly "TRUE" or "FALSE".'
        )

    return (
        f"Question Type: {question_type}\n"
        f"{format_spec}\n\n"
        f"Metadata: body={chunk.body}, doc_id={chunk.doc_id}, section={chunk.section_path}\n"
        f"Source Chunk:\n\"\"\"\n{chunk.text}\n\"\"\""
    )


def assign_question_type(index: int) -> Literal["MCQ", "TF"]:
    """Assign 75% MCQ and 25% TF deterministically across sample indices."""
    return "TF" if (index % 4 == 3) else "MCQ"


def load_sampled_chunks(path: Path) -> list[SampledChunk]:
    """Load SampledChunk items from JSONL."""
    items: list[SampledChunk] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            items.append(SampledChunk.model_validate_json(stripped))
    return items


def load_checkpoint(out_path: Path) -> tuple[set[str], int]:
    """Read existing output JSONL to collect completed chunk IDs and next ID index."""
    if not out_path.exists():
        return set(), 1

    completed_chunk_ids: set[str] = set()
    max_num = 0
    with out_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt checkpoint line %d in %s", line_no, out_path)
                continue
            chunk_id = row.get("gold_chunk_id")
            if isinstance(chunk_id, str) and chunk_id:
                completed_chunk_ids.add(chunk_id)
            item_id = str(row.get("ID", ""))
            m = re.search(r"(\d+)$", item_id)
            if m:
                max_num = max(max_num, int(m.group(1)))

    return completed_chunk_ids, max_num + 1


async def _post_chat_completion_with_retries(
    client: httpx.AsyncClient,
    *,
    endpoint: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_retries: int = 4,
    base_backoff: float = 1.0,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        delay = max(0.0, float(retry_after))
                    except ValueError:
                        delay = base_backoff * (2**attempt)
                else:
                    delay = base_backoff * (2**attempt) + random.uniform(0.0, 0.25)
                if attempt == max_retries:
                    resp.raise_for_status()
                await asyncio.sleep(delay)
                continue

            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return _extract_json_payload(content)
        except (httpx.RequestError, json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            delay = base_backoff * (2**attempt) + random.uniform(0.0, 0.25)
            await asyncio.sleep(delay)
        except httpx.HTTPStatusError as exc:
            # Non-retryable 4xx status.
            raise RuntimeError(
                f"LLM HTTP error {exc.response.status_code}: {exc.response.text}"
            ) from exc

    raise RuntimeError(f"Failed chat completion after {max_retries + 1} attempts: {last_exc}")


async def generate_qa_candidates(
    chunks: Sequence[SampledChunk],
    out_path: Path,
    *,
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int = 4,
    max_retries: int = 4,
    base_backoff: float = 0.5,
    timeout_seconds: float = 60.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[ValidationCandidate]:
    """Generate validated MC/TF items asynchronously with resume-from-checkpoint JSONL."""
    completed_ids, next_num = load_checkpoint(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    pending: list[tuple[int, SampledChunk]] = []
    for idx, chunk in enumerate(chunks):
        if chunk.chunk_id not in completed_ids:
            pending.append((idx, chunk))

    if not pending:
        logger.info("All %d chunks already present in %s.", len(chunks), out_path)
        return []

    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    id_counter = next_num
    created: list[ValidationCandidate] = []

    client_kwargs: dict[str, Any] = {"timeout": timeout_seconds}
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:

        async def _process_one(idx: int, chunk: SampledChunk) -> None:
            nonlocal id_counter
            qtype = assign_question_type(idx)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(chunk, qtype)},
            ]
            async with sem:
                try:
                    raw = await _post_chat_completion_with_retries(
                        client,
                        endpoint=endpoint,
                        api_key=api_key,
                        model=model,
                        messages=messages,
                        max_retries=max_retries,
                        base_backoff=base_backoff,
                    )
                except Exception as exc:
                    logger.warning("Skipping chunk %s due to request failure: %s", chunk.chunk_id, exc)
                    return

            async with write_lock:
                item_id = f"VAL_{id_counter:04d}"
                try:
                    candidate = validate_candidate_against_chunk(
                        raw,
                        item_id=item_id,
                        question_type=qtype,
                        chunk=chunk,
                    )
                except ValueError as exc:
                    logger.warning("Rejected generated item for %s: %s", chunk.chunk_id, exc)
                    return

                id_counter += 1
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(candidate.model_dump_json() + "\n")
                    fh.flush()
                created.append(candidate)

        await asyncio.gather(*(_process_one(idx, chunk) for idx, chunk in pending))

    return created


def resolve_llm_config(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str, str]:
    """Load OpenAI-compatible endpoint settings from args or .env environment."""
    load_dotenv()
    resolved_url = base_url or os.getenv("LLM_BASE_URL", "")
    resolved_key = api_key or os.getenv("LLM_API_KEY", "")
    resolved_model = model or os.getenv("LLM_MODEL", "")
    missing = [
        name
        for name, val in (
            ("LLM_BASE_URL", resolved_url),
            ("LLM_API_KEY", resolved_key),
            ("LLM_MODEL", resolved_model),
        )
        if not val
    ]
    if missing:
        raise ValueError(f"Missing required LLM configuration: {', '.join(missing)}")
    return resolved_url, resolved_key, resolved_model


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for MC/TF question generation."""
    parser = argparse.ArgumentParser(
        description="Generate grounded MC/TF validation questions from sampled chunks."
    )
    parser.add_argument("--in-path", type=Path, default=DEFAULT_IN_PATH)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    base_url, api_key, model = resolve_llm_config(
        base_url=args.base_url, api_key=args.api_key, model=args.model
    )
    chunks = load_sampled_chunks(args.in_path)
    created = asyncio.run(
        generate_qa_candidates(
            chunks,
            args.out_path,
            base_url=base_url,
            api_key=api_key,
            model=model,
            concurrency=args.concurrency,
            max_retries=args.max_retries,
        )
    )
    logger.info("Generated %d new validation candidates into %s", len(created), args.out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
