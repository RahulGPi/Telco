"""Selective multi-standard corpus downloader for the GSMA Hugging Face collection."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from huggingface_hub import snapshot_download
from pydantic import BaseModel

logger = logging.getLogger(__name__)

SUPPORTED_REPOS: tuple[str, ...] = (
    "GSMA/3GPP",
    "GSMA/etsi",
    "GSMA/itu",
    "GSMA/oran",
    "GSMA/gsma",
    "GSMA/tmforum",
    "GSMA/camara",
)

DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    "original/**",
    "*.jpg",
    "*.png",
    "*.jpeg",
    "*.gif",
    "*.svg",
)

DEFAULT_SUMMARY_PATH = Path("configs/corpus_manifest_summary.json")
DEFAULT_OUT_DIR = Path("data/raw")


class RepoDownloadSummary(BaseModel):
    """Summary metrics recorded for a downloaded or dry-run repository."""

    repo_id: str
    local_dir: str
    file_count: int
    raw_md_count: int
    total_bytes: int
    total_mb: float
    allow_patterns: list[str]
    ignore_patterns: list[str]
    dry_run: bool


def get_allow_patterns(repo_id: str, include_all_3gpp_releases: bool = False) -> list[str]:
    """Return allow_patterns for a GSMA collection repository."""
    if repo_id == "GSMA/3GPP" and not include_all_3gpp_releases:
        return ["marked/Rel-19/**/raw.md", "manifest.jsonl", "STATUS.md"]
    return ["marked/**/raw.md", "manifest.jsonl", "STATUS.md"]


def get_ignore_patterns() -> list[str]:
    """Return ignore_patterns excluding original docs and all image assets."""
    return list(DEFAULT_IGNORE_PATTERNS)


def resolve_repos(repos: Sequence[str] | None) -> list[str]:
    """Expand comma-separated repo arguments and validate against SUPPORTED_REPOS."""
    if not repos:
        return list(SUPPORTED_REPOS)

    parsed: list[str] = []
    seen: set[str] = set()
    for item in repos:
        for part in item.split(","):
            repo = part.strip()
            if not repo:
                continue
            if repo not in SUPPORTED_REPOS:
                supported = ", ".join(SUPPORTED_REPOS)
                raise ValueError(f"Unsupported repo '{repo}'. Expected one of: {supported}")
            if repo not in seen:
                seen.add(repo)
                parsed.append(repo)

    if not parsed:
        raise ValueError("No valid repositories specified.")
    return parsed


def _scan_local_files(repo_dir: Path) -> tuple[int, int, int]:
    """Count downloaded files, raw.md files, and total bytes excluding HF metadata."""
    if not repo_dir.exists():
        return 0, 0, 0

    file_count = 0
    raw_md_count = 0
    total_bytes = 0
    for path in repo_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_dir).parts
        if ".cache" in rel_parts or ".huggingface" in rel_parts:
            continue
        file_count += 1
        if path.name == "raw.md":
            raw_md_count += 1
        total_bytes += path.stat().st_size
    return file_count, raw_md_count, total_bytes


def _summarize_dry_run(infos: Sequence[Any]) -> tuple[int, int, int]:
    """Compute file count, raw.md count, and total bytes from DryRunFileInfo items."""
    file_count = len(infos)
    raw_md_count = sum(1 for info in infos if Path(info.filename).name == "raw.md")
    total_bytes = sum(int(getattr(info, "file_size", 0) or 0) for info in infos)
    return file_count, raw_md_count, total_bytes


def download_repo(
    repo_id: str,
    out_dir: Path,
    *,
    include_all_3gpp_releases: bool = False,
    dry_run: bool = False,
    max_files: int | None = None,
    snapshot_fn: Callable[..., Any] | None = None,
) -> RepoDownloadSummary:
    """Download (or dry-run) a single GSMA repository with selective patterns."""
    fn = snapshot_fn or snapshot_download
    if max_files is not None and max_files < 0:
        raise ValueError("--max-files must be non-negative.")

    allow_patterns = get_allow_patterns(
        repo_id, include_all_3gpp_releases=include_all_3gpp_releases
    )
    ignore_patterns = get_ignore_patterns()
    repo_dir = out_dir / repo_id

    if max_files == 0:
        return RepoDownloadSummary(
            repo_id=repo_id,
            local_dir=str(repo_dir),
            file_count=0,
            raw_md_count=0,
            total_bytes=0,
            total_mb=0.0,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            dry_run=dry_run,
        )

    effective_allow = allow_patterns
    if max_files is not None:
        dry_infos = list(
            fn(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(repo_dir),
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                dry_run=True,
            )
        )
        limited_infos = dry_infos[:max_files]
        if dry_run:
            file_count, raw_md_count, total_bytes = _summarize_dry_run(limited_infos)
            return RepoDownloadSummary(
                repo_id=repo_id,
                local_dir=str(repo_dir),
                file_count=file_count,
                raw_md_count=raw_md_count,
                total_bytes=total_bytes,
                total_mb=round(total_bytes / (1024 * 1024), 4),
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                dry_run=True,
            )
        effective_allow = [info.filename for info in limited_infos]
        if not effective_allow:
            return RepoDownloadSummary(
                repo_id=repo_id,
                local_dir=str(repo_dir),
                file_count=0,
                raw_md_count=0,
                total_bytes=0,
                total_mb=0.0,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                dry_run=False,
            )

    if dry_run:
        dry_infos = list(
            fn(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(repo_dir),
                allow_patterns=effective_allow,
                ignore_patterns=ignore_patterns,
                dry_run=True,
            )
        )
        file_count, raw_md_count, total_bytes = _summarize_dry_run(dry_infos)
    else:
        repo_dir.mkdir(parents=True, exist_ok=True)
        fn(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(repo_dir),
            allow_patterns=effective_allow,
            ignore_patterns=ignore_patterns,
            dry_run=False,
        )
        file_count, raw_md_count, total_bytes = _scan_local_files(repo_dir)

    return RepoDownloadSummary(
        repo_id=repo_id,
        local_dir=str(repo_dir),
        file_count=file_count,
        raw_md_count=raw_md_count,
        total_bytes=total_bytes,
        total_mb=round(total_bytes / (1024 * 1024), 4),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        dry_run=dry_run,
    )


def write_manifest_summary(
    summaries: Sequence[RepoDownloadSummary],
    summary_path: Path,
) -> dict[str, Any]:
    """Merge per-repo download stats into configs/corpus_manifest_summary.json."""
    existing_repos: dict[str, Any] = {}
    if summary_path.exists():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("repos"), dict):
                existing_repos = dict(loaded["repos"])
        except (json.JSONDecodeError, OSError):
            existing_repos = {}

    for item in summaries:
        existing_repos[item.repo_id] = item.model_dump()

    total_files = sum(int(v.get("file_count", 0)) for v in existing_repos.values())
    total_raw_md = sum(int(v.get("raw_md_count", 0)) for v in existing_repos.values())
    total_bytes = sum(int(v.get("total_bytes", 0)) for v in existing_repos.values())

    payload: dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "repos": existing_repos,
        "totals": {
            "repo_count": len(existing_repos),
            "file_count": total_files,
            "raw_md_count": total_raw_md,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 4),
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def download_repos(
    repos: Sequence[str] | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    include_all_3gpp_releases: bool = False,
    dry_run: bool = False,
    max_files: int | None = None,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    snapshot_fn: Callable[..., Any] | None = None,
) -> list[RepoDownloadSummary]:
    """Download multiple GSMA repositories and write the manifest summary JSON."""
    selected_repos = resolve_repos(repos)
    summaries: list[RepoDownloadSummary] = []

    for repo_id in selected_repos:
        logger.info("Processing %s (dry_run=%s)...", repo_id, dry_run)
        summary = download_repo(
            repo_id=repo_id,
            out_dir=out_dir,
            include_all_3gpp_releases=include_all_3gpp_releases,
            dry_run=dry_run,
            max_files=max_files,
            snapshot_fn=snapshot_fn,
        )
        summaries.append(summary)
        logger.info(
            "%s: %d files (%d raw.md), %.2f MB",
            repo_id,
            summary.file_count,
            summary.raw_md_count,
            summary.total_mb,
        )

    write_manifest_summary(summaries, summary_path)
    return summaries


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the GSMA corpus downloader."""
    parser = argparse.ArgumentParser(
        description="Selective downloader for GSMA telecom-standards-corpus raw.md files."
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=list(SUPPORTED_REPOS),
        help="Repository IDs to download (default: all 7 GSMA repos).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output base directory (default: data/raw).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect matching files and sizes without downloading content.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional cap on the number of files to fetch per repo.",
    )
    parser.add_argument(
        "--include-all-3gpp-releases",
        action="store_true",
        default=False,
        help="Include all 3GPP releases instead of only Rel-19 (default: False).",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Path to write manifest summary JSON (default: configs/corpus_manifest_summary.json).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    summaries = download_repos(
        repos=args.repos,
        out_dir=args.out_dir,
        include_all_3gpp_releases=args.include_all_3gpp_releases,
        dry_run=args.dry_run,
        max_files=args.max_files,
        summary_path=args.summary_path,
    )
    print(json.dumps([s.model_dump() for s in summaries], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
