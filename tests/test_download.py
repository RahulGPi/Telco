from __future__ import annotations

import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from telco_rag.corpus import download as dl


def test_supported_repos_cover_all_seven_gsma_datasets() -> None:
    expected = {
        "GSMA/3GPP",
        "GSMA/etsi",
        "GSMA/itu",
        "GSMA/oran",
        "GSMA/gsma",
        "GSMA/tmforum",
        "GSMA/camara",
    }
    assert set(dl.SUPPORTED_REPOS) == expected


def test_resolve_repos_rejects_unknown_repo() -> None:
    with pytest.raises(ValueError, match="Unsupported repo"):
        dl.resolve_repos(["GSMA/unknown"])


def test_allow_and_ignore_patterns_per_repo() -> None:
    assert dl.get_allow_patterns("GSMA/3GPP") == [
        "marked/Rel-19/**/raw.md",
        "manifest.jsonl",
        "STATUS.md",
    ]
    assert dl.get_allow_patterns("GSMA/3GPP", include_all_3gpp_releases=True) == [
        "marked/**/raw.md",
        "manifest.jsonl",
        "STATUS.md",
    ]
    for repo in (
        "GSMA/etsi",
        "GSMA/itu",
        "GSMA/oran",
        "GSMA/gsma",
        "GSMA/tmforum",
        "GSMA/camara",
    ):
        assert dl.get_allow_patterns(repo) == [
            "marked/**/raw.md",
            "manifest.jsonl",
            "STATUS.md",
        ]

    ignore = dl.get_ignore_patterns()
    for pat in ("original/**", "*.jpg", "*.png", "*.jpeg", "*.gif", "*.svg"):
        assert pat in ignore


def test_download_repos_mocked_verifies_patterns_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    def fake_snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        local_dir = Path(str(kwargs["local_dir"]))
        (local_dir / "marked" / "Rel-19" / "38331").mkdir(parents=True, exist_ok=True)
        (local_dir / "marked" / "Rel-19" / "38331" / "raw.md").write_text(
            "# 38331\n", encoding="utf-8"
        )
        (local_dir / "STATUS.md").write_text("ok\n", encoding="utf-8")
        # Simulate HF local_dir cache metadata that should be excluded from counts.
        (local_dir / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
        (local_dir / ".cache" / "huggingface" / "meta.lock").write_text(
            "x" * 500, encoding="utf-8"
        )
        return str(local_dir)

    monkeypatch.setattr(dl, "snapshot_download", fake_snapshot_download)

    summary_path = tmp_path / "corpus_manifest_summary.json"
    out_dir = tmp_path / "raw"
    exit_code = dl.main(
        [
            "--repos",
            "GSMA/3GPP",
            "GSMA/camara",
            "--out-dir",
            str(out_dir),
            "--summary-path",
            str(summary_path),
        ]
    )
    assert exit_code == 0
    assert len(calls) == 2

    assert calls[0]["repo_id"] == "GSMA/3GPP"
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["allow_patterns"] == [
        "marked/Rel-19/**/raw.md",
        "manifest.jsonl",
        "STATUS.md",
    ]
    assert calls[0]["ignore_patterns"] == list(dl.DEFAULT_IGNORE_PATTERNS)
    assert calls[0]["dry_run"] is False

    assert calls[1]["repo_id"] == "GSMA/camara"
    assert calls[1]["allow_patterns"] == ["marked/**/raw.md", "manifest.jsonl", "STATUS.md"]
    assert calls[1]["ignore_patterns"] == list(dl.DEFAULT_IGNORE_PATTERNS)

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["totals"]["repo_count"] == 2
    assert payload["repos"]["GSMA/3GPP"]["file_count"] == 2
    assert payload["repos"]["GSMA/3GPP"]["raw_md_count"] == 1


def test_download_repo_include_all_3gpp_and_dry_run_and_max_files(tmp_path: Path) -> None:
    mock_snapshot = MagicMock(
        return_value=[
            SimpleNamespace(filename="manifest.jsonl", file_size=100),
            SimpleNamespace(filename="marked/Rel-18/38300/raw.md", file_size=250),
            SimpleNamespace(filename="marked/Rel-19/38331/raw.md", file_size=400),
        ]
    )

    summary = dl.download_repo(
        "GSMA/3GPP",
        tmp_path,
        include_all_3gpp_releases=True,
        dry_run=True,
        max_files=2,
        snapshot_fn=mock_snapshot,
    )

    mock_snapshot.assert_called_once()
    kwargs = mock_snapshot.call_args.kwargs
    assert kwargs["allow_patterns"] == ["marked/**/raw.md", "manifest.jsonl", "STATUS.md"]
    assert kwargs["dry_run"] is True
    assert summary.file_count == 2
    assert summary.raw_md_count == 1
    assert summary.total_bytes == 350
    assert summary.dry_run is True


def test_download_repo_max_files_limits_actual_download(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def fake_snapshot(**kwargs: object) -> object:
        calls.append(kwargs)
        if kwargs["dry_run"]:
            return [
                SimpleNamespace(filename="manifest.jsonl", file_size=10),
                SimpleNamespace(filename="marked/a/raw.md", file_size=20),
                SimpleNamespace(filename="marked/b/raw.md", file_size=30),
            ]
        local_dir = Path(str(kwargs["local_dir"]))
        for rel in kwargs["allow_patterns"]:  # type: ignore[union-attr]
            target = local_dir / str(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("data", encoding="utf-8")
        return str(local_dir)

    summary = dl.download_repo(
        "GSMA/tmforum",
        tmp_path,
        dry_run=False,
        max_files=2,
        snapshot_fn=fake_snapshot,
    )
    assert len(calls) == 2
    assert calls[0]["dry_run"] is True
    assert calls[1]["dry_run"] is False
    assert calls[1]["allow_patterns"] == ["manifest.jsonl", "marked/a/raw.md"]
    assert summary.file_count == 2
    assert summary.raw_md_count == 1
