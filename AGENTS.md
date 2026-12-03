# AGENTS.md — TelcoRetrieve Pipeline Contract

## Environment & Hardware Rules
- Manage Python strictly with `uv` (`pyproject.toml`, `uv.lock`). Never use global pip.
- Host machine has 16 GB RAM and no discrete GPU. Never load full corpora into Python memory; stream files line-by-line or document-by-document directly into SQLite (WAL mode) or sharded JSONL.
- Keep all code AMD-ROCm safe: no CUDA-only dependencies (`bitsandbytes`, `flash-attn`, `faiss-gpu`, `xformers`).

## Git Auto-Commit & Push Contract
- Work on branch `feat/step1-foundation` (create if missing).
- Commit and push after EVERY completed milestone/module — do not wait until the end of the prompt.
- Use Conventional Commits (`feat(corpus): ...`, `feat(eval): ...`, `test(eval): ...`).
- Mandatory gate BEFORE every `git add` / `git commit` / `git push`:
  1. Verify no staged file exceeds 5 MB (`git diff --cached --name-only`).
  2. Verify `.env`, `data/raw/`, `data/processed/`, `data/zindi/`, `*.sqlite*`, and `*.db` are untracked/ignored.
  3. Run `uv run pytest -q` (must pass with 0 failures).
  4. Run `git commit -m "<msg>" && git push -u origin HEAD`.
