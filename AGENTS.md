# AGENTS.md — TelcoRetrieve Pipeline Contract

## Environment & Hardware Rules
- Manage Python strictly with `uv` (`pyproject.toml`, `uv.lock`). Never use global pip.
- Host machine has 16 GB RAM and no discrete GPU. Never load full corpora into Python memory; stream files line-by-line or document-by-document directly into SQLite (WAL mode) or sharded JSONL.
- Keep all code AMD-ROCm safe: no CUDA-only dependencies (`bitsandbytes`, `flash-attn`, `faiss-gpu`, `xformers`).

## Git Auto-Commit & Push Contract
- Work directly on `main`. Never create or switch to feature branches.
- Commit and push to `origin main` after EVERY completed milestone/module — do not wait until the end of the prompt.
- Use Conventional Commits (`chore: ...`, `feat(corpus): ...`, `feat(synth): ...`, `feat(eval): ...`, `test(eval): ...`).
- Mandatory gate BEFORE every commit and push (enforce via `scripts/git_safe_push.sh` once created):
  1. Confirm current branch is `main` (`git branch --show-current`).
  2. Verify no staged file exceeds 5 MB (`git diff --cached --name-only`).
  3. Verify `.env`, `data/raw/`, `data/processed/`, `data/zindi/`, `*.sqlite*`, and `*.db` are untracked/ignored.
  4. Run `uv run pytest -q` (must pass with 0 failures).
  5. Run `git commit -m "<msg>" && git push origin main`.
