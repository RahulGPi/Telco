#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <commit-message>" >&2
  exit 2
fi

COMMIT_MSG="$1"
MAX_BYTES=$((5 * 1024 * 1024))

# 1. Confirm current branch is main
CURRENT_BRANCH="$(git branch --show-current)"
if [[ "$CURRENT_BRANCH" != "main" ]]; then
  echo "ERROR: Current branch is '$CURRENT_BRANCH'; must be 'main'." >&2
  exit 1
fi

# 2. Verify forbidden paths are not tracked or staged
FORBIDDEN_REGEX='^(\.env($|\.)|data/raw/|data/processed/|data/zindi/|.*\.sqlite.*|.*\.db$)'
if git ls-files | grep -E "$FORBIDDEN_REGEX" >/dev/null 2>&1; then
  echo "ERROR: Forbidden files are tracked in git:" >&2
  git ls-files | grep -E "$FORBIDDEN_REGEX" >&2
  exit 1
fi

STAGED_FILES="$(git diff --cached --name-only)"
if [[ -z "$STAGED_FILES" ]]; then
  echo "ERROR: No staged changes to commit. Stage files with git add first." >&2
  exit 1
fi

# 3. Verify no staged file exceeds 5 MB
while IFS= read -r file; do
  [[ -z "$file" ]] && continue
  if echo "$file" | grep -E "$FORBIDDEN_REGEX" >/dev/null 2>&1; then
    echo "ERROR: Forbidden file staged: $file" >&2
    exit 1
  fi
  if [[ -f "$file" ]]; then
    size_bytes=$(wc -c < "$file")
    if (( size_bytes > MAX_BYTES )); then
      echo "ERROR: Staged file exceeds 5 MB ($size_bytes bytes): $file" >&2
      exit 1
    fi
  fi
done <<< "$STAGED_FILES"

# 4. Run pytest gate
uv run pytest -q

# 5. Commit and push to origin main
git commit -m "$COMMIT_MSG"
git push origin main
