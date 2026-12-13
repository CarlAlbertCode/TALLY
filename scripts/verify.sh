#!/usr/bin/env bash
# Run tests and parse every Python file. CUDA kernel tests skip on CPU;
# set TALLY_VERIFY_GPU=1 to include them.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${TALLY_PYTHON:-$ROOT/.venv-fla/bin/python}"
[[ "${TALLY_VERIFY_GPU:-0}" == "1" ]] || export CUDA_VISIBLE_DEVICES=""
cd "$ROOT"
echo "[1/2] tests"; "$PY" -m pytest tests studies -q
echo "[2/2] syntax"; "$PY" - <<'PY'
import ast
from pathlib import Path
files = [p for p in Path(".").rglob("*.py") if not {".venv-fla", ".git", "__pycache__"} & set(p.parts)]
for p in files:
    ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
print(f"parsed {len(files)} Python files")
PY
echo "verification: PASS"
