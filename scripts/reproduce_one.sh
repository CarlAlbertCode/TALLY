#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${TALLY_PYTHON:-$ROOT/.venv-fla/bin/python}"
OUT="${1:-$ROOT/reproduction/a5-seed-12311}"
NAME="PB-a5-orbit-gdp-nh4-lr1e-3-s12311"

export ZOOLOGY_STRICT_DETERMINISM=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$ROOT"
"$PY" tools/iclr_pushback_run.py \
  --arm orbit-gdp-nh4 --task a5 --seed 12311 --lengths 128,2048 --out-dir "$OUT"
"$PY" tools/permframe_certify.py \
  --checkpoint "$OUT/$NAME.pt" --task a5 --seed 12311 --frame axis \
  --out "$OUT/AXIS-a5-s12311.json"
"$PY" tools/prove_all_lengths.py \
  --checkpoint "$OUT/$NAME.pt" --certificate "$OUT/AXIS-a5-s12311.json" \
  --task a5 --seed 12311 --out "$OUT/PROOF-a5-s12311.json"

"$PY" tools/verify_finite_machine.py --certificate "$OUT/PROOF-a5-s12311.json" --task a5
echo "train, extract and verify: PASS"
