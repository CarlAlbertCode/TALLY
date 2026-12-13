#!/usr/bin/env bash
# Install training and test dependencies in an isolated environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${TALLY_VENV:-$ROOT/.venv-fla}"

python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
# Install torch and torchvision together so their ABIs match.
"$VENV/bin/python" -m pip install --upgrade "torch==2.13.0" "torchvision==0.28.0" \
  --index-url https://download.pytorch.org/whl/cu126
"$VENV/bin/python" -m pip install --upgrade "flash-linear-attention==0.5.2" "einops==0.8.2" "opt_einsum==3.4.0" \
  "matplotlib==3.8.3" "tueplots==0.2.4" "datasets==4.4.2"
"$VENV/bin/python" -m pip install "transformers==4.57.3" "pydantic==2.12.5" "numpy==1.26.4" \
  "pandas==2.3.3" "wandb==0.23.1" "click>=8" "tqdm==4.67.1" "PyYAML>=5.4.1" "pytest==9.0.2" \
  "scipy==1.15.3" "scikit-learn==1.7.2" "threadpoolctl==3.8.0" "joblib==1.6.0" "cloudpickle==3.1.2" "aalpy==2.0.0"
"$VENV/bin/python" -m pip install --quiet --no-build-isolation --no-deps -e "$ROOT"

"$VENV/bin/python" - <<'PY'
import torch, triton, fla
print(f"torch {torch.__version__} (cuda={torch.cuda.is_available()}), triton {triton.__version__}, fla {fla.__version__}")
from fla.ops.delta_rule import chunk_delta_rule
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
PY
