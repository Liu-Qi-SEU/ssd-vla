#!/usr/bin/env bash
set -Eeuo pipefail

OFFLINE=0
for arg in "$@"; do
  [[ "$arg" == "--offline" ]] && OFFLINE=1
done
if [[ "$OFFLINE" == "1" ]]; then
  export SSD_VLA_BOOTSTRAP=0
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${SSD_VLA_PYTHON:-python3}"

if [[ "${SSD_VLA_BOOTSTRAP:-1}" == "1" && ! -x "$ROOT/.venv/bin/python" ]]; then
  "$PYTHON" -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/python" -m pip install --upgrade pip
  # Keep the bootstrap deterministic and avoid replacing a site's CUDA PyTorch.
  "$ROOT/.venv/bin/python" -m pip install "modelscope==1.37.1" "numpy>=1.24" "Pillow>=9.0" "PyYAML>=6.0" "scipy>=1.10"
  "$ROOT/.venv/bin/python" -m pip install --no-deps -e "$ROOT"
fi

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
fi

exec "$PYTHON" "$ROOT/scripts/deploy.py" --repo-root "$ROOT" "$@"
