#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Keep the original positional shortcuts as aliases for the named CLI.
if [[ ${1:-} == menu || ${1:-} == all || ${1:-} =~ ^([Cc][Oo][Mm][Bb])?[0-9]+$ ]]; then
  set -- run --task "$@"
fi
if [[ ${1:-} == real || ${1:-} == run || ${1:-} == list ]]; then
  cd "$ROOT"
  unset PYTHONHOME PYTHONPATH
  export PYTHONNOUSERSITE=1 USE_TF=0 TF_CPP_MIN_LOG_LEVEL=2 MKL_THREADING_LAYER=GNU
  py=.venv-ssd/bin/python
  if [[ ! -x "$py" ]]; then py=python3; fi
  if [[ $1 == real ]]; then
    shift
    exec "$py" -u real_robot/cli.py "$@"
  fi
  exec "$py" -u scripts/workstation.py "$@"
fi
offline=0
for arg in "$@"; do
  if [[ "$arg" == --offline || "$arg" == --help || "$arg" == -h ]]; then offline=1; fi
done
if [[ -n "${SSD_VLA_PYTHON:-}" ]]; then
  py="$SSD_VLA_PYTHON"
elif [[ -x "$ROOT/.venv-ssd/bin/python" ]]; then
  py="$ROOT/.venv-ssd/bin/python"
elif [[ $offline == 0 && "${SSD_VLA_BOOTSTRAP:-1}" == 1 ]]; then
  exec env SSD_VLA_WITH_SIM_CHECK=1 bash "$ROOT/install.sh" "$@"
else
  py=python
  if ! command -v python >/dev/null; then py=python3; fi
fi
export USE_TF=0 TF_CPP_MIN_LOG_LEVEL=2 PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU
exec "$py" "$ROOT/scripts/deploy.py" --repo-root "$ROOT" "$@"
