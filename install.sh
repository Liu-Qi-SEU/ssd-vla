#!/usr/bin/env bash
# SSD-VLA policy installer. Never modify the user's active Python or old .venv.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
stage='选择 Python'
trap 'echo "[SSD-VLA] 失败：$stage。修复上面的错误后重新运行 bash install.sh 即可。" >&2' ERR

offline=0
for arg in "$@"; do
  if [[ "$arg" == --offline ]]; then offline=1; fi
done
if [[ $offline == 0 ]]; then set -- --download "$@"; fi
bundle=ssd-vla-linux-py310-cu128.tar

usable() {
  [[ -n "$1" ]] && "$1" -c 'import sys, venv, ensurepip; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,12)))' 2>/dev/null
}
venv="$ROOT/.venv-ssd"
py="$venv/bin/python"
if [[ -e "$venv" && ! -f "$venv/pyvenv.cfg" ]]; then
  echo "[SSD-VLA] $venv 已存在但不是虚拟环境，已停止以保护原文件。" >&2
  exit 2
fi
if ! usable "$py"; then
  if [[ -e "$venv" ]]; then
    echo "[SSD-VLA] $venv 中的解释器不可用，请将该目录移走后再试。" >&2
    exit 2
  fi
  candidates=("${SSD_VLA_PYTHON:-}" python python3 "${CONDA_PREFIX:-}/bin/python" python3.10 python3.11 python3.12 "$ROOT/.venv/bin/python")
  if [[ -n "${CONDA_EXE:-}" ]]; then candidates+=("${CONDA_EXE%/bin/conda}"/envs/*/bin/python); fi
  candidates+=("$HOME"/.conda/envs/*/bin/python)
  for candidate in "${candidates[@]}"; do
    if usable "$candidate"; then
      echo "[1/4] 创建独立环境 .venv-ssd，使用 $candidate ($("$candidate" -V))"
      "$candidate" -m venv "$venv"
      break
    fi
  done
  if ! usable "$py"; then
    echo '[SSD-VLA] 未找到 Python 3.10–3.12，请激活已安装的对应环境。' >&2
    exit 2
  fi
else
  echo "[1/4] 复用 .venv-ssd ($("$py" -V))"
fi

if [[ -f "$bundle" && ! -d wheelhouse ]]; then
  stage='校验和解包 Python 3.10 离线依赖'
  echo '[SSD-VLA] 检查离线安装包…'
  "$py" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else "此离线包需要 Python 3.10")'
  sha256sum -c deployment/wheels-py310.sha256
  tmp="$(mktemp -d "$ROOT/.wheels.XXXXXXXX")"
  tar -xf "$bundle" -C "$tmp"
  mv -T "$tmp/wheelhouse" "$ROOT/wheelhouse"
  rmdir "$tmp"
fi
stage='准备 pip（内网可用 wheelhouse/）'
if ! "$py" -m pip --version >/dev/null 2>&1; then "$py" -m ensurepip --upgrade; fi
pip=("$py" -m pip install --retries 2 --timeout 60)
if [[ -d "$ROOT/wheelhouse" || $offline == 1 ]]; then
  export PIP_NO_INDEX=1
  if [[ -d "$ROOT/wheelhouse" ]]; then pip+=(--find-links "$ROOT/wheelhouse"); fi
fi
"${pip[@]}" -q pip==25.3
stage='安装 CUDA 版 PyTorch（请检查软件源或离线包）'
echo '[2/4] 安装 PyTorch 2.7.1 + torchvision 0.22.1，首次下载数 GB，请等待。'
if ! "$py" -c 'import torch, torchvision; assert torch.__version__.split("+")[0] == "2.7.1" and torchvision.__version__.split("+")[0] == "0.22.1" and torch.version.cuda' 2>/dev/null; then
  if [[ "${PIP_NO_INDEX:-0}" == 1 ]]; then
    "${pip[@]}" torch==2.7.1+cu128 torchvision==0.22.1+cu128
  elif ! "${pip[@]}" --index-url "${SSD_VLA_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}" torch==2.7.1+cu128 torchvision==0.22.1+cu128; then
    echo '[SSD-VLA] CUDA 12.8 源不可用，尝试已配置的 pip 镜像中的 Linux CUDA 版本。'
    "${pip[@]}" torch==2.7.1 torchvision==0.22.1
  fi
fi
stage='安装策略依赖（请检查 pip 软件源或 wheelhouse/）'
echo '[3/4] 安装 SSD-VLA 策略与图像处理依赖。'
"${pip[@]}" -r deployment/requirements-policy.txt
"${pip[@]}" -q --no-build-isolation --no-deps -e .
"$py" -m pip check
stage='检查策略环境和数据'
echo '[4/4] 检查运行环境、Dream-VLX、基座、权重及场景。'
export SSD_VLA_PYTHON="$py" SSD_VLA_BOOTSTRAP=0
if [[ "${SSD_VLA_WITH_SIM_CHECK:-0}" != 1 ]]; then set -- --policy-only "$@"; fi
exec bash "$ROOT/deploy.sh" "$@"
