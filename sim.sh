#!/usr/bin/env bash
# Standalone Comb10 rollout. The policy runs in another terminal.
set -Eeuo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME DISPLAY WAYLAND_DISPLAY
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=1
# Conda base can point EGL at an unrelated Mesa installation.
if [[ "${__EGL_VENDOR_LIBRARY_DIRS:-}" == *conda*/share/glvnd/egl_vendor.d ]]; then unset __EGL_VENDOR_LIBRARY_DIRS; fi
if [[ -z "${VK_ICD_FILENAMES:-}${VK_DRIVER_FILES:-}" && -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
fi
archive=comb10-linux-py310-v1.tar.gz
digest=b30700b40121aa49a1311c585130a0efb43356fad7067eb789a153762b9bd840
url=https://github.com/Liu-Qi-SEU/ssd-vla/releases/download/comb10-sim-v1/comb10-linux-py310-v1.tar.gz
kit=third_party/comb10-v1
py=.venv-sim/bin/python
policy=.venv-ssd/bin/python
offline=0
if [[ ${1:-} == --offline ]]; then offline=1; shift; fi
if ! "$policy" -c 'import sys,platform; sys.exit(sys.version_info[:2] != (3,10) or platform.machine() != "x86_64" or sys.platform != "linux")'; then
  echo '该仿真包需 Linux x86-64 和 Python 3.10 的 .venv-ssd。' >&2; exit 2
fi
if [[ ! -d "$kit" ]]; then
  if [[ ! -f "$archive" ]]; then
    echo "[1/3] 需要仿真包：$url"
    if (( offline )) || ! curl -fL --retry 2 --connect-timeout 15 -C - -o "$archive.part" "$url"; then
      echo "请将上面的文件放到 $PWD，再运行 bash sim.sh --offline。" >&2; exit 2
    fi
    if ! echo "$digest  $archive.part" | sha256sum -c -; then
      echo "下载文件校验失败，请检查 $archive.part。" >&2; exit 2
    fi
    mv "$archive.part" "$archive"
  fi
  echo "$digest  $archive" | sha256sum -c -
  mkdir -p third_party
  tmp=$(mktemp -d third_party/.comb10.XXXXXXXX)
  tar -xzf "$archive" -C "$tmp"
  mv -T "$tmp" "$kit"
fi
echo '[2/3] 检查独立的 Comb10 仿真环境。'
if [[ ! -e .venv-sim ]]; then "$policy" -m venv .venv-sim; fi
if [[ ! -f .venv-sim/pyvenv.cfg || ! -x "$py" ]]; then
  echo '.venv-sim 不是有效的虚拟环境，请移走后重试。' >&2; exit 2
fi
if [[ ! -f ".venv-sim/$digest" ]]; then
  "$py" -m pip install --no-index --no-cache-dir -q "$kit"/wheels/*.whl
  "$py" -m pip check
  touch ".venv-sim/$digest"
fi
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$PWD/$kit/RoboTwin}"
echo '[3/3] 检查策略服务并运行 Comb10。'
exec "$py" simulation/comb10.py --condition id --target stack --pair 0 "$@"
