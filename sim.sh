#!/usr/bin/env bash
# Standalone rollout. The policy runs in another terminal.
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
task=comb10
transport=release
download_only=0
while (( $# )); do
  case $1 in
    --git|--offline)
      if [[ $transport != release ]]; then echo '请只选 --git 或 --offline。' >&2; exit 2; fi
      transport=${1#--} ;;
    --download-only) download_only=1 ;;
    --task) task=${2:?请指定 comb01 到 comb10}; shift ;;
    *) break ;;
  esac
  shift
done

git_download() {
  local mirror=https://github.com/Liu-Qi-SEU/ssd-vla-sim.git
  local cache=third_party/.comb10-git-v1 rev i=0 part
  # Each commit adds one part. Keep the last fetched commit across interruptions.
  local revisions=(
    c228d74301a0a0c65f1a6873e448d127283d27d1
    680f97bea6becaebabe26b1136e2e6995e9cab57
    931119736cba581503071886f6b7e15f6fda940f
    7acc742b0781606b8571529f6fca5c8f536b2663
    4eb46b7d7000179591601a9a70fd9e5322c72c3f
    23abdb6512722a9e7ece192b4b36c092b6eb6bd0
  )
  if [[ ! -f $cache/HEAD ]]; then git init -q --bare "$cache"; fi
  for rev in "${revisions[@]}"; do
    (( ++i ))
    if git --git-dir="$cache" cat-file -e "$rev^{commit}" 2>/dev/null; then continue; fi
    echo "[Git $i/6] 获取仿真包分片…"
    if ! git --git-dir="$cache" fetch --no-tags "$mirror" "$rev:refs/heads/bundle"; then
      echo '下载中断，重复原命令即可复用已完成的分片。' >&2; exit 2
    fi
  done
  for part in part-0{1..6}; do
    git --git-dir="$cache" cat-file blob "$rev:$part"
  done > "$cache/$archive.part"
  echo "$digest  $cache/$archive.part" | sha256sum -c -
  mv "$cache/$archive.part" "$archive"
}

if (( ! download_only )) && ! "$policy" -c 'import sys,platform; sys.exit(sys.version_info[:2] != (3,10) or platform.machine() != "x86_64" or sys.platform != "linux")'; then
  echo '该仿真包需 Linux x86-64 和 Python 3.10 的 .venv-ssd。' >&2; exit 2
fi
if [[ ! -d "$kit" || $download_only == 1 ]]; then
  if [[ $transport == git && ! -f $archive ]]; then git_download; fi
  if [[ ! -f "$archive" ]]; then
    echo "[1/3] 需要仿真包：$url"
    if [[ $transport == offline ]] || ! curl -fL --retry 2 --connect-timeout 15 -C - -o "$archive.part" "$url"; then
      echo "可运行 bash sim.sh --git，或将上面的文件放到 $PWD，再运行 bash sim.sh --offline。" >&2; exit 2
    fi
    if ! echo "$digest  $archive.part" | sha256sum -c -; then
      echo "下载文件校验失败，请检查 $archive.part。" >&2; exit 2
    fi
    mv "$archive.part" "$archive"
  fi
  echo "$digest  $archive" | sha256sum -c -
  if (( download_only )); then echo "$PWD/$archive"; exit 0; fi
  mkdir -p third_party
  tmp=$(mktemp -d third_party/.comb10.XXXXXXXX)
  tar -xzf "$archive" -C "$tmp"
  mv -T "$tmp" "$kit"
fi
echo '[2/3] 检查独立仿真环境。'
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
echo "[3/3] 检查策略服务并运行 $task。"
if [[ "$task" != comb10 ]]; then
  exec "$py" simulation/workstation_rollout.py --task "$task" "$@"
fi
exec "$py" simulation/comb10.py --condition id --target stack --pair 0 "$@"
