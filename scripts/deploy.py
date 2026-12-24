#!/usr/bin/env python3
"""Prepare, verify and optionally start an SSD-VLA deployment.

The command is conservative: it never changes an arbitrary external checkout,
never accepts an unpinned dependency, and never starts a policy server until
the selected checkpoint and local hashes pass.

Examples::

    ./deploy.sh --task comb10 --step 10000 --download --serve
    ./deploy.sh --task comb10 --offline --check
    ./deploy.sh --task all --download --check
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


TASKS = tuple(f"comb{i:02d}" for i in range(1, 11))
BASE_REV = "d7f77982f5511ff8abffd90e436b2813a4feb414"
DREAM_VLX_URL = "https://github.com/DreamLM/Dream-VLX.git"
DREAM_VLX_REV = "a72fa4106eae97a923b531342fb692742809782f"
SOFTMASK_URL = "https://github.com/IBM/soft-masked-diffusion-language-models.git"
SOFTMASK_REV = "8c3ec65872f6943ad366ffac877a0d6d8cffe29e"


class DeployError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(str(x) for x in cmd), flush=True)
    result = subprocess.run(cmd, cwd=cwd, text=True, check=False, capture_output=True)
    if check and result.returncode:
        detail = (result.stderr or result.stdout or "command failed").strip()
        raise DeployError(f"命令失败（{result.returncode}）：{' '.join(cmd)}\n{detail}")
    return result


def git(path: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run(["git", "-C", str(path), *args], check=check)


def existing_or_clone(path: Path, url: str, revision: str, *, offline: bool) -> None:
    if not path.exists():
        if offline:
            raise DeployError(f"缺少外部仓库 {path}；离线模式不会自动联网克隆")
        path.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--filter=blob:none", url, str(path)])
    if not (path / ".git").exists():
        raise DeployError(f"外部路径不是 Git 仓库：{path}")
    current = git(path, "rev-parse", "HEAD", check=False).stdout.strip()
    if current != revision:
        if offline:
            raise DeployError(f"{path} 当前为 {current or 'unknown'}，需要 {revision}")
        git(path, "fetch", "--depth", "1", "origin", revision)
        git(path, "checkout", "--detach", revision)
    actual = git(path, "rev-parse", "HEAD").stdout.strip()
    if actual != revision:
        raise DeployError(f"无法锁定 {path} 到 {revision}，实际为 {actual}")


def apply_dream_patch(repo_root: Path, backend: Path) -> None:
    patch = repo_root / "integrations" / "dream-vlx.patch"
    if not patch.is_file():
        raise DeployError(f"缺少 Dream-VLX 适配补丁：{patch}")
    marker = backend / ".ssd_vla_patch_sha256"
    expected = sha256(patch)
    if marker.is_file() and marker.read_text().strip() == expected:
        return
    check = git(backend, "apply", "--check", str(patch), check=False)
    if check.returncode != 0:
        raise DeployError(
            f"Dream-VLX 未应用 SSD-VLA 补丁，且工作树不是可直接打补丁的状态：{backend}\n"
            "请恢复该 checkout 后重新运行。"
        )
    git(backend, "apply", str(patch))
    marker.write_text(expected + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--task", choices=TASKS + ("all",), default="comb10")
    p.add_argument("--step", type=int, choices=(5000, 10000), default=10000)
    p.add_argument("--root", type=Path, default=None, help="SSD_VLA_ROOT/data directory")
    p.add_argument("--robotwin-root", type=Path, default=None)
    p.add_argument("--dream-vlx-root", type=Path, default=None)
    p.add_argument("--softmask-root", type=Path, default=None)
    p.add_argument("--download", action="store_true", help="download missing ModelScope files and pinned repos")
    p.add_argument("--offline", action="store_true", help="never access the network")
    p.add_argument("--check", action="store_true", help="verify environment, dependencies and hashes")
    p.add_argument("--serve", action="store_true", help="start Comb10 policy service after checks")
    p.add_argument("--port", type=int, default=8988)
    p.add_argument("--policy-only", action="store_true", help="do not require RoboTwin/XPolicyLab")
    p.add_argument("--no-gpu", action="store_true", help="allow --check without an NVIDIA GPU")
    return p.parse_args()


def resolve(args: argparse.Namespace) -> dict[str, Path]:
    repo = args.repo_root.resolve()
    data = (args.root or Path(os.getenv("SSD_VLA_ROOT", repo / "data"))).expanduser().resolve()
    robotwin = (args.robotwin_root or Path(os.getenv("ROBOTWIN_ROOT", repo / "RoboTwin"))).expanduser().resolve()
    dream = (args.dream_vlx_root or Path(os.getenv("DREAM_VLX_ROOT", repo / "third_party" / "Dream-VLX-SSD"))).expanduser().resolve()
    softmask = (args.softmask_root or Path(os.getenv("SSD_VLA_SOFTMASK_ROOT", repo / "third_party" / "ssd-softmask"))).expanduser().resolve()
    return dict(repo=repo, data=data, robotwin=robotwin, dream=dream, softmask=softmask)


def check_python() -> None:
    if sys.version_info < (3, 10):
        raise DeployError(f"Python >=3.10 required, found {platform.python_version()}")


def check_gpu(*, required: bool) -> dict:
    nvidia = shutil.which("nvidia-smi")
    if not nvidia:
        if required:
            raise DeployError("找不到 nvidia-smi；策略服务需要 NVIDIA 驱动和 CUDA")
        return {"available": False, "reason": "nvidia-smi missing"}
    query = subprocess.run(
        [nvidia, "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=False,
    )
    if query.returncode or not query.stdout.strip():
        if required:
            raise DeployError("nvidia-smi 无法查询 GPU；请先安装/启动 NVIDIA 驱动")
        return {"available": False, "reason": query.stderr.strip() or "query failed"}
    rows = []
    for row in query.stdout.strip().splitlines():
        values = [x.strip() for x in row.split(",")]
        rows.append(dict(zip(("index", "name", "memory_total_mb", "memory_free_mb", "driver"), values)))
    if required:
        try:
            import torch
        except ImportError as exc:
            raise DeployError("缺少 PyTorch，请安装与公司 GPU/驱动匹配的 CUDA 版 PyTorch") from exc
        if not torch.cuda.is_available():
            raise DeployError("PyTorch 已安装，但 torch.cuda.is_available() 为 False")
    return {"available": True, "gpus": rows}


def check_imports(*, required: bool) -> list[str]:
    names = ["numpy", "PIL", "yaml", "scipy", "torch", "transformers", "peft"]
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    if required and missing:
        raise DeployError("缺少 Python 包：" + ", ".join(missing) + "。请安装项目运行依赖")
    return missing


def download(paths: dict[str, Path], args: argparse.Namespace) -> None:
    downloader = paths["repo"] / "scripts" / "download.py"
    cmd = [sys.executable, str(downloader), "--root", str(paths["data"]), "--models", "--simulation", "--task", args.task, "--step", str(args.step), "--backend", str(paths["dream"])]
    if args.offline:
        cmd.append("--offline")
    run(cmd, cwd=paths["repo"])


def check_files(paths: dict[str, Path], args: argparse.Namespace, tasks: list[str]) -> None:
    base = paths["data"] / "Dream-VL-7B"
    model_root = paths["data"] / "SSD-VLA-Comb"
    scene_root = paths["data"] / "SSD-VLA-RoboTwin"
    missing: list[str] = []
    if not base.is_dir():
        missing.append(str(base))
    for task in tasks:
        folder = model_root / task / f"step{args.step}"
        for name in ("lora_adapter/adapter_model.safetensors", "lora_adapter/adapter_config.json", f"proprio_projector--{args.step}_checkpoint.pt", "dataset_statistics.json", "dependencies.json", "soft_feedback.json"):
            if not (folder / name).is_file():
                missing.append(str(folder / name))
    if not scene_root.is_dir():
        missing.append(str(scene_root))
    if missing:
        raise DeployError("缺少发布文件（先 --download，或将离线 data/ 复制到 SSD_VLA_ROOT）：\n" + "\n".join(missing[:30]))
    # The existing downloader is the single source of truth for SHA-256 and
    # model/base revision checks. It never loads tensors into memory.
    download(paths, argparse.Namespace(**{**vars(args), "offline": True}))


def check_external(paths: dict[str, Path], args: argparse.Namespace) -> None:
    if not args.policy_only:
        if not (paths["robotwin"] / "XPolicyLab").is_dir():
            raise DeployError(f"缺少 RoboTwin/XPolicyLab：{paths['robotwin']}；设置 ROBOTWIN_ROOT 后重试")
        if shutil.which("ffmpeg") is None:
            raise DeployError("缺少 ffmpeg；仿真视频输出需要它")
    if not (paths["dream"] / "vla").is_dir():
        raise DeployError(f"缺少 Dream-VLX/vla：{paths['dream']}")


def write_receipt(paths: dict[str, Path], args: argparse.Namespace, gpu: dict, tasks: list[str]) -> Path:
    receipt = paths["repo"] / "deployment" / "last_check.json"
    data = {
        "method": "SSD-VLA", "task": args.task, "step": args.step, "tasks": tasks,
        "python": sys.version, "platform": platform.platform(), "gpu": gpu,
        "data_root": str(paths["data"]), "robotwin_root": str(paths["robotwin"]),
        "dream_vlx_root": str(paths["dream"]), "base_revision": BASE_REV,
        "dream_vlx_revision": DREAM_VLX_REV, "softmask_revision": SOFTMASK_REV,
    }
    receipt.parent.mkdir(exist_ok=True)
    receipt.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return receipt


def main() -> int:
    args = parse_args()
    if args.step == 5000 and args.task not in ("comb08", "comb10"):
        raise DeployError("step5000 只发布 Comb08 和 Comb10")
    if not (args.check or args.download or args.serve):
        args.check = True
    paths = resolve(args)
    tasks = list(TASKS if args.task == "all" else (args.task,))
    check_python()
    gpu = check_gpu(required=args.serve and not args.no_gpu)
    check_imports(required=args.serve)
    if args.download:
        paths["data"].mkdir(parents=True, exist_ok=True)
        existing_or_clone(paths["dream"], DREAM_VLX_URL, DREAM_VLX_REV, offline=args.offline)
        apply_dream_patch(paths["repo"], paths["dream"])
        download(paths, args)
    check_external(paths, args)
    check_files(paths, args, tasks)
    receipt = write_receipt(paths, args, gpu, tasks)
    print(f"SSD-VLA checks passed; receipt: {receipt}")
    if args.serve:
        if args.task != "comb10":
            raise DeployError("当前一键策略服务入口是 Comb10；Comb01–09 使用对应 RoboTwin 评测脚本")
        env = dict(os.environ)
        env.update({"SSD_VLA_ROOT": str(paths["data"]), "ROBOTWIN_ROOT": str(paths["robotwin"]), "DREAM_VLX_ROOT": str(paths["dream"]), "SSD_VLA_SOFTMASK_ROOT": str(paths["softmask"])})
        service = paths["repo"] / "simulation" / "serve_comb10.py"
        os.execve(sys.executable, [sys.executable, str(service), "--port", str(args.port), "--step", str(args.step)], env)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DeployError as exc:
        print(f"SSD-VLA deployment check failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
