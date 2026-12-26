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
import json
import re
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


class DeployError(RuntimeError):
    pass


def run(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(str(x) for x in cmd), flush=True)
    result = subprocess.run(cmd, cwd=cwd, text=True, check=False, capture_output=True)
    if check and result.returncode:
        detail = (result.stderr or result.stdout or "command failed").strip()
        detail = re.sub(r'(https?://)[^/\s]+@', r'\1', detail)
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
        if git(path, "status", "--porcelain", "--untracked-files=no").stdout.strip():
            raise DeployError(f"{path} 有本地修改，未切换版本。请先保存这些修改。")
        if git(path, "cat-file", "-e", revision + "^{commit}", check=False).returncode:
            if offline:
                raise DeployError(f"{path} 缺少离线版本 {revision}")
            git(path, "fetch", "--depth", "1", "origin", revision)
        git(path, "checkout", "--detach", revision)
    actual = git(path, "rev-parse", "HEAD").stdout.strip()
    if actual != revision:
        raise DeployError(f"无法锁定 {path} 到 {revision}，实际为 {actual}")


def apply_dream_patch(repo_root: Path, backend: Path) -> None:
    patch = (repo_root / "integrations" / "dream-vlx.patch").resolve()
    if not patch.is_file():
        raise DeployError(f"缺少 Dream-VLX 适配补丁：{patch}")
    if git(backend, "apply", "--reverse", "--check", str(patch), check=False).returncode == 0:
        return
    check = git(backend, "apply", "--check", str(patch), check=False)
    if check.returncode != 0:
        raise DeployError(
            f"Dream-VLX 未应用 SSD-VLA 补丁，且工作树不是可直接打补丁的状态：{backend}\n"
            "请恢复该 checkout 后重新运行。"
        )
    git(backend, "apply", str(patch))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog='./deploy.sh', usage='%(prog)s {list,run} [选项] 或 %(prog)s [部署选项]',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""SSD-VLA  |  单卡闭环仿真

  ./deploy.sh list                         查看任务
  ./deploy.sh run                          交互选择
  ./deploy.sh run --task comb05            运行指定任务
  ./deploy.sh run -t 10 --ood open -p      输入自定义指令，观察模型行为
  ./deploy.sh run --all                    顺序运行十个固定 ID 演示
  ./deploy.sh run --all --id -n 25 -c 2    每个 ID 条件 25 场，共 550 场
  ./deploy.sh run --all --ood -n 25 -c 2   每个 OOD 条件 25 场，共 500 场
  ./deploy.sh run --help                   查看指令、场景抽样、评分和推理参数

以下选项用于环境预检、下载和单独启动策略服务。""")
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
    p.add_argument("--serve", action="store_true", help="start the selected policy service after checks")
    p.add_argument("--port", type=int, default=8988)
    p.add_argument("--policy-only", action="store_true", help="do not require RoboTwin/XPolicyLab")
    p.add_argument("--no-gpu", action="store_true", help="allow --check without an NVIDIA GPU")
    return p.parse_args()


def resolve(args: argparse.Namespace) -> dict[str, Path]:
    repo = args.repo_root.resolve()
    data = (args.root or Path(os.getenv("SSD_VLA_ROOT", repo / "data"))).expanduser().resolve()
    os.environ['SSD_VLA_ROOT'] = str(data)  # ssd_paths resolves the scene root at import time.
    sys.path.insert(0, str(repo / 'simulation'))
    from ssd_paths import robotwin_root
    robotwin = robotwin_root(repo, args.robotwin_root)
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
            raise DeployError(f"PyTorch {torch.__version__} 无法使用 CUDA，请检查驱动及 GPU 可见性")
        try:
            from dream_robotwin.soft_feedback.runtime import policy_dtype
            dtype = policy_dtype(torch.device('cuda:0'))
            x = torch.ones((16, 16), device='cuda:0', dtype=dtype)
            if (x @ x)[0, 0].item() != 16:
                raise DeployError('GPU 矩阵运算结果异常')
        except RuntimeError as exc:
            raise DeployError(f'PyTorch CUDA 运算失败：{exc}') from exc
        name = torch.cuda.get_device_name(0)
        print(f'GPU: {name}, torch {torch.__version__}, CUDA {torch.version.cuda}, {dtype}', flush=True)
        return {"available": True, "gpus": rows, "torch": str(torch.__version__),
                "cuda": torch.version.cuda, "policy_dtype": str(dtype), "device": name}
    return {"available": True, "gpus": rows, "compute_checked": False}


def check_policy(paths: dict[str, Path], tasks: list[str], step: int) -> None:
    """Exercise the real inference imports, processor and codec, without loading model tensors."""
    repo = paths['repo']
    sys.path[:0] = [str(repo / 'simulation'), str(paths['dream'] / 'vla')]
    os.environ.update(SSD_VLA_ROOT=str(paths['data']), HF_HUB_OFFLINE='1', USE_TF='0')
    try:
        import numpy as np
        import torchvision, scipy, yaml
        from peft import PeftModel
        from dreamvla.modeling_dreamvl import DreamVLAForActionPrediction
        from dream_robotwin.soft_mask.sampling import sample_actions
        from dream_robotwin.soft_feedback.runtime import load_codec
        from policy.model import Model, inference
        import catalog

        inference.projector_class(paths['dream'] / 'vla')
        images = inference.prepare_images([np.zeros((240, 320, 3), dtype=np.uint8)] * 3)
        for task in tasks:
            catalog.allowed(task)
            _, _, _, instruction = catalog.scene(task)
            cp = paths['data'] / 'SSD-VLA-Comb' / task / f'step{step}'
            processor = inference.processor(cp)
            codec = load_codec(processor.tokenizer, cp, backbone=paths['data'] / 'Dream-VL-7B')
            stats = json.loads((cp / 'dataset_statistics.json').read_text())
            if stats[codec.config['dataset_name']]['action'] != codec.config['action_bounds']:
                raise ValueError(f'{task} 的动作归一化与权重不匹配')
            prompt = processor.apply_chat_template(codec.messages(instruction, 3), tokenize=False,
                                                   add_generation_prompt=True)
            batch = processor(text=[prompt], images=images, padding=True, return_tensors='pt')
            if len(batch['image_grid_thw']) != 3:
                raise ValueError('三路图像预处理未通过')
    except Exception as exc:
        raise DeployError(f'策略预检失败：{type(exc).__name__}: {exc}') from exc


def download(paths: dict[str, Path], args: argparse.Namespace) -> None:
    downloader = paths["repo"] / "scripts" / "download.py"
    cmd = [sys.executable, str(downloader), "--root", str(paths["data"]), "--models", "--simulation", "--task", args.task, "--step", str(args.step), "--backend", str(paths["dream"])]
    if args.offline or not args.download:
        cmd.append("--offline")
    if subprocess.run(cmd, cwd=paths["repo"]).returncode:
        raise DeployError('模型或场景校验未通过，请查看上方的具体文件名。')


def check_external(paths: dict[str, Path], args: argparse.Namespace) -> None:
    if not args.policy_only:
        if args.task == 'comb10':
            from ssd_paths import check_assets
            try:
                check_assets(paths['robotwin'])
            except ValueError as exc:
                raise DeployError(str(exc)) from exc
        elif not (paths["robotwin"] / "XPolicyLab").is_dir():
            raise DeployError(f"缺少 RoboTwin/XPolicyLab：{paths['robotwin']}；设置 ROBOTWIN_ROOT 后重试")
        bundled_sim = paths['repo'] / '.venv-sim/bin/python'
        if shutil.which("ffmpeg") is None and not (args.task == 'comb10' and bundled_sim.is_file()):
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
        "dream_vlx_revision": DREAM_VLX_REV, "policy_only": args.policy_only,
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
    if args.serve and (args.no_gpu or args.task == "all"):
        raise DeployError("策略服务需要 CUDA，每次请选择一个 Comb。")
    if args.offline:
        os.environ.update(GIT_NO_LAZY_FETCH='1', GIT_LFS_SKIP_SMUDGE='1', GIT_ALLOW_PROTOCOL='file')
    sys.path.insert(0, str(paths['repo'] / 'src'))
    gpu = check_gpu(required=not args.no_gpu)
    existing_or_clone(paths['dream'], DREAM_VLX_URL, DREAM_VLX_REV, offline=args.offline or not args.download)
    apply_dream_patch(paths['repo'], paths['dream'])
    check_external(paths, args)
    base = paths['data'] / 'Dream-VL-7B'
    if (base / '.git').exists():
        existing_or_clone(base, '', BASE_REV, offline=args.offline or not args.download)
    print('正在逐文件校验模型及场景…', flush=True)
    download(paths, args)
    print('正在验证推理依赖、三路图像处理器及动作编码…', flush=True)
    check_policy(paths, tasks, args.step)
    receipt = write_receipt(paths, args, gpu, tasks)
    print(f"SSD-VLA 预检通过（未加载策略权重）：{receipt}", flush=True)
    if not args.serve and not args.no_gpu and args.task != 'all' and not os.getenv('SSD_VLA_WORKSTATION'):
        print(f"启动本机策略服务：bash deploy.sh --offline --policy-only --serve --task {args.task} --step {args.step}")
    if args.serve:
        env = dict(os.environ)
        env.update({"DREAM_VL_CHECKPOINT": str(base), "SSD_VLA_ROOT": str(paths["data"]), "ROBOTWIN_ROOT": str(paths["robotwin"]), "DREAM_VLX_ROOT": str(paths["dream"]), "SSD_VLA_SOFTMASK_ROOT": str(paths["softmask"])})
        service = paths["repo"] / "simulation" / "serve_comb10.py"
        os.execve(sys.executable, [sys.executable, str(service), "--task", args.task, "--port", str(args.port), "--step", str(args.step)], env)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DeployError as exc:
        print(f"SSD-VLA deployment check failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
