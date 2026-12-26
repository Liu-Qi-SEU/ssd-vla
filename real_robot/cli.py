"""SSD-VLA · 双 Piper X 真机策略（不会连接或驱动机械臂）。"""

import argparse
import os
from pathlib import Path
import sys

from manifest import BASE, BACKEND, ROOT, HERE, TASKS, check, directory, task_id

sys.path[:0] = [str(HERE / "client"), str(ROOT / "src"), str(ROOT)]


def main():
    p = argparse.ArgumentParser(description=__doc__, prog="./deploy.sh real")
    commands = p.add_subparsers(dest="mode")
    commands.add_parser("list", help="查看任务、训练指令和本地权重目录")
    for action, help_text in [
        ("check", "只检查权重和配置"),
        ("export", "导出真机推理文件到指定目录，不包含优化器"),
        ("serve", "启动本机策略服务"),
        ("replay", "用录制的三路 RGB 与关节反馈请求本机服务"),
    ]:
        cmd = commands.add_parser(action, help=help_text)
        cmd.add_argument("task", type=task_id, help="1–4 或 t1–t4")
        cmd.add_argument("-s", "--step", type=int, default=1000, help="默认 1000")
        if action != "replay":
            cmd.add_argument("--checkpoint", type=Path, help="自定义权重目录")
        if action == "export":
            cmd.add_argument(
                "--output", type=Path, required=True, help="导出根目录（将在下面创建 t1/checkpoint-… 等）"
            )
        if action in ("replay", "serve"):
            cmd.add_argument("--port", type=int, default=18052)
        if action == "serve":
            cmd.add_argument("-c", "--inference-steps", type=int, choices=[1, 2, 10], default=2)
        if action == "replay":
            cmd.add_argument("sample", type=Path, help="由 export_sample.py 导出的 .npz")
            cmd.add_argument("-p", "--prompt")
            cmd.add_argument(
                "--horizon",
                type=int,
                choices=range(1, 26),
                metavar="1–25",
                help="额外检查前 N 步逆解和限速预览",
            )
    args = p.parse_args()
    if args.mode in (None, "list"):
        for tag, task in TASKS.items():
            found = sorted(d.name for d in directory(tag, 1000).parent.glob("checkpoint-*") if d.is_dir())
            print(f"{tag.upper()} · {task['training_size']} 条 · {' / '.join(task['prompts'])}")
            print("   ", ", ".join(found) or "未发现本地权重", "·", directory(tag, 1000).parent)
        print("下一步：./deploy.sh real check 1 或 ./deploy.sh real --help")
        return
    if args.step <= 0 or not 1 <= getattr(args, "port", 18052) <= 65535:
        p.error("请检查 step 或 port")
    if args.mode == "replay":
        from replay import replay

        replay(args)
        return
    cp = (args.checkpoint or directory(args.task, args.step)).expanduser().resolve()
    metadata = check(args.task, args.step, cp)
    print(f"{args.task.upper()} · step {args.step} · 任务、法兰协议与统计量检查通过 · {cp}")
    if args.mode == "export":
        from manifest import export

        print(
            "导出完成（含本机设备元数据，仅用于内部交接）：",
            export(args.task, args.step, cp, args.output.expanduser()),
        )
    if args.mode == "serve":
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        from server import serve

        serve(args.port, metadata, cp, BASE, BACKEND, args.inference_steps)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        sys.exit(f"真机策略：{exc}")
