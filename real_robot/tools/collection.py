"""双 Piper RGB-D 示教采集：按 Prompt 配额新建或继续同一批次。"""

import argparse
import json
import math
import re
from pathlib import Path

from tools.prompt_plan import input_prompt_plan, make_prompt_plan
from tools.task_plan import load_task_plan
from tools.batch_resume import inspect_progress

BASE = Path(__file__).resolve().parents[1]


def experiment_directory(value, output_dir=None):
    """A bare name uses datasets/; a path already includes the batch name."""
    value = value.strip().rstrip("/")
    name = value.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Za-z0-9一-鿿][A-Za-z0-9一-鿿_-]*", name):
        raise ValueError("实验目录最后一级须以中英文或数字开头，只能包含中英文、数字、_ 和 -")
    if "/" in value:
        if output_dir is not None:
            raise ValueError("已填写完整实验目录时，请省略 --output-dir")
        parent = BASE / Path(value).expanduser().parent
    else:
        parent = Path(output_dir).expanduser() if output_dir else BASE / "datasets"
    root = parent.resolve() / name
    if not root.is_relative_to(BASE) or root == BASE or root.is_symlink():
        raise ValueError(f"实验目录须位于 {BASE} 内，且不能是符号链接")
    return root


def add_recording_options(parser):
    parser.add_argument("--prompt-json", help="新批次的 Prompt 类别数组，每项包含 name、task、count")
    parser.add_argument("--episodes", type=int, help="保留回合总数；交互设置时由各类配额自动计算")
    parser.add_argument("--seconds", type=float, default=60, help="单回合时长上限，默认 60 秒")
    parser.add_argument("--dry-run", action="store_true", help="只预览提示词和数量，不创建计划或连接设备")
    parser.add_argument(
        "--follow-mode",
        choices=("position_velocity", "high_follow"),
        default="high_follow",
        help="本实验默认 high_follow；首次 ALIGN 完成后启用",
    )
    parser.add_argument(
        "--target-processing",
        choices=("smooth", "direct"),
        default="direct",
        help="本实验默认 direct；可显式改为 smooth",
    )
    parser.add_argument("--start-pose", help="传给通用采集器的起点参考路径")
    parser.add_argument("--output-dir", help="仅与单独的实验名搭配，指定保存父目录")
    parser.add_argument(
        "--experiment-name", help="实验名称（默认放在 datasets/）或实验目录；省略时交互输入"
    )
    parser.add_argument("--preview", action="store_true", help="打开三路相机实时预览窗口（默认关闭）")
    parser.add_argument(
        "--calibrate-grippers",
        action="store_true",
        help="先交互标定两只主臂夹爪闭合／张开端点，SAVE 成功后再启动采集；默认沿用已有标定",
    )


def check_options(parser, args):
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("seconds must be finite and positive")
    if args.episodes is not None and args.episodes < 1:
        parser.error("episodes must be positive")


def main(argv=None, *, preset=None):
    """A fixed-task adapter may supply (experiment name, category, task)."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_recording_options(parser)
    if preset:
        parser.set_defaults(experiment_name=preset[0])
    args = parser.parse_args(argv)
    check_options(parser, args)
    return collect_batch(parser, args, preset=preset)


def collect_batch(parser, args, *, preset=None):
    try:
        value = args.experiment_name
        if value is None:
            value = input(
                "实验名称：" if args.output_dir else "实验名称（默认放在 datasets/）或完整实验目录："
            )
        root = experiment_directory(value, args.output_dir)
    except (KeyboardInterrupt, EOFError):
        print("\n【启动取消】未连接设备。", flush=True)
        return 1
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    args.output_dir, args.experiment_name = str(root.parent), root.name
    print(f"实验目录：{root}", flush=True)
    resume = root.exists()
    if resume:
        if getattr(args, "prompt_json", None) is not None:
            parser.error("该批次已存在，续采沿用原计划，请不要传入新 Prompt")
        try:
            plan = load_task_plan(root / "task_plan.json", BASE)
            committed, remaining, pending = inspect_progress(root, plan)
            completed = len(committed)
            previous = json.loads((root / "batch.json").read_text())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"同名批次无法安全续采，未连接设备：{exc}")
        if plan.get("prompt_mode") not in (None, "quota_grouped", "quota_shuffled", "quota_appended"):
            parser.error("不支持该采集计划类型，未连接设备")
        if previous.get("seconds_per_episode") != args.seconds:
            parser.error("续采的 --seconds 与原批次不同，请沿用原设置")
        if args.episodes is not None and args.episodes != len(plan["episodes"]):
            parser.error("续采的 --episodes 与原计划总数不同")
        if preset and any(row["task"] != preset[2] for row in plan["episodes"]):
            parser.error("原批次的 Prompt 与指定任务不同，未连接设备")
        print(
            f"【续采】已保存 {completed}/{len(plan['episodes'])} 回合；原计划：{root / 'task_plan.json'}",
            flush=True,
        )
        if pending:
            print(f"【续采】第 {pending} 回合留有 .partial，将保留为未提交尝试后重录。", flush=True)
        if completed == len(plan["episodes"]):
            print("【已完成】计划中的所有回合均已提交，不覆盖现有数据。", flush=True)
            return 0
        print(
            f"【续采】下一回合：{remaining[0]}；Prompt: {plan['episodes'][remaining[0] - 1]['task']}",
            flush=True,
        )
    else:
        try:
            if getattr(args, "prompt_json", None) is not None:
                categories = json.loads(args.prompt_json)
                if (
                    preset
                    or not isinstance(categories, list)
                    or not all(
                        isinstance(c, dict)
                        and isinstance(c.get("name"), str)
                        and isinstance(c.get("task"), str)
                        and "count" in c
                        for c in categories
                    )
                ):
                    raise ValueError("Prompt 数组格式不符或与预设冲突")
                plan = make_prompt_plan(root.name, categories)
                for c in plan["prompt_categories"]:
                    print(c["name"], c["task"], c["count"], flush=True)
                if not args.dry_run and input("确认以上配额，输入 CONFIRM 继续：").strip() != "CONFIRM":
                    return 1
            elif preset:
                _, category, task = preset
                plan = make_prompt_plan(
                    root.name, [{"name": category, "task": task, "count": args.episodes or 50}]
                )
                print(f"任务：{category}；Prompt: {task}；保留 {len(plan['episodes'])} 回合。", flush=True)
            else:
                plan = input_prompt_plan(root.name)
            if args.episodes is not None and args.episodes != len(plan["episodes"]):
                parser.error("--episodes 与各类配额之和不一致；请删除 --episodes 或输入一致的配额")
        except (KeyboardInterrupt, EOFError):
            print("\n【启动取消】未完成 Prompt 设置，未连接设备。", flush=True)
            return 1
        except ValueError as exc:
            parser.error(str(exc))
    return launch(parser, args, plan, resume=resume)


def launch(parser, args, plan, *, resume=False):
    print(
        f"本实验跟随配置：{args.follow_mode}；目标处理：{args.target_processing}（首次 ALIGN 后生效）。",
        flush=True,
    )
    if args.dry_run:
        print("预览完成；正式采集时删除 --dry-run。", flush=True)
        return 0
    if args.calibrate_grippers:
        from tools.calibrate_grippers import main as calibrate_grippers

        print("【Calibration】先标定主臂夹爪端点；输入 SAVE 保存成功后才进入采集。", flush=True)
        try:
            saved = calibrate_grippers(setup_logging=False)
        except (KeyboardInterrupt, EOFError):
            print("\n【启动取消】标定已取消，未启动采集。", flush=True)
            return 1
        except (OSError, ValueError) as exc:
            parser.error(f"夹爪标定失败，未启动采集：{exc}")
        if not saved:
            print("【启动取消】本次标定未保存，未启动采集。", flush=True)
            return 1
    else:
        print("【Calibration】沿用已有主臂夹爪端点标定；如需重做，请加 --calibrate-grippers。", flush=True)
    command = ["--seconds", str(args.seconds)]
    if resume:
        path = Path(args.output_dir) / args.experiment_name / "task_plan.json"
        command.extend(["--resume", "--task-plan", str(path)])
    if plan.get("prompt_mode") == "manual_after_recording":
        command.append("--prompt-after-recording")
    if args.preview:
        command.append("--preview")
    for name in ("follow_mode", "target_processing", "start_pose", "output_dir", "experiment_name"):
        value = getattr(args, name)
        if value is not None:
            command.extend(["--" + name.replace("_", "-"), value])
    return run_recorder(command, plan=None if resume else plan)


def run_recorder(argv, *, plan):
    # Keep hardware imports and log creation out of --help, --dry-run and completed batches.
    from tools.runtime import setup

    setup("record")
    import record_rgbd

    return record_rgbd.main(argv, plan=plan) or 0
