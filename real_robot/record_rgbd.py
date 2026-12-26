import time
import argparse
import fcntl
from datetime import datetime
import logging
import re
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from tools.runtime import setup, progress

setup("record" if __name__ == "__main__" else None)

import numpy as np
from piper_dual import (
    PiperFollowerConfig,
    PiperLeaderConfig,
    PiperLeader,
)
import json
from tools.rgbd import make_cameras
from tools.live_preview import LivePreview
from tools.episode_storage import EpisodeStorage
from tools.batch_resume import (
    inspect_progress,
    archive_pending,
    next_attempt,
    mark_refilled,
    config_mismatch,
)
from tools.calibrate_grippers import apply_calibration, FILE as GRIPPER_CALIBRATION_FILE
from tools.capture_follower import CaptureFollower, last_pair_command
from tools.teleop_reset import (
    prepare_teleop_episode,
    save_while_following,
    consume_input,
    recording_stop_requested,
    review_episode,
    prompt_after_recording,
)
from tools.task_plan import load_task_plan, validate_task_plan, describe_task, print_task_prompt
from tools.teleop_target import TeleopTarget, settings as teleop_settings
from tools.arm_parameters import snapshot as arm_parameter_snapshot
from tools.follow_mode import MODES, FollowModeSession, check_followers, confirm_position_mode_recovery
from tools.leader_feedback import LeaderFeedbackGuard
from tools.start_pose import (
    load_reference,
    prepare_episode,
    PreparationNotReady,
    AlignmentStopped,
    ALIGN_JOINT_SPEED,
    ALIGN_GRIPPER_SPEED,
)
from tools.action_soft_limit import EpisodeSoftLimitWarning
from tools.gripper_range import CAPTURE_FOLLOWER_RANGE_RAW, device_limit_raw

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

MOTOR_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]


def to_vector(d: dict) -> np.ndarray:
    return np.array([d[f"{name}.pos"] for name in MOTOR_NAMES], dtype=np.float32)


def finish_dataset(dataset):
    """Flush saved episodes before any interactive arm shutdown."""
    try:
        dataset.finalize()
        logger.info("数据写入已完成。")
    except Exception:
        logger.exception("数据收尾失败，请保留文件供检查。")
    finally:
        try:
            dataset.stop_image_writer()
        except Exception:
            logger.exception("图像写入器关闭失败。")


def read_control_step(follower1, leader1, follower2, leader2, action_mapper=None):
    if action_mapper is not None:
        master = np.concatenate([to_vector(leader1.get_action()), to_vector(leader2.get_action())])
        target = action_mapper(master)
        keys = [name + ".pos" for name in MOTOR_NAMES]
        actual1 = follower1.send_action(dict(zip(keys, target[:7])))
        actual2 = follower2.send_action(dict(zip(keys, target[7:])))
        state = np.concatenate(
            [to_vector(follower1.get_observation()), to_vector(follower2.get_observation())]
        )
        return state, np.concatenate([to_vector(actual1), to_vector(actual2)])
    action1 = leader1.get_action()
    if not np.isfinite(to_vector(action1)).all():
        raise RuntimeError("leader1 target is not finite")
    action1 = follower1.send_action(action1)
    action2 = leader2.get_action()
    if not np.isfinite(to_vector(action2)).all():
        raise RuntimeError("leader2 target is not finite")
    action2 = follower2.send_action(action2)
    obs1 = follower1.get_observation()
    obs2 = follower2.get_observation()
    return np.concatenate([to_vector(obs1), to_vector(obs2)]), np.concatenate(
        [to_vector(action1), to_vector(action2)]
    )


def main(argv=None, *, plan=None):
    # Share the station lock with live inference and standalone camera preview.
    lock_path = Path(__file__).resolve().parent / "tmp/deploy.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("设备已被取景、采集或真机评测占用。") from None
        return record(argv, plan=plan)


def record(argv=None, *, plan=None):
    parser = argparse.ArgumentParser(description="双臂RGB-D采集：回合之间通过主臂控制从臂归位")
    parser.add_argument(
        "--episodes",
        type=int,
        help="最终保留的回合数；重做不占名额；使用 --task-plan 时指定从 --plan-start 起采集多少项",
    )
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets",
        help="数据输出父目录；默认 real_robot/datasets，每次创建独立批次子目录",
    )
    parser.add_argument(
        "--experiment-name", help="固定批次目录名；可用中文、英文字母、数字、下划线和连字符"
    )
    parser.add_argument(
        "--resume", action="store_true", help="只在已存在的同名批次中按原计划续采，不覆盖已提交回合"
    )
    parser.add_argument("--task", help="所有回合共用的任务；与 --task-plan 二选一")
    parser.add_argument(
        "--prompt-after-recording", action="store_true", help="每回合录完选择保留后，人工输入 prompt 再保存"
    )
    parser.add_argument("--task-plan", help="每回合任务计划 JSON，路径须在本实验目录内")
    parser.add_argument(
        "--plan-start", type=int, default=1, help="从计划中的第几个回合开始（1起），用于分批或中断后续采"
    )
    parser.add_argument("--start-pose", help="加载起点参考文件，用于显示偏差；不触发返回动作")
    parser.add_argument(
        "--preview", action="store_true", help="打开三路RGB实时预览窗口；关闭窗口不停止采集"
    )
    parser.add_argument(
        "--follow-mode", choices=MODES, help="从臂官方模式：position_velocity 或 high_follow；默认读取配置"
    )
    parser.add_argument(
        "--target-processing",
        choices=("smooth", "direct"),
        help="smooth平滑并限制跟踪偏差；direct直接转发映射后的目标；默认读取配置",
    )
    args = parser.parse_args(argv)
    if args.seconds <= 0:
        parser.error("seconds must be positive")
    if args.experiment_name and not re.fullmatch(
        r"[A-Za-z0-9一-鿿][A-Za-z0-9一-鿿_-]*", args.experiment_name
    ):
        parser.error("实验名称须以中英文或数字开头，只能包含中英文、数字、_ 和 -")
    if args.resume and (
        not args.experiment_name or not args.task_plan or args.plan_start != 1 or args.episodes is not None
    ):
        parser.error(
            "--resume requires --experiment-name and --task-plan; omit --plan-start and --episodes"
        )
    if args.experiment_name and args.plan_start != 1:
        parser.error("Named batches require a full plan starting at episode 1; use --resume instead")
    if plan is not None and args.task_plan:
        parser.error("Specify only one task plan")
    if (plan is not None or args.task_plan) and args.task:
        parser.error("--task and --task-plan cannot be combined")
    if args.prompt_after_recording and args.task:
        parser.error("--prompt-after-recording cannot be combined with --task")
    if plan is not None or args.task_plan:
        try:
            if plan is None:
                plan = load_task_plan(args.task_plan, Path(__file__).resolve().parent)
            else:
                validate_task_plan(plan)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"Invalid task-plan: {exc}")
        if plan.get("prompt_mode") == "manual_after_recording":
            args.prompt_after_recording = True
        if (
            plan.get("prompt_mode") in ("quota_shuffled", "quota_grouped", "quota_appended")
            and args.prompt_after_recording
        ):
            parser.error("配额计划不能使用 --prompt-after-recording；每回合须按预定 prompt 采集")
    if not args.resume and args.experiment_name and plan and plan.get("experiment") != args.experiment_name:
        parser.error("Named batch and task-plan experiment names differ")
    if args.episodes is not None and args.episodes < 1:
        parser.error("episodes must be positive")
    if (
        args.experiment_name
        and plan
        and args.episodes is not None
        and args.episodes != len(plan["episodes"])
    ):
        parser.error("Named batches require the full task plan; omit --episodes or use the plan total")
    if not plan and args.plan_start != 1:
        parser.error("--plan-start requires --task-plan")
    if plan and not 1 <= args.plan_start <= len(plan["episodes"]):
        parser.error("plan-start is outside the task-plan")
    selected_plan = plan["episodes"][args.plan_start - 1 :] if plan else None
    if selected_plan and args.episodes is not None:
        if args.episodes > len(selected_plan):
            parser.error("episodes exceeds remaining task-plan entries")
        selected_plan = selected_plan[: args.episodes]
    try:
        import pyrealsense2  # noqa: F401
        import h5py  # noqa: F401
    except (ImportError, OSError) as exc:
        parser.error(f'RGB-D依赖不可用：{exc}。请在本实验环境中安装 python -m pip install -e ".[rgbd]"')
    reference = None
    if args.start_pose:
        path = Path(args.start_pose).resolve()
        if not path.is_relative_to(Path(__file__).resolve().parent):
            parser.error("start-pose must be under the experiment directory")
        reference = load_reference(path)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and not output_dir.is_dir():
        parser.error(f"输出目录不是文件夹：{output_dir}")
    batch_name = args.experiment_name or datetime.now().strftime("dual_piper_%Y%m%d_%H%M%S_%f")
    root_path = output_dir / batch_name
    ROOT = str(root_path)
    if root_path.is_symlink():
        parser.error(f"Batch path must not be a symlink: {root_path}")
    if args.resume and (
        not root_path.is_dir() or not plan or Path(args.task_plan).resolve() != root_path / "task_plan.json"
    ):
        parser.error("No matching experiment task plan at the selected batch path")
    if not args.resume and root_path.exists():
        parser.error(f"Batch already exists; use --resume for an unfinished experiment: {root_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (output_dir / f".{batch_name}.capture.lock").open("a+")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        parser.error(f"This experiment is already being collected: {root_path}")
    resumed = 0
    if args.resume:
        try:
            committed, remaining, partial = inspect_progress(root_path, plan)
            resumed = len(committed)
            previous = json.loads((root_path / "batch.json").read_text())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            lock_file.close()
            parser.error(f"Cannot safely resume the saved batch: {exc}")
        if previous.get("seconds_per_episode") != args.seconds:
            lock_file.close()
            parser.error("The recording seconds differ from the original batch")
        if resumed == len(plan["episodes"]):
            print(f"【已完成】{root_path} 已提交全部 {resumed} 回合；不会覆盖。", flush=True)
            lock_file.close()
            return 0
        selected_plan = plan["episodes"]
        print(f"【续采】已提交 {resumed}/{len(selected_plan)}；下一回合 {remaining[0]}。", flush=True)
        if partial:
            print(
                "【续采】发现未提交的 .partial；将在连接设备前保留到 rejected/ 并重录该回合。", flush=True
            )
    print(
        f"本次实验名称：{args.experiment_name or (plan or {}).get('experiment', 'dual_piper')}", flush=True
    )
    print(f"本次数据输出目录：{ROOT}", flush=True)
    cfg = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
    teleop_options = dict(cfg.get("teleop", {}))
    if args.follow_mode is not None:
        teleop_options["follow_mode"] = args.follow_mode
    if args.target_processing is not None:
        teleop_options["enabled"] = args.target_processing == "smooth"
    teleop_cfg = teleop_settings(teleop_options)
    cfg["teleop"] = teleop_cfg
    cfg["follower_gripper_range_raw"] = {
        "follower1": CAPTURE_FOLLOWER_RANGE_RAW,
        "follower2": CAPTURE_FOLLOWER_RANGE_RAW,
    }
    marker_path = Path(__file__).resolve().parent / "state" / "high_follow_recovery.json"
    FPS = cfg["fps"]
    EPISODE_TIME_S = args.seconds
    NUM_EPISODES = len(selected_plan) if plan else (args.episodes or 5)
    if args.resume:
        original = json.loads((root_path / "capture_config.json").read_text())
        calibration_path = Path(GRIPPER_CALIBRATION_FILE)
        current_calibration = (
            json.loads(calibration_path.read_text()) if calibration_path.exists() else None
        )
        mismatch = config_mismatch(original, cfg, current_calibration)
        if mismatch:
            lock_file.close()
            parser.error(f"Capture configuration changed: {mismatch}; do not mix incompatible data")
    default_task = args.task or "Dual-arm pick and place"
    print("采集流程：设置主臂起点 → 从臂对齐 → 录制。回合之间通过主臂控制从臂归位。")
    print("样本确认、保存和准备时保持主从跟随，不录制数据；最后一回合确认保留后停止跟随，保持力矩。")
    print("每回合独立保存。请在工作台删除回合，续采时先补录缺号。")
    print(
        f"--seconds {EPISODE_TIME_S:g} 是单次录制上限；录制中按 Enter 提前结束，再按 Enter 保留，或 r+Enter 重做。q+Enter 放弃当前样本并退出。"
    )
    print(f"首次对齐速度：关节{ALIGN_JOINT_SPEED:g}、夹爪{ALIGN_GRIPPER_SPEED:g}归一化单位/秒。")
    print(
        f"本次跟随模式：{teleop_cfg['follow_mode']}；目标处理：{'smooth' if teleop_cfg['enabled'] else 'direct'}。"
    )
    print(f"本次从臂夹爪归一化满开=设备 {CAPTURE_FOLLOWER_RANGE_RAW} raw；旧 68000 raw 数据须单独处理。")
    print(
        "从臂各轴实测姿态首次进入各自软范围后逐轴监测动作：关节[-95,95]、夹爪[0,100]；已启动轴每次越界提示重采。"
    )
    print(
        "传输方式：电脑转发目标，主从使用独立CAN口；不是物理CAN直连。启动归位和首次ALIGN仍使用位置速度模式。"
    )
    if teleop_cfg["follow_mode"] == "high_follow":
        print(
            "首次对齐完成并按Enter开始时切到官方高跟随；30%等SDK速度比例在跟随阶段无效。退出不会自动复位或切回。"
        )
    if not teleop_cfg["enabled"]:
        print("direct直接转发映射后的目标；不做目标平滑、软件速度/加速度限幅或关节跟踪偏差限幅。")
    if reference is not None:
        print("已加载起点参考，用于显示实际姿态偏差。从臂将对齐本次设置的主臂位置。")
    try:
        if not confirm_position_mode_recovery(marker_path, ask=input):
            raise SystemExit(
                "【启动取消】未收到 POSITION_READY，尚未连接相机或机械臂。请先完成位置速度模式恢复，再重新运行并输入 POSITION_READY；未删除恢复提醒。"
            )
        print("连接后从臂会上力矩并移动到初始位；请确认路径空旷、夹爪无遗留物体。")
        if input("确认工作区和急停已准备好，输入 START 启动：").strip() != "START":
            raise SystemExit(
                "【启动取消】未收到 START，尚未连接相机或机械臂。需要采集时重新运行，完成现场确认后输入 START。"
            )
    except EOFError:
        lock_file.close()
        raise SystemExit(
            "【启动取消】终端输入已关闭，尚未连接相机或机械臂。请在可交互终端中重新运行并按提示确认。"
        ) from None
    except BaseException:
        lock_file.close()
        raise
    cfg["episode_preparation"] = {
        "method": "continuous_teleop",
        "start_pose_check": "informational deviation; fresh stable feedback required",
    }
    cfg["first_preparation"] = {
        "method": "master_pose_then_align",
        "joint_speed": ALIGN_JOINT_SPEED,
        "gripper_speed": ALIGN_GRIPPER_SPEED,
        "speed_units": "normalized units/s",
    }
    cfg["episode_handoff"] = {"method": "continuous_mapping_from_first_alignment", "absolute_action": True}
    cfg["leader_feedback"] = {
        "targets": "last received teaching joint/gripper targets in this connection",
        "link_query": "0x472 motor 1 limits -> 0x473 response",
        "query_interval_s": LeaderFeedbackGuard.QUERY_INTERVAL_S,
        "link_timeout_s": LeaderFeedbackGuard.LINK_TIMEOUT_S,
        "on_link_loss": "reject targets; require new teaching data after recovery",
    }
    cams = make_cameras(cfg)
    arms = []
    active_episode = None
    dataset = depth = None
    controller = None
    leader_guard = None
    preview = None
    web_preview = LivePreview(cams)
    try:
        # Open all six streams before any motor is initialized.
        for cam in cams.values():
            cam.connect()
        for cam in cams.values():
            cam.async_read()
        web_preview.update("准备采集")
        web_preview.start()
        if args.preview:
            from tools.camera_preview import CameraPreview

            preview = CameraPreview(cams, cfg["width"], cfg["height"])
            preview.start()
        features = {
            "observation.state": {"dtype": "float32", "shape": (14,)},
            "action": {"dtype": "float32", "shape": (14,)},
            **{name: {"dtype": "video", "shape": (3, cfg["height"], cfg["width"])} for name in cams},
        }
        if not args.resume:
            root_path.mkdir()
            (root_path / "episodes").mkdir()
            (root_path / "batch.json").write_text(
                json.dumps(
                    {
                        "format": "piper_episode_batch_v1",
                        "requested_episodes": NUM_EPISODES,
                        "action_space": "joint_absolute",
                        "experiment": args.experiment_name or (plan or {}).get("experiment", "dual_piper"),
                        "seconds_per_episode": EPISODE_TIME_S,
                        "task": "per-episode; see task_plan.json" if plan else default_task,
                        "episode_review": "keep before commit; redo same task; rejected attempts excluded",
                        "prompt_mode": "manual_after_recording"
                        if args.prompt_after_recording
                        else (plan or {}).get("prompt_mode", "predefined"),
                        **(
                            {
                                "plan_start": args.plan_start,
                                "plan_count": NUM_EPISODES,
                                "split": plan.get("split"),
                            }
                            if plan
                            else {}
                        ),
                        "episode_layout": "episodes/episode_XXXXXX (1-based); each contains local episode_index=0",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            if plan:
                (root_path / "task_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
            (root_path / "capture_config.json").write_text(json.dumps(cfg, indent=2))
            session_path = root_path
            remaining = list(range(1, NUM_EPISODES + 1))
            attempt = 1
        else:
            sessions = root_path / "sessions"
            sessions.mkdir(exist_ok=True)
            session_number = 1
            while (sessions / f"run_{session_number:04d}").exists():
                session_number += 1
            session_path = sessions / f"run_{session_number:04d}"
            session_path.mkdir()
            (session_path / "capture_config.json").write_text(json.dumps(cfg, indent=2))
            if partial:
                archive_pending(root_path, partial)
            attempt = next_attempt(root_path, remaining[0])
        mode_session = FollowModeSession(
            teleop_cfg,
            marker_path,
            session_path / "following_mode.json",
            cfg.get("control", {}).get("hz", 27),
        )
        follower1 = CaptureFollower(
            PiperFollowerConfig(
                id="follower1",
                port="can_follower1",
                motion_speed_percent=teleop_cfg["sdk_speed_percent"],
                gripper_range_raw=CAPTURE_FOLLOWER_RANGE_RAW,
            )
        )
        arms.append(follower1)
        leader1 = PiperLeader(PiperLeaderConfig(id="leader1", port="can_leader1"))
        arms.append(leader1)
        follower2 = CaptureFollower(
            PiperFollowerConfig(
                id="follower2",
                port="can_follower2",
                motion_speed_percent=teleop_cfg["sdk_speed_percent"],
                gripper_range_raw=CAPTURE_FOLLOWER_RANGE_RAW,
            )
        )
        arms.append(follower2)
        leader2 = PiperLeader(PiperLeaderConfig(id="leader2", port="can_leader2"))
        arms.append(leader2)
        gripper_calibration = apply_calibration([leader1, leader2])
        if gripper_calibration is not None:
            cfg["leader_gripper_calibration"] = gripper_calibration
            (session_path / "capture_config.json").write_text(json.dumps(cfg, indent=2))
            logger.info(
                "【Calibration】已加载主臂夹爪端点标定：%s；保存时间：%s",
                GRIPPER_CALIBRATION_FILE,
                gripper_calibration.get("created_at", "未记录"),
            )
            for port, endpoints in gripper_calibration["ports"].items():
                logger.info(
                    "【Calibration】%s：闭合原始值=%s，张开原始值=%s",
                    port,
                    endpoints["closed_raw"],
                    endpoints["open_raw"],
                )
            logger.info(
                "【Calibration】主臂标定满开=100；从臂采集满开目标=100000 raw（设备行程核对随后执行）"
            )
        else:
            logger.warning(
                "【Calibration】未找到 %s，当前使用驱动默认夹爪范围；"
                "如需测量主臂端点，退出后运行 python tools/calibrate_grippers.py。",
                GRIPPER_CALIBRATION_FILE,
            )
        logger.info("正在连接机械臂……")
        follower1.connect()
        leader1.connect()
        follower2.connect()
        leader2.connect()
        for follower in (follower1, follower2):
            device_max = device_limit_raw(follower.bus.piper, follower.port)
            if device_max < CAPTURE_FOLLOWER_RANGE_RAW:
                raise RuntimeError(
                    f"{follower.id}: 设备报告夹爪上限 {device_max} raw，低于采集映射 "
                    f"{CAPTURE_FOLLOWER_RANGE_RAW} raw；停止采集"
                )
            logger.info(
                "【Calibration】%s：归一化满开=%s raw，设备报告上限=%s raw",
                follower.id,
                CAPTURE_FOLLOWER_RANGE_RAW,
                device_max,
            )
        leader_guard = LeaderFeedbackGuard((leader1, leader2))
        leader_guard.start()
        try:
            parameters = arm_parameter_snapshot((follower1, follower2))
            (session_path / "arm_parameters.json").write_text(json.dumps(parameters, indent=2))
            logger.info("从臂底层参数快照：%s", session_path / "arm_parameters.json")
        except Exception:
            logger.exception("读取从臂底层参数失败；不更改固件参数，采集仍可继续")
        logger.info(
            "CAN连接已打开；首次请轻动两只主臂及夹爪，再摆好起点保持静止。静止时保留示教目标，通过只读查询检查链路。"
        )
        logger.info("每回合独立保存3路RGB和3路原始深度，批次目录：%s", ROOT)

        def read_follower_feedback():
            stamps = []
            for arm in (follower1, follower2):
                for get in (arm.bus.piper.GetArmJointMsgs, arm.bus.piper.GetArmGripperMsgs):
                    stamp = get().time_stamp
                    age = time.time() - stamp
                    stamps.append(stamp)
                    if not 0 <= age <= 0.5:
                        raise PreparationNotReady(f"{arm.id}: {get.__name__} 反馈过期，age={age:.3f}s")
            return np.concatenate(
                [to_vector(follower1.get_observation()), to_vector(follower2.get_observation())]
            ), stamps

        def read_pair_feedback():
            state, stamps = read_follower_feedback()
            leader_guard.check()
            return (
                state,
                np.concatenate([to_vector(leader1.get_action()), to_vector(leader2.get_action())]),
                stamps,
            )

        def read_pair():
            state, action, _ = read_pair_feedback()
            return state, action

        def send_alignment_target(target):
            for i, arm in enumerate((follower1, follower2)):
                enabled = arm.bus.piper.GetArmEnableStatus()
                if len(enabled) != 6 or not all(enabled):
                    raise RuntimeError(f"{arm.id}: 未全部使能，对齐停止")
            follower1.send_action(dict(zip([n + ".pos" for n in MOTOR_NAMES], target[:7])))
            follower2.send_action(dict(zip([n + ".pos" for n in MOTOR_NAMES], target[7:])))

        trace_start = 0
        handoff_metadata = None

        def make_step(mapper):
            shaper = TeleopTarget(mapper.target, teleop_cfg)
            previous_tick = None

            def step():
                nonlocal previous_tick
                # Continuous reset/saving also needs the same live feedback guard.
                state, leader, _ = read_pair_feedback()
                check_followers((follower1, follower2))
                raw = mapper(leader)
                now = time.monotonic()
                dt = 1 / cfg["control"]["hz"] if previous_tick is None else now - previous_tick
                command = shaper.step(raw, state, dt)
                if not mode_session.activated:
                    if not np.allclose(command, mapper.target, rtol=0, atol=1e-5):
                        raise RuntimeError("首个跟随目标不连续，拒绝切换模式")
                    mode_session.activate((follower1, follower2), mapper.target, state)
                    logger.info(
                        "首次对齐完成，发送跟随模式 %s；目标处理 %s",
                        teleop_cfg["follow_mode"],
                        mode_session.report["target_processing"],
                    )
                keys = [name + ".pos" for name in MOTOR_NAMES]
                actual1 = follower1.send_action(dict(zip(keys, command[:7])))
                actual2 = follower2.send_action(dict(zip(keys, command[7:])))
                actual = np.concatenate([to_vector(actual1), to_vector(actual2)])
                if not np.allclose(actual, command, rtol=0, atol=1e-5):
                    raise RuntimeError("Follower clipped the shaped command; stopped sending")
                mode_session.sent()
                previous_tick = now
                return state, actual, raw

            return step

        cursor = 0
        episode = remaining[cursor] - 1
        category_saved = {}
        if args.resume:
            for n in committed:
                item = selected_plan[n - 1]
                category = item.get("prompt_category")
                if category:
                    category_saved[category] = category_saved.get(category, 0) + 1
        announced_category = None
        while cursor < len(remaining):
            task_item = selected_plan[episode] if plan else None
            task_desc = task_item["task"] if task_item else default_task
            if args.prompt_after_recording:
                task_desc = "[PENDING MANUAL PROMPT]"
            web_episode = dict(
                episode=episode + 1,
                total=NUM_EPISODES,
                limit=EPISODE_TIME_S,
                task="录制后填写" if args.prompt_after_recording else task_desc,
            )
            web_preview.update("准备回合", **web_episode)
            task_prompt = f"\n【本回合任务】Episode {episode + 1}/{NUM_EPISODES}"
            if task_item:
                task_prompt += f"（计划第 {task_item['episode']} 回合）：{describe_task(task_item)}"
            task_prompt += f"；第 {attempt} 次尝试"
            if task_item and task_item.get("prompt_category"):
                category = task_item["prompt_category"]
                quota = sum(item.get("prompt_category") == category for item in selected_plan)
                if category != announced_category:
                    if announced_category is not None:
                        print(f"\n【场景需要切换】上一场景为「{announced_category}」。", flush=True)
                    else:
                        print("\n【当前采集场景】", flush=True)
                    print(
                        f"请布置场景「{category}」；本次需保留 {quota} 条。\nPrompt: {task_desc}\n布置完成后，在准备页按 Enter 开始；此时尚未录制。",
                        flush=True,
                    )
                    announced_category = category
                task_prompt += (
                    f"\n场景：{category}；本次采集区间已保留 {category_saved.get(category, 0)}/{quota} 条"
                )
            task_prompt += (
                "\nPrompt：录制结束后人工填写。" if args.prompt_after_recording else f"\nTask: {task_desc}"
            )
            print_task_prompt("按以上任务布置场景，等待就绪提示后按 Enter 开始。", task_prompt)
            active_episode = EpisodeStorage(root_path, episode + 1)

            def open_episode_files():
                active_episode.open(cfg, features, cams)

            if controller is not None:
                print(f"【准备回合文件】Episode {episode + 1}/{NUM_EPISODES}，主从仍保持跟随。", flush=True)
                save_while_following(open_episode_files, controller)
            else:
                open_episode_files()
            dataset, depth = active_episode.dataset, active_episode.depth
            episode_path = active_episode.pending
            if controller is not None:
                controller, reference, start_record = prepare_teleop_episode(
                    controller,
                    read_pair_feedback,
                    reference,
                    episode,
                    NUM_EPISODES,
                    handoff_metadata=handoff_metadata,
                    task_prompt=task_prompt,
                )
            else:
                controller, reference, start_record = prepare_episode(
                    make_step,
                    read_pair,
                    reference,
                    session_path / "start_pose.json",
                    cfg.get("control", {}),
                    episode,
                    NUM_EPISODES,
                    send_alignment_target,
                    read_command=lambda: last_pair_command((follower1, follower2)),
                    read_sample=read_pair_feedback,
                    task_prompt=task_prompt,
                )
            handoff_metadata = start_record.get("handoff", handoff_metadata)
            start_record["attempt"] = attempt
            if task_item:
                start_record["task_plan"] = task_item
            (episode_path / "episode_start.json").write_text(json.dumps(start_record, indent=2))
            (episode_path / "start_pose.json").write_text(json.dumps(reference, indent=2))
            # The Enter used to start this episode must not immediately stop it.
            consume_input()
            depth.begin(0)
            frame_ticks = []
            soft_limit_warning = EpisodeSoftLimitWarning()
            print_task_prompt(
                f"【开始采集】Episode {episode + 1}/{NUM_EPISODES}，最多 {EPISODE_TIME_S:g} 秒。现在开始示教；完成后按 Enter 结束，再选择保留或重做，q+Enter 放弃并退出。",
                task_prompt,
            )
            start_time = time.monotonic()
            web_preview.update("录制中", started=start_time, **web_episode)
            last_progress = -1
            end_reason = "time_limit"
            try:
                while (time.monotonic() - start_time) < EPISODE_TIME_S:
                    controller.ping()
                    loop_start = time.perf_counter()
                    images = {name: cam.async_read() for name, cam in cams.items()}
                    state, action, tick = controller.snapshot()
                    dataset.add_frame(
                        {"observation.state": state, "action": action, "task": task_desc, **images}
                    )
                    depth.append()
                    frame_ticks.append(tick)
                    armed_before = len(soft_limit_warning.armed_frames)
                    crossings = soft_limit_warning.observe(state, action, len(frame_ticks))
                    armed_now = len(soft_limit_warning.armed_frames)
                    if armed_now > armed_before:
                        progress()
                        print(
                            f"【软限位监测】Episode {episode + 1} 第{len(frame_ticks)}帧："
                            f"新增 {armed_now - armed_before} 轴开始监测，共 {armed_now}/14 轴。",
                            flush=True,
                        )
                    for name, value, low, high in crossings:
                        progress()
                        print(
                            f"【软限位警告】Episode {episode + 1} 第{len(frame_ticks)}帧：{name}={value:.3f}，"
                            f"允许[{low:g},{high:g}]；本回合请重新采集（结束后输入 r+Enter）。",
                            flush=True,
                        )
                    elapsed = time.monotonic() - start_time
                    if elapsed - last_progress >= 1:
                        progress(
                            f"【正在采集】Episode {episode + 1}/{NUM_EPISODES} | {elapsed:.1f}/{EPISODE_TIME_S:g} 秒 | 已记录 {len(frame_ticks)} 帧"
                        )
                        last_progress = elapsed
                    controller.ping()
                    if recording_stop_requested(task_prompt=task_prompt):
                        end_reason = "enter"
                        break
                    time.sleep(max(0.0, 1.0 / FPS - (time.perf_counter() - loop_start)))
            except BaseException:
                controller.stop()
                # An aborted attempt must not look like another committed episode trace.
                snapshot = controller.freeze_report(frame_ticks, start_tick=trace_start)
                controller.write_report(episode_path / "control_incomplete", frame_ticks, snapshot=snapshot)
                raise
            finally:
                progress()
            controller.check()
            snapshot = controller.freeze_report(frame_ticks, start_tick=trace_start)
            trace_start = snapshot["source_tick_stop"]
            web_preview.update("等待确认", elapsed=int(time.monotonic() - start_time), **web_episode)
            count = dataset.episode_buffer["size"]
            measured = count / max(time.monotonic() - start_time, 1e-9)
            print(
                f"【采集完成】Episode {episode + 1}/{NUM_EPISODES}，已记录 {count} 帧；结束方式：{end_reason}。",
                flush=True,
            )
            review = {
                "batch_episode": episode + 1,
                "attempt": attempt,
                "task": task_desc,
                "frames": count,
                "end_reason": end_reason,
                "decision": "pending",
                "soft_limit_warning": soft_limit_warning.report(),
            }
            review_prompt = task_prompt
            unarmed_axes = soft_limit_warning.report()["unarmed_axes"]
            if unarmed_axes:
                notice = (
                    "【软限位提示】本回合以下轴从未进入软范围，未对这些轴统计越界："
                    + ", ".join(unarmed_axes)
                    + "；其余轴已逐轴监测。请核对起点和动作记录。"
                )
                print(notice, flush=True)
                review_prompt += "\n" + notice
            if soft_limit_warning.violating_frames:
                warning_text = (
                    f"【软限位警告】本回合有 {soft_limit_warning.violating_frames} 帧动作越界，"
                    f"共 {sum(item['crossings'] for item in soft_limit_warning.axes.values())} 次越界，"
                    f"涉及 {', '.join(soft_limit_warning.axes)}；请按 r+Enter 重新采集。"
                )
                print(warning_text, flush=True)
                review_prompt += "\n" + warning_text
            if task_item:
                review["plan_episode"] = task_item["episode"]

            def save_attempt_report():
                report = controller.write_report(episode_path / "control", frame_ticks, snapshot=snapshot)
                logger.debug("Control timing: %s", report)
                (episode_path / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2))

            save_while_following(save_attempt_report, controller)
            decision = review_episode(controller, task_prompt=review_prompt)
            if decision not in ("keep", "redo"):
                raise ValueError(f"Unknown episode review decision: {decision}")
            review.update(decision=decision, reviewed_at=datetime.now().isoformat())
            if decision == "redo":
                print(
                    "【重做】本次不计入样本数；关闭文件后重新准备同一任务和方向。主从仍保持跟随。",
                    flush=True,
                )

                def reject_episode_files():
                    (episode_path / "review.json").write_text(
                        json.dumps(review, ensure_ascii=False, indent=2)
                    )
                    active_episode.reject(attempt)

                save_while_following(reject_episode_files, controller)
                print(f"【已排除】本次尝试留存于：{active_episode.rejected}", flush=True)
                attempt += 1
                continue
            if args.prompt_after_recording:
                task_desc = prompt_after_recording(controller)
                review["task"] = task_desc
                start_record["task"] = task_desc
                if task_item:
                    start_record["task_plan"] = dict(task_item, task=task_desc)
                start_record["prompt_mode"] = "manual_after_recording"
                print(f"【本回合 Prompt】{task_desc}", flush=True)
            web_preview.update("保存中", **web_episode)
            last_episode = cursor + 1 == len(remaining)
            continuing_teleop = not last_episode
            if not continuing_teleop:
                controller.stop()
            controller.check()
            if continuing_teleop:
                print(
                    "【正在保存】主臂仍控制从臂，可通过主臂归位。请等待下一回合准备提示；q+Enter或Ctrl+C停止跟随。",
                    flush=True,
                )
            else:
                print("【正在保存】已停止跟随，正在写入RGB视频和深度数据。", flush=True)

            def save_episode_files():
                (episode_path / "episode_start.json").write_text(
                    json.dumps(start_record, ensure_ascii=False, indent=2)
                )
                (episode_path / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2))
                active_episode.commit(count, task_desc)
                if args.resume:
                    mark_refilled(root_path, episode + 1)

            if continuing_teleop:
                save_while_following(save_episode_files, controller)
            else:
                save_episode_files()
            print(f"【保存完成】Episode {episode + 1}/{NUM_EPISODES}：{active_episode.root}", flush=True)
            logger.info(
                "Episode %s saved: %s RGB-D samples, measured %.1f FPS", episode + 1, count, measured
            )
            if task_item and task_item.get("prompt_category"):
                category = task_item["prompt_category"]
                category_saved[category] = category_saved.get(category, 0) + 1
                print(f"【场景计数】{category}：本次已保留 {category_saved[category]} 条", flush=True)
            if measured < FPS * 0.9:
                logger.warning("实际采集帧率低于设置值，转换数据时将使用真实采样时间。")
            cursor += 1
            if cursor < len(remaining):
                episode = remaining[cursor] - 1
                attempt = next_attempt(root_path, episode + 1)
        print(
            f"【全部完成】{NUM_EPISODES}个回合已保存，跟随已停止；保持当前位置和夹爪状态，保持力矩。",
            flush=True,
        )
    except KeyboardInterrupt:
        logger.info("已停止：已保存回合保留，未完成回合不计入正式数据。")
    except (AlignmentStopped, PreparationNotReady) as exc:
        logger.error("流程已停止：%s。已保存回合保留；不会继续发送或开始下一回合。", exc)
        raise SystemExit(2) from None
    finally:
        if controller is not None:
            controller.stop()
        if leader_guard is not None:
            leader_guard.stop()
        web_preview.close()
        if preview is not None:
            preview.close()
        try:
            if active_episode is not None:
                try:
                    active_episode.close()
                except BaseException:
                    logger.exception("未完成回合的写入器关闭失败，请保留.partial目录供检查。")
        finally:
            for cam in cams.values():
                try:
                    cam.disconnect()
                except Exception:
                    logger.exception("相机关闭失败")
            # Cleanup never adds release or parking commands.
            for arm in arms:
                try:
                    if arm.bus.is_connected:
                        arm.bus.disconnect(disable_torque=False)
                except Exception:
                    logger.exception("机械臂软件连接关闭失败")
            logger.warning("已停止发送并断开软件连接。从臂保持力矩，请按现场规程停机。")
            lock_file.close()
            if marker_path.exists():
                logger.warning(
                    "本次可能已发送高跟随指令；下次启动归位前须按厂商流程恢复位置速度模式。程序不自动复位、卸力或切回。"
                )
        logger.info("数据集目录：%s", ROOT)


if __name__ == "__main__":
    main()
