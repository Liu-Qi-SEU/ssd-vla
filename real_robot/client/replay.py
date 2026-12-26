"""Validate a complete observation → prediction → decoded targets, without devices."""

from types import SimpleNamespace
import numpy as np

from geometry import link6
from ik import validated_poses
from manifest import TASKS
from motion import Flange
from transport import SPEC, evaluate, request


def replay(args):
    meta = request(args.port)
    if (
        meta.get("task_id") != args.task
        or meta.get("step") != args.step
        or meta.get("dataset") != TASKS[args.task]["dataset"]
        or any(meta.get(k) != v for k, v in SPEC.items())
    ):
        raise ValueError("服务任务、权重或动作协议不匹配")
    with np.load(args.sample, allow_pickle=False) as data:
        images = {key: data[key] for key in SPEC["cameras"]}
        joints = data["joints"]
        prompt = args.prompt or str(data["prompt"].item())
    state = link6(joints, Flange, commanded=False, allow_outside_feedback=True)
    options = SimpleNamespace(task=prompt, mode="recorded", port=args.port)
    result = evaluate(options, meta, (images, state, None, {}))
    poses = validated_poses(Flange, joints, result)
    if args.horizon is not None:
        from motion import JointTarget, FlangeWorkspace
        from onsite import inspect_prediction, ik_summary, show_preview

        inspect_prediction(joints, result, FlangeWorkspace(), args.horizon, JointTarget(joints), None)
        if result["issues"]:
            raise ValueError(f"推理已完成，规划未通过：{result['issues']}")
        print(ik_summary(result))
        show_preview(joints, result, (0, 1), Flange)
    print(
        f"{args.task.upper()} · {prompt} · {poses.shape[0]}×{poses.shape[1]} · "
        f"{meta['inference_steps']} 轮 · {result['inference_s']:.3f}s · 回放通过，未连接设备"
    )
    return result
