"""Bounded link6 IK for Piper SDK 0.6.2. All lengths in metres."""

import numpy as np
from joint_scale import RAW_LOW, RAW_HIGH, model_to_piper, piper_to_model
from geometry import rpy_matrix, check_decoding, rotation_matrix

LO, HI = np.deg2rad(np.stack([RAW_LOW, RAW_HIGH]) / 1000)
MAX_POSITION_MM = 1.5
MAX_ROTATION_RAD = 0.015
MAX_STEP_DEG = 6.0
PLANNING_WINDOWS = (5, 15, 25)
FLANGE_WINDOWS = range(1, 26)


def planning_windows(fk):
    return FLANGE_WINDOWS if getattr(fk, "extrapolate_joint_feedback", False) is True else PLANNING_WINDOWS


# Planning preference for small near-straight wrist moves, not an encoder limit.
WRIST_BRANCH_RAD = np.deg2rad(0.5)


class FoldedPitchError(ValueError):
    """The SDK cannot unambiguously represent this training orientation."""


class ResidualError(ValueError):
    def __init__(self, mm, rad):
        self.mm, self.rad = float(mm), float(rad)
        super().__init__(
            f"逆解残差 {mm:.4f} mm / {rad:.5f} rad（上限 {MAX_POSITION_MM} mm / {MAX_ROTATION_RAD} rad）"
        )


def failed_attempt(point, lead, exc):
    info = dict(point=point, wrist_lead=lead, reason=str(exc))
    if isinstance(exc, ResidualError):
        info.update(position_mm=exc.mm, rotation_rad=exc.rad)
    if isinstance(exc, FoldedPitchError):
        info["folded_pitch"] = True
    return info


class ArmPlanError(ValueError):
    """Keep failed attempts separate from a complete, executable trajectory."""

    def __init__(self, arm, attempts):
        self.arm = f"follower{arm}"
        self.attempts = attempts
        first = attempts[0]
        message = f"第 {first['point']} 点 {self.arm} {first['reason']}"
        if len(attempts) > 1:
            points = sorted({a["point"] for a in attempts[1:]})
            where = "、".join(map(str, points))
            message += f"。腕部前瞻重试 {len(attempts) - 1} 次，均未通过，失败点为第 {where} 点"
        super().__init__(message)


def chain(fk, q):
    t = np.eye(4)
    points = [np.zeros(3)]
    axes = []
    for a, alpha, theta, d in zip(fk._a, fk._alpha, q + fk._theta, fk._d):
        c, s = np.cos(theta), np.sin(theta)
        u, v = np.cos(alpha), np.sin(alpha)
        t = t @ np.array(
            [
                [c, -s, 0, a / 1000],
                [s * u, c * u, -v, -v * d / 1000],
                [s * v, c * v, u, u * d / 1000],
                [0, 0, 0, 1],
            ]
        )
        points.append(t[:3, 3])
        axes.append(t[:3, 2])
    return np.array(points), np.array(axes), t[:3, :3]


def bounded_step(j, error, lower, upper, *, damping=0.005):
    """Re-solve for the free joints when a wrist axis reaches a step bound."""
    h = j.T @ j + damping**2 * np.eye(6)
    b = j.T @ error
    x = np.zeros(6)
    active = np.zeros(6, int)
    for _ in range(32):
        free = active == 0
        direction = np.zeros(6)
        if free.any():
            direction[free] = np.linalg.solve(h[np.ix_(free, free)], (b - h @ x)[free])
        fraction = np.full(6, np.inf)
        pos = direction > 1e-12
        neg = direction < -1e-12
        fraction[pos] = (upper[pos] - x[pos]) / direction[pos]
        fraction[neg] = (lower[neg] - x[neg]) / direction[neg]
        k = fraction.argmin()
        x = np.clip(x + np.clip(fraction[k], 0, 1) * direction, lower, upper)
        if fraction[k] < 1:
            active[k] = 1 if pos[k] else -1
            continue
        # At an upper bound the objective gradient must be nonpositive.
        violation = active * (h @ x - b)
        if violation.max() <= 1e-12:
            return x
        active[violation.argmax()] = 0
    raise ValueError("关节约束求解未收敛")


def solve(
    fk, seed, pose, wrist=None, *, recover_joints=False, bounds=None, stabilize=False, prefer_short=False
):
    q = seed.copy()
    # T3 has its own physical joint contract. Legacy solvers retain LO/HI.
    base_lo, base_hi = getattr(fk, "target_bounds_rad", (LO, HI))
    lo, hi = base_lo, base_hi
    if bounds is not None or hasattr(fk, "target_bounds_rad"):
        if bounds is not None:
            lo, hi = np.maximum(base_lo, bounds[0]), np.minimum(base_hi, bounds[1])
        if not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
            raise ValueError("关节规划范围无效")
        # Project the solver iterate only. The step limit still starts at the
        # encoder position, including on the first point after a manual setup.
        q = np.clip(q, lo, hi)
        if np.max(abs(q - seed)) > np.deg2rad(MAX_STEP_DEG) + 1e-9:
            raise ValueError("没有符合单点 6 度步长限制的关节目标")
    # CalFK in the training SDK folds near-vertical poses to an exact ±90°
    # pitch and zero yaw. That lost orientation cannot reliably be inverted.
    if recover_joints and abs(np.sin(pose[4])) >= 0.9999:
        raise FoldedPitchError("训练坐标俯仰角接近 ±90°，无法可靠恢复腕部方向")
    goal = rpy_matrix(pose[3:6])
    # Standard Piper can trade J4 against J6 with almost no change in link6.
    # On X that changes the physical flange. Refine the training inverse to
    # numerical convergence, using continuity only to break ties. These are
    # solver weights, independent of the final residual and step limits.
    damping, wrist_weight = (5e-6, 2e-6) if recover_joints else (0.005, 0.01)
    if stabilize:
        wrist_weight = 0.008
    for _ in range(32):
        p, z, r = chain(fk, q)
        delta = pose[:3] - p[-1]
        dr = goal @ r.T
        angle = np.arccos(np.clip((np.trace(dr) - 1) / 2, -1, 1))
        mm = np.linalg.norm(delta) * 1000
        if (
            not recover_joints
            and mm <= 0.25
            and angle <= 0.003
            and (wrist is None or abs(q[3] - wrist) < 1e-4)
        ):
            break
        if angle > 0.4 or mm > 50:
            raise ValueError("单点末端跳变")
        w = (dr - dr.T)[[2, 0, 1], [1, 2, 0]] * 0.5
        j = np.vstack([np.cross(z, p[-1] - p[1:]).T, 0.1 * z.T])
        lower = np.maximum(-0.06, np.maximum(lo, seed - np.deg2rad(MAX_STEP_DEG)) - q)
        upper = np.minimum(0.06, np.minimum(hi, seed + np.deg2rad(MAX_STEP_DEG)) - q)
        err = np.r_[delta, 0.1 * w]
        if wrist is not None:
            j = np.vstack([j, [0, 0, 0, wrist_weight, 0, 0]])
            err = np.r_[err, wrist_weight * (wrist - q[3])]
        dq = bounded_step(j, err, lower, upper, damping=damping)
        nxt = q + dq
        if np.linalg.norm(nxt - q) < 1e-7:
            break
        q = nxt
    sdk = np.asarray(fk.CalFK(q)[-1])
    mm = np.linalg.norm(sdk[:3] - pose[:3] * 1000)
    angle = np.arccos(np.clip((np.trace(goal @ rpy_matrix(np.deg2rad(sdk[3:])).T) - 1) / 2, -1, 1))
    if not np.isfinite([mm, angle]).all():
        raise ValueError("逆解残差不是有限数值")
    if mm > MAX_POSITION_MM or angle > MAX_ROTATION_RAD:
        raise ResidualError(mm, angle)
    if np.max(abs(q - seed)) > np.deg2rad(MAX_STEP_DEG) + 1e-9:
        raise ValueError("单点关节跳变超过 6 度")
    if recover_joints and abs(q[4]) < np.deg2rad(0.01):
        raise ValueError("训练坐标 J5 接近 0°，无法可靠区分 J4 和 J6 对 Piper X 法兰的影响")
    if prefer_short and recover_joints and not stabilize and wrist is not None:
        # A noisy link6 target near a straight wrist can give large,
        # mutually cancelling J4/J6 turns on the real flange. Prefer a
        # short solution only when it fits the same target very closely.
        turns = np.rad2deg((q - seed)[[3, 5]])
        if abs(seed[4]) < np.deg2rad(5) and turns[0] * turns[1] < 0 and min(abs(turns)) > 0.5:
            alt, pos, rot = solve(fk, seed, pose, wrist, recover_joints=True, bounds=bounds, stabilize=True)
            if pos <= 0.1 and rot <= 0.001 and np.linalg.norm(alt - seed) < np.linalg.norm(q - seed):
                return alt, pos, rot
    return q, mm, angle


def validated_poses(fk, state, report):
    from geometry import link6

    initial = link6(
        state,
        fk,
        commanded=False,
        allow_outside_feedback=getattr(fk, "extrapolate_joint_feedback", False) is True,
    )
    observed = np.asarray(report["observed_eef_state"], float)
    if observed.shape != (14,) or not np.allclose(initial, observed, atol=1e-5, rtol=0):
        raise ValueError("起始反馈与模型观测不一致")
    poses, raw = [np.asarray(report[k], float) for k in ("decoded_eef_targets", "physical_eef_actions")]
    if any(x.shape != (25, 14) or not np.isfinite(x).all() for x in (poses, raw)):
        raise ValueError("无效轨迹")
    for i in [0, 7]:
        a = slice(i, i + 7)
        check_decoding(raw[:, a], poses[:, a], initial[a])
    if any(np.any((x[:, [6, 13]] < 0) | (x[:, [6, 13]] > 1)) for x in (raw, poses)):
        raise ValueError("夹爪越界")
    return poses


def first_waypoints(start, delta, parts):
    """Intermediate IK seeds only. Original decoded targets remain authoritative."""
    points = []
    for fraction in np.arange(1, parts) / parts:
        r = rpy_matrix(start[3:6]) @ rotation_matrix(delta[3:6] * fraction)
        rpy = np.arctan2([r[2, 1], -r[2, 0], r[1, 0]], [r[2, 2], np.hypot(r[0, 0], r[1, 0]), r[0, 0]])
        points.append(
            np.r_[start[:3] + fraction * delta[:3], rpy, start[6] + fraction * (delta[6] - start[6])]
        )
    return points


def segmented_arm_plan(fk, seed, start, targets, deltas, arm, bounds):
    """Retry numerical misses along the decoded path, keeping the original clock."""
    rows, errors, splits = [], [], {}
    for point, (goal, delta) in enumerate(zip(targets, deltas, strict=True), 1):
        try:
            try:
                q, mm, rad = solve(fk, seed, goal, bounds=bounds)
                errors.append([mm, rad])
            except ResidualError:
                if np.linalg.norm(delta[:3]) > 0.05 or np.linalg.norm(delta[3:6]) > 0.4:
                    raise ValueError("单点末端跳变")
                for parts in (2, 3, 4):
                    q, trial = seed, []
                    try:
                        for pose in [*first_waypoints(start, delta, parts), goal]:
                            q, mm, rad = solve(fk, q, pose, bounds=bounds)
                            trial.append([mm, rad])
                    except ResidualError:
                        continue
                    # Later frames in the recorded wrist turns exceed 6° on
                    # J6 only. Do not accept a new shoulder/elbow/wrist branch.
                    if point > 1 and np.max(abs(q[:5] - seed[:5])) > np.deg2rad(MAX_STEP_DEG) + 1e-9:
                        continue
                    errors.extend(trial)
                    splits[str(point)] = parts
                    break
                else:
                    raise
        except ValueError as exc:
            raise ArmPlanError(arm, [failed_attempt(point, 0, exc)]) from exc
        rows.append(q)
        seed, start = q, goal
    return rows, errors, splits


def plan(
    fk,
    state,
    report,
    *,
    horizon=25,
    continuous_wrist=False,
    bounds=None,
    controlled=(0, 1),
    prefer_short=False,
    left_j5_floor_rad=None,
    adaptive=False,
):
    report.pop("first_ik_segments", None)
    report.pop("ik_segments", None)
    poses = validated_poses(fk, state, report)
    if horizon not in planning_windows(fk) and not (
        adaptive and (continuous_wrist or getattr(fk, "model", None) == "piper_x") and 2 <= horizon <= 25
    ):
        raise ValueError("规划点数超出当前模型支持的范围")
    if controlled not in ((0, 1), (0,), (1,)) or (
        not continuous_wrist and controlled != (0, 1) and getattr(fk, "model", None) != "piper_x"
    ):
        raise ValueError("无效的末端控制臂选择")
    if left_j5_floor_rad is not None and (
        continuous_wrist
        or bounds is not None
        or horizon != 5
        or not 0 < left_j5_floor_rad <= np.deg2rad(0.5)
    ):
        raise ValueError("左 J5 稳定分支仅适用于五点 MOVE_J")
    if horizon < 25 or continuous_wrist:
        # Even outside a shorter receding horizon, reject corrupted action blocks.
        delta = np.asarray(report["physical_eef_actions"], float).reshape(25, 2, 7)
        if np.any(np.linalg.norm(delta[:, :, :3], axis=2) > 0.05) or np.any(
            np.linalg.norm(delta[:, :, 3:6], axis=2) > 0.4
        ):
            raise ValueError("整块检查发现单点末端跳变")
    extrapolate = getattr(fk, "extrapolate_joint_feedback", False) is True
    q = piper_to_model(state, allow_outside_joints=extrapolate).astype(float).reshape(2, 7)
    if not extrapolate:
        q[:, :6] = np.clip(q[:, :6], LO, HI)
    arms = []
    errors = []
    for i, seed in enumerate(q):
        # Validate both raw predictions above. The other arm stays in MOVE_J
        # and receives neither a pose nor a gripper command.
        if 1 - i not in controlled:
            arms.append(np.tile(seed, (horizon, 1)))
            continue
        targets = poses[:horizon, 7 * i : 7 * i + 7]
        arm_bounds = bounds
        if i == 0 and left_j5_floor_rad is not None:
            lower = LO.copy()
            lower[4] = left_j5_floor_rad
            arm_bounds = lower, HI
        try:
            trajectory, err = arm_plan(
                fk,
                seed[:6],
                targets,
                2 - i,
                continuous_wrist=continuous_wrist,
                bounds=arm_bounds,
                prefer_short=prefer_short,
                regularize=(
                    continuous_wrist
                    and prefer_short
                    and (adaptive or horizon == 15)
                    and abs(seed[4]) < np.deg2rad(5)
                ),
            )
        except ArmPlanError as failure:
            if not (
                extrapolate
                and not continuous_wrist
                and failure.attempts
                and all("rotation_rad" in t for t in failure.attempts)
            ):
                raise
            axes = slice(7 * i, 7 * i + 7)
            start = np.asarray(report["observed_eef_state"], float)[axes]
            deltas = np.asarray(report["physical_eef_actions"], float)[:horizon, axes]
            trajectory, err, splits = segmented_arm_plan(
                fk, seed[:6], start, targets, deltas, 2 - i, arm_bounds
            )
            if splits:
                report.setdefault("ik_segments", {})[failure.arm] = splits
                if "1" in splits:
                    report.setdefault("first_ik_segments", {})[failure.arm] = splits["1"]
        arms.append(np.column_stack([trajectory, targets[:, 6]]))
        errors.extend(err)
    command = model_to_piper(np.column_stack(arms)).astype(float)
    # model_to_piper already restored hardware order. A parked arm's columns
    # contain its observation, including any encoder values beyond the scale.
    low, high = getattr(fk, "target_bounds_normalized", (np.array([-100.0] * 6 + [0.0]), 100.0))
    for i in range(2):
        axes = slice(i * 7, i * 7 + 7)
        arm = command[:, axes]
        if i not in controlled:
            arm[:] = state[axes]
            continue
        if np.any(arm < low - 1e-4) or np.any(arm > high + 1e-4):
            raise ValueError("关节或夹爪目标越界")
        # Remove float32 roundoff only after rejecting real target violations.
        np.clip(arm, low, high, out=arm)
    return command, np.max(errors, axis=0).tolist()


def local_wrist_bounds(fk, initial, targets, bounds):
    """Keep the observed J5 branch on a small five-point motion.

    Standard link6 cannot identify J4 and J6 separately at J5=0. On Piper X
    they are not interchangeable. Do not invent a side at zero or push an
    already close wrist out to an arbitrary new pose. Leave larger motions to
    the existing solver. Every target must still pass the original checks.
    """
    j5 = initial[4]
    if bounds is None or len(targets) != 5 or not np.deg2rad(0.01) < abs(j5) < np.deg2rad(5):
        return None
    start = np.asarray(fk.CalFK(initial)[-1])
    r0 = rpy_matrix(np.deg2rad(start[3:]))
    for pose in targets:
        if np.linalg.norm(pose[:3] * 1000 - start[:3]) > MAX_POSITION_MM or np.trace(
            r0.T @ rpy_matrix(pose[3:6])
        ) < 1 + 2 * np.cos(0.02):
            return None
    lo, hi = np.array(bounds, dtype=float, copy=True)
    if j5 > 0:
        lo[4] = max(lo[4], min(j5, WRIST_BRANCH_RAD))
    else:
        hi[4] = min(hi[4], max(j5, -WRIST_BRANCH_RAD))
    return lo, hi


def arm_plan(
    fk, initial, targets, arm, *, continuous_wrist=False, bounds=None, prefer_short=False, regularize=False
):
    q = initial.copy()
    local = local_wrist_bounds(fk, initial, targets, bounds) if continuous_wrist and prefer_short else None
    # A one-second prefix often leaves the tiny five-point neighbourhood.
    # Penalize compensating J4/J6 turns without fixing J5 to either side.
    # Retain the same FK residual, physical packet and branch checks.
    rows = []
    errors = []
    for n, target in enumerate(targets):
        try:
            # The training FK has a different wrist from the physical Piper X.
            # Prefer continuity in the virtual wrist when mapping between them.
            q, mm, rad = solve(
                fk,
                q,
                target,
                q[3] if continuous_wrist else None,
                recover_joints=continuous_wrist,
                bounds=local if local is not None else bounds,
                stabilize=local is not None or regularize,
                prefer_short=prefer_short,
            )
        except ValueError as exc:
            failures = [failed_attempt(n + 1, 0, exc)]
            break
        rows.append(q)
        errors.append([mm, rad])
    else:
        return rows, errors
    if continuous_wrist or len(rows) < 2:
        raise ArmPlanError(arm, failures)
    # Near a straight wrist, J4 and J6 can compensate for each other.
    # Use only a soft J4 preference from future solved frames. Recheck every
    # original target and every step from the measured seed on each retry.
    for lead in range(1, min(5, len(rows))):
        q = initial.copy()
        trial = []
        err = []
        for k, target in enumerate(targets):
            wrist = rows[k + lead][3] if k < len(rows) - lead else None
            try:
                q, mm, rad = solve(fk, q, target, wrist, bounds=bounds)
            except ValueError as exc:
                failures.append(failed_attempt(k + 1, lead, exc))
                break
            trial.append(q)
            err.append([mm, rad])
        else:
            return trial, err
    raise ArmPlanError(arm, failures)
