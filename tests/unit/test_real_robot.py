"""Exercise the station boundary with synthetic observations and no CAN devices."""

import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2] / "real_robot"


@pytest.fixture
def station(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "client"))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    # The device and policy scripts normally run as separate CLI processes.
    names = {p.stem for p in (ROOT / "client").glob("*.py")} | {"manifest"}
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        import onsite
        import transport
        import server
        from geometry import link6

        monkeypatch.setattr(onsite, "BASE", tmp_path)
        cfg = json.loads((ROOT / "config.example.json").read_text())
        serials = {k: "test-" + k for k in cfg["realsense"]}
        for k, v in serials.items():
            cfg["realsense"][k]["serial"] = v
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        meta = dict(
            transport.SPEC,
            task_id="t1",
            step=1000,
            dataset=onsite.TASKS["t1"]["dataset"],
            camera_serials=serials,
            service_id="test",
            inference_steps=2,
            split_sha256="test",
        )
        q = np.array([3, -20, 10, 0, 15, 0, 20, -4, -12, 8, 0, 15, 0, 80], float)
        state = link6(q, onsite.motion.Flange, commanded=False)
        images = {f"cam{i}": np.full((480, 640, 3), i, np.uint8) for i in range(1, 4)}
        yield SimpleNamespace(
            onsite=onsite,
            transport=transport,
            server=server,
            monkeypatch=monkeypatch,
            meta=meta,
            q=q,
            state=state,
            images=images,
        )
    finally:
        for name in names:
            sys.modules.pop(name, None)


def prediction(state):
    poses = np.tile(state, (25, 1))
    raw = np.zeros_like(poses)
    raw[:, [6, 13]] = poses[:, [6, 13]]
    return raw, poses, 0.0


@pytest.mark.parametrize("webp", [False, True])
def test_shadow_camera_and_arm_order(station, webp):
    st = station
    st.meta["webp"] = webp

    def predict(frame, state):
        obs = frame["observation"]
        for key, value in [("image_primary", 3), ("image_left_wrist", 2), ("image_right_wrist", 1)]:
            assert np.all(obs[key] == value)
        np.testing.assert_allclose(state[[6, 13]], [0.8, 0.2])
        return prediction(state)

    def respond(port, body):
        return st.server.infer(body, st.meta, SimpleNamespace(predict=predict))

    st.monkeypatch.setattr(st.transport, "request", respond)
    args = SimpleNamespace(task="Pick Bottle", mode="recorded", port=1)
    r = st.transport.evaluate(args, st.meta, (st.images, st.state, None, {}))
    assert r["motion_sent"] is False
    assert r["arms"]["follower2"]["max_displacement_mm"] == 0


@pytest.mark.parametrize("change", ["camera", "task_id", "step", "piper_contract"])
def test_mismatch_refused_before_hardware(station, change):
    st = station
    if change == "camera":
        cameras = st.meta["camera_serials"]
        cameras["cam1"], cameras["cam2"] = cameras["cam2"], cameras["cam1"]
    else:
        st.meta[change] = "wrong"
    st.monkeypatch.setattr(st.onsite, "request", lambda port: st.meta)
    st.monkeypatch.setattr(st.onsite, "preflight_joint", lambda *a, **k: pytest.fail("opened CAN"))
    with pytest.raises(ValueError, match="不匹配"):
        st.onsite.run(st.onsite.parse_args(["1"]), {})


def test_no_execution_without_local_confirmation(station):
    s = station.onsite
    for argv in (["1", "--execute"], ["1", "--seconds", "4"], ["2"], ["1", "--horizon", "26"]):
        with pytest.raises(SystemExit):
            s.parse_args(argv)
    station.monkeypatch.setattr("builtins.input", lambda _: "no")
    station.monkeypatch.setattr(s, "request", lambda port: pytest.fail("unexpected service request"))
    assert not s.confirm_start(s.parse_args(["1"]), station.meta, "双臂", "5", {})


def test_read_only_loop_and_invalid_prediction(station):
    st = station
    s, patch = st.onsite, st.monkeypatch
    patch.setattr(s, "check_programs", lambda: None)
    patch.setattr(s, "preflight_joint", lambda *a, **kw: None)
    patch.setattr(s, "request", lambda port: st.meta)
    patch.setattr(s, "feedback", lambda *a, **kw: st.q)
    patch.setattr(s.px, "compare_pair", lambda *a: [])
    patch.setattr(s, "drive", lambda *a, **kw: pytest.fail("read-only mode tried to send"))

    def reader(*a, devices, **kw):
        devices.extend([SimpleNamespace(_deploy_gripper=None) for _ in range(2)])
        frames = iter(range(50))

        def read():
            number = next(frames)
            source = dict(
                joints=st.q.tolist(),
                oldest_rgb_monotonic_s=time.monotonic(),
                rgb_frame_numbers={k: number for k in st.images},
            )
            return st.images, st.state, None, source

        return read

    def evaluate(*a):
        raw, poses, _ = prediction(st.state)
        return dict(
            physical_eef_actions=raw.tolist(),
            decoded_eef_targets=poses.tolist(),
            observed_eef_state=st.state.tolist(),
            round_trip_s=0.0,
        )

    patch.setattr(s, "live_reader", reader)
    patch.setattr(s, "evaluate", evaluate)
    log = dict(chunks=[], completed_blocks=0)
    args = s.parse_args(["1"])
    assert s.run(args, log) == "acceptance_passed"
    assert len(log["chunks"]) == 3 and all(not row["motion_sent"] for row in log["chunks"])
    invalid = evaluate()
    invalid["decoded_eef_targets"][0][0] += 0.2
    patch.setattr(s, "evaluate", lambda *a: invalid)
    assert s.run(args, log) == "rejected"
    assert invalid["issues"] and not invalid["motion_sent"]
