"""Listen-only leader gripper endpoint calibration. No CAN transmit or robot SDK."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
import collections
import dataclasses
import json
import os
import select
import socket
import struct
import time

FILE = BASE / "leader_grippers.json"


def validate(data, ports):
    if data.get("version") != 1 or set(data.get("ports", {})) != set(ports):
        raise ValueError("夹爪标定的CAN端口与配置不一致")
    for port, row in data["ports"].items():
        low, high = row["closed_raw"], row["open_raw"]
        if not isinstance(low, int) or not isinstance(high, int) or not 5000 <= high - low <= 150000:
            raise ValueError(f"{port}: 无效行程，需重新标定；未自动反转方向")
    return data


def apply_calibration(leaders, path=FILE):
    if not path.exists():
        return None
    data = validate(json.loads(path.read_text()), [arm.port for arm in leaders])
    for arm in leaders:
        row = data["ports"][arm.port]
        arm.bus.calibration["gripper"] = dataclasses.replace(
            arm.bus.calibration["gripper"], range_min=row["closed_raw"], range_max=row["open_raw"]
        )
    return data


def endpoint(samples, now):
    recent = [v for t, v in samples if now - t <= 5]
    if len(recent) < 3:
        raise ValueError("缺少新报文：请轻轻离开端点再回到端点，立即按Enter，不要用力压")
    last = recent[-3:]
    if max(last) - min(last) > 800:
        raise ValueError("最后读数还在变化，请回到端点稳定后重试")
    return last[-1]


def capture(bus, label):
    print("\n" + label + "：先按Enter开始监听；然后开合主臂夹爪到指定端点，立即按Enter确认。q退出。")
    if input("开始监听（Enter/q）：").strip().lower() == "q":
        raise KeyboardInterrupt
    # Discard frames received before this endpoint measurement.
    while select.select([bus], [], [], 0)[0]:
        bus.recv(72)
    samples = collections.deque(maxlen=100)
    last_print = 0
    print("正在监听，可以操作这只主臂夹爪；到达端点后按Enter。")
    while True:
        ready = select.select([bus, sys.stdin], [], [], 0.2)[0]
        if bus in ready:
            frame = bus.recv(72)
            canid = struct.unpack_from("=I", frame)[0]
            if canid == 0x159 and frame[4] >= 4:
                raw = int.from_bytes(frame[8:12], "big", signed=True)
                samples.append((time.monotonic(), raw))
                if time.monotonic() - last_print > 0.5:
                    print("原始开度：", raw, flush=True)
                    last_print = time.monotonic()
        if sys.stdin in ready:
            line = sys.stdin.readline()
            if not line or line.strip().lower() == "q":
                raise KeyboardInterrupt
            try:
                value = endpoint(samples, time.monotonic())
            except ValueError as exc:
                print(exc)
                continue
            print("已记录原始值：", value)
            return value


def check_programs():
    for proc in Path("/proc").glob("[0-9]*"):
        if proc.name == str(os.getpid()):
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().split(b"\0")
            cwd = (proc / "cwd").resolve()
            if cwd == BASE and any(
                Path(x.decode(errors="replace")).name
                in {"record_rgbd.py", "collect.py", "deploy.py", "shadow.py"}
                for x in cmd
            ):
                raise ValueError(f"请先退出采集/部署程序 PID={proc.name}。标定期间不得主从跟随。")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass


def save_calibration(data, ports, path=FILE):
    import tempfile

    validate(data, ports)
    backup = None
    if path.exists():
        backup = path.parent / "checks" / f"leader_grippers_backup_{time.time_ns()}.json"
        backup.parent.mkdir(exist_ok=True)
        backup.write_bytes(path.read_bytes())
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        pending.write_text(json.dumps(data, indent=2))
        pending.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o640)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return backup.name if backup else None


def main(*, setup_logging=True):
    from tools.runtime import setup

    setup("calibrate_grippers" if setup_logging else None)
    if not sys.stdin.isatty():
        raise SystemExit("请在交互终端运行")
    try:
        check_programs()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    cfg = json.loads((BASE / "config.json").read_text())
    ports = [p["leader"] for p in cfg["pairs"]]
    data = {"version": 1, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "ports": {}}
    print("只监听CAN：不连接电机SDK，不发送使能、位置或模式命令。")
    print("只操作主臂夹爪；从臂不参与。保持当前接线，主臂应处于已有示教输出模式。")
    for i, port in enumerate(ports, 1):
        bus = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            bus.bind((port,))
            low = capture(bus, f"主臂{i} {port} 闭合端（自然闭合，不挤压）")
            high = capture(bus, f"主臂{i} {port} 张开端（正常最大开度，不强拉）")
            data["ports"][port] = {"closed_raw": low, "open_raw": high}
            if not 5000 <= high - low <= 150000:
                raise ValueError("开合行程不合理：不保存，请检查端点/数据是否更新")
        finally:
            bus.close()
    validate(data, ports)
    print(json.dumps(data, ensure_ascii=False, indent=2))
    if input("确认两只主臂的闭合/张开端记录正确，输入 SAVE 保存：").strip() != "SAVE":
        print("未保存，旧标定保持不变")
        return False
    save_calibration(data, ports, FILE)
    print("已保存：", FILE, "；重新启动采集程序自动生效。")
    return True


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已取消，未保存标定；未发送机械臂命令。")
