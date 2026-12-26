"""Start one verified policy, run a physical episode, then release the GPU."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'simulation'))
import catalog
from ssd_paths import DATA, RUNS


def stop_signal(signum, frame):
    raise KeyboardInterrupt


@contextmanager
def child(command, env, log=None):
    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def check_port(port):
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1',port)) == 0:
            raise RuntimeError(f'端口 {port} 已有服务。请先在原策略终端按 Ctrl+C 释放显存。')


def ready(proc, port, task, step):
    deadline = time.monotonic() + 600
    while proc.poll() is None and time.monotonic() < deadline:
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
        try:
            conn.request('GET','/')
            info = json.load(conn.getresponse())
            if (info.get('pid') != proc.pid or info.get('task') != task
                    or info.get('tag') != catalog.tag(task, step)):
                raise RuntimeError(f'端口 {port} 上的服务不是本次选择的模型。')
            return
        except (OSError,http.client.HTTPException):
            time.sleep(.5)
        finally:
            conn.close()
    raise RuntimeError(f'策略服务退出或加载超时，请查看 {task}-policy.log。')


def episode(task, folder, step, calls, port):
    check_port(port)
    print(f'\n加载 {task}  step{step}  soft{calls}  {catalog.CASES[task][1]}', flush=True)
    log_path = folder / f'{task}-policy.log'
    env = dict(os.environ, SSD_VLA_RUNS=str(folder), SSD_VLA_ROOT=str(DATA),
               DREAM_VL_CHECKPOINT=str(DATA/'Dream-VL-7B'), HF_HUB_OFFLINE='1',
               DREAM_VLX_ROOT=os.getenv('DREAM_VLX_ROOT',str(ROOT/'third_party/Dream-VLX-SSD')))
    params = ['--task',task,'--step',str(step),'--port',str(port)]
    service = [sys.executable,'simulation/serve_comb10.py',*params]
    sim = ['bash','sim.sh','--offline',*params,'--calls',str(calls)]
    print('策略日志', log_path, flush=True)
    with log_path.open('w') as log, child(service,env,log) as proc:
        ready(proc,port,task,step)
        print('READY',task,step,flush=True)
        with child(sim,env) as sim_proc:
            if sim_proc.wait():
                raise RuntimeError(f'{task} 仿真异常，查看上方错误及 {log_path}')
    receipt, = (folder/task).rglob('receipt.json')
    record = json.loads(receipt.read_text())
    video = receipt.with_name('head.mp4')
    if (record['tag'] != catalog.tag(task,step) or record['calls'] != calls
            or not video.is_file() or video.stat().st_size == 0):
        raise RuntimeError('输出与模型不匹配或视频缺失。')
    return video


def selection(value):
    if value == 'all':
        return list(catalog.CASES)
    if value == 'menu':
        for i, (task, (_, label)) in enumerate(catalog.CASES.items(), 1):
            print(f'{i:2d}   {label}')
        print('输入 1–10，或输入 all 依次运行全部模型，回车退出  ', end='', flush=True)
        value = sys.stdin.readline().strip()
        if not value:
            return []
        if value == 'all':
            return list(catalog.CASES)
    number = value.lower().removeprefix('comb')
    if not number.isascii() or not number.isdecimal() or int(number) not in range(1,11):
        raise ValueError('请选择 1 到 10 之间的编号，或 all。')
    return [f'comb{int(number):02d}']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('choice', help='menu, all, 1 through 10 or comb01 through comb10')
    parser.add_argument('--calls', type=int, choices=(1,2,10), default=2)
    parser.add_argument('--step', type=int, choices=(5000,10000), default=10000)
    parser.add_argument('--port', type=int, default=8988)
    parser.add_argument('--offline', action='store_true', help='already the default')
    args = parser.parse_args()
    tasks = selection(args.choice)
    if not tasks:
        return 0
    if args.step == 5000 and not set(tasks) <= {'comb08','comb10'}:
        parser.error('只有 8 和 10 提供 step5000。')
    if not 1 <= args.port <= 65535:
        parser.error('无效端口。')
    if not (ROOT / '.venv-ssd/bin/python').exists():
        parser.error('请先安装策略环境，运行 bash install.sh --offline --policy-only')
    if not ((ROOT/'third_party/comb10-v1').is_dir() or (ROOT/'comb10-linux-py310-v1.tar.gz').is_file()):
        parser.error('缺少共用仿真包。联网时运行 bash sim.sh --git --download-only')
    signal.signal(signal.SIGTERM, stop_signal)
    base = RUNS / 'workstation'
    base.mkdir(parents=True, exist_ok=True)
    with (base/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有一组工作站演示在运行。请等它结束。') from None
        check_port(args.port)
        folder = base / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        folder.mkdir()
        print('本次输出目录',folder,flush=True)
        check = [sys.executable, 'scripts/deploy.py', '--offline','--policy-only','--check',
                 '--task', 'all' if len(tasks)>1 else tasks[0], '--step',str(args.step)]
        if subprocess.run(check, cwd=ROOT, env=dict(os.environ, SSD_VLA_WORKSTATION='1')).returncode:
            raise RuntimeError('请检查上面的离线预检错误。')
        index = folder/'README.md'
        index.write_text(f'# SSD-VLA · step{args.step} · soft{args.calls}\n\n'
                         '本表只检查闭环运行和视频生成情况。任务成败请查看录像及原始记录。\n\n')
        failures = []
        for task in tasks:
            try:
                video = episode(task,folder,args.step,args.calls,args.port)
                link = folder / (task + '.mp4')
                link.symlink_to(video.relative_to(folder))
                print('视频',link,flush=True)
                result = f'[视频]({link.name}) · [记录]({video.with_name("receipt.json").relative_to(folder)})'
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                failures.append(task)
                print(f'{task} 未完成。{exc}',file=sys.stderr,flush=True)
                result = f'未完成 · [策略日志]({task}-policy.log)'
            with index.open('a') as report:
                report.write(f'- {task} · {catalog.CASES[task][1]} · {result}\n')
        print(f'已生成 {len(tasks)-len(failures)}/{len(tasks)} 个视频  {folder}')
        if failures:
            print('未完成',', '.join(failures))
            return 1
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
