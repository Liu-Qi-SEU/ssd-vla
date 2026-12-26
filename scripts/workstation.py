"""Run fixed ID demos or paired Comb10 OOD episodes with one policy at a time."""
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
import comb10
from rollout_options import PREDICTION_HORIZON, add_rollout_options, run_label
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


def show_progress(proc, path):
    """Keep renderer diagnostics in a log and show only progress on the terminal."""
    last = -1
    tty = sys.stdout.isatty()
    with path.open('wb') as log, proc.stdout as stream:
        for line in stream:
            log.write(line)
            if not line.startswith(b'SSD_VLA_PROGRESS '):
                continue
            steps, limit, chunks = map(int, line.split()[1:])
            log.flush()
            percent = steps * 100 // limit
            if tty or percent // 10 != last:
                last = percent // 10
                print(f'  仿真进度  {percent:3d}%   控制步 {steps}/{limit}   已预测 {chunks} 次',
                      end='\r' if tty else '\n', flush=True)
    if tty and last >= 0:
        print()


@contextmanager
def policy(task, folder, args):
    step, calls, port = args.step, args.calls, args.port
    limit = args.max_steps or catalog.scene(task)[0]['max_control_steps']
    check_port(port)
    print(f'  加载权重 step{step}  |  推理 {calls} 轮  |  每次执行 {args.execution_horizon} 步'
          f'  |  上限 {limit} 步', flush=True)
    log_path = folder / f'{task}-policy.log'
    env = dict(os.environ, SSD_VLA_RUNS=str(folder), SSD_VLA_ROOT=str(DATA),
               DREAM_VL_CHECKPOINT=str(DATA/'Dream-VL-7B'), HF_HUB_OFFLINE='1',
               DREAM_VLX_ROOT=os.getenv('DREAM_VLX_ROOT',str(ROOT/'third_party/Dream-VLX-SSD')))
    params = ['--task',task,'--step',str(step),'--port',str(port)]
    service = [sys.executable,'simulation/serve_comb10.py',*params]
    sim = ['bash','sim.sh','--offline',*params,'--calls',str(calls),
           '--exec',str(args.execution_horizon),'--max-steps',str(limit)]
    env['SSD_VLA_WORKSTATION'] = '1'
    with log_path.open('w') as log, child(service,env,log) as proc:
        ready(proc,port,task,step)
        print('  策略已就绪，正在初始化场景和相机…', flush=True)
        yield sim, env, limit


def episode(task, folder, args, session, *, target=None, pair=None):
    sim, env, limit = session
    step, calls = args.step, args.calls
    sim_log = folder / f'{task}-sim.log'
    if target is not None:
        sim = [*sim, '--condition', 'paraphrase', '--target', target, '--pair', str(pair)]
        sim_log = folder / f'{task}-{target}-{pair:03d}-sim.log'
    with child(sim,env,subprocess.PIPE) as sim_proc:
        show_progress(sim_proc,sim_log)
        if sim_proc.wait():
            raise RuntimeError(f'仿真异常，查看 {sim_log} 和 {task}-policy.log')
    if target is None:
        receipt, = (folder/task).rglob('receipt.json')
    else:
        receipt = (folder / task / f'step{step}' / 'paraphrase' / target
                   / run_label(args, comb10.DEFAULT_LIMIT) / f'pair{pair:03d}' / 'receipt.json')
    record = json.loads(receipt.read_text())
    if target is not None and (record.get('condition') != 'paraphrase'
                               or record.get('spec') != comb10.episode('paraphrase', target, pair)['spec']):
        raise RuntimeError(f'OOD 指令或场景编号与请求不符，查看 {receipt}')
    video = receipt.with_name('head.mp4')
    if (record['tag'] != catalog.tag(task,step) or record['calls'] != calls
            or record['execution_horizon'] != args.execution_horizon or record['max_steps'] != limit
            or record['prediction_horizon'] != PREDICTION_HORIZON
            or not 0 < record['steps'] <= limit
            or type(record.get('success')) is not bool
            or (record['steps'] < limit and not record['success'])
            or record['chunks'] != (record['steps'] + args.execution_horizon - 1) // args.execution_horizon
            or not video.is_file() or video.stat().st_size == 0):
        raise RuntimeError('输出与所选模型、控制参数不匹配或视频缺失。')
    return video, record


def run_ood(folder, args):
    targets = ('stack', 'open') if args.ood == 'both' else (args.ood,)
    total = len(targets) * args.episodes
    index = folder / 'README.md'
    print(f'Comb10 OOD  |  每条指令 {args.episodes} 场，合计 {total} 场  |  结果 {index}', flush=True)
    scores = {target: [] for target in targets}
    with index.open('w') as report:
        print(f'# Comb10 OOD · step{args.step} · soft{args.calls} · 每条指令 {args.episodes} 场\n', file=report)
        for target in targets:
            print(f'- {target} · {comb10.PROMPTS["paraphrase"][target]}', file=report)
        print('\n| 指令 | 场景 | 结果 | 步数 | 输出 |\n| --- | ---: | --- | ---: | --- |', file=report, flush=True)
        try:
            with policy('comb10', folder, args) as session:
                for pair in range(args.episodes):
                    for pos, target in enumerate(targets, 1):
                        number = len(targets) * pair + pos
                        print(f'\n[{number}/{total}] {target}  |  场景 {pair}  |  '
                              f'{comb10.PROMPTS["paraphrase"][target]}', flush=True)
                        video, record = episode('comb10', folder, args, session, target=target, pair=pair)
                        scores[target].append(record['success'])
                        status = '成功' if record['success'] else '失败'
                        path = video.relative_to(folder)
                        print(f'| {target} | {pair} | {status} | {record["steps"]} | [视频]({path}) '
                              f'· [记录]({path.with_name("receipt.json")}) |', file=report, flush=True)
                        print(f'  {status}  |  {target} 累计成功 {sum(scores[target])}/{len(scores[target])}'
                              f'  |  {video}', flush=True)
        finally:
            print(file=report)
            for target, results in scores.items():
                count = len(results)
                score = f'{sum(results)}/{count}（{sum(results)/count:.1%}）' if count else '暂无有效结果'
                summary = f'{target} · 完成 {count}/{args.episodes} 场 · 成功 {score}'
                print(summary, flush=True)
                print(f'- {summary}', file=report)
            print(f'结果与视频索引  {index}', flush=True)


def list_tasks():
    print('SSD-VLA  |  工作站闭环仿真\n')
    print('编号  任务      默认 ID 场景')
    for i, (task, (_, label)) in enumerate(catalog.CASES.items(), 1):
        print(f'{i:>3}   {task}    {label}')
    print()


def selection(value):
    if value == 'all':
        return list(catalog.CASES)
    if value == 'menu':
        list_tasks()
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


def parse_args(argv):
    parser = argparse.ArgumentParser(prog='./deploy.sh', description='SSD-VLA 工作站闭环仿真')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='查看任务和默认场景')
    run = commands.add_parser('run', description='单卡离线运行。默认演示固定 ID 场景，Comb10 另支持多场 OOD。',
                              help='运行所选模型', formatter_class=argparse.RawDescriptionHelpFormatter,
                              epilog="""示例
  ./deploy.sh run --task comb05
  ./deploy.sh run -t 10 --ood stack -n 25
  ./deploy.sh run -t 10 --ood both -n 25 -c 2
  ./deploy.sh run -t 5 -c 10 -e 8 -m 150
  ./deploy.sh run --all --calls 2 --exec 10 --max-steps 200""")
    task = run.add_mutually_exclusive_group()
    task.add_argument('-t', '--task', metavar='ID', default='menu', help='comb01–comb10 或 1–10，省略时打开菜单')
    task.add_argument('--all', action='store_true', help='依次运行十个任务')
    run.add_argument('--ood', choices=('stack','open','both'), help='Comb10 OOD，叠杯、开柜或两条指令各测 N 场')
    run.add_argument('-n', '--episodes', type=int, metavar='N', help='每条 OOD 指令测试的场景数，1–100，默认 1')
    add_rollout_options(run)
    run.add_argument('--step', type=int, choices=(5000,10000), default=10000,
                     help='训练权重步数，默认 10000，仅 Comb08 和 Comb10 提供 5000')
    run.add_argument('--port', type=int, default=8988, help='本机策略端口，默认 8988')
    run.add_argument('--offline', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == 'run':
        if not 1 <= args.port <= 65535:
            run.error('端口应在 1–65535 之间。')
        if args.episodes is not None and not args.ood:
            run.error('指定场数需要选择 OOD 指令，例如 -t 10 --ood stack -n 25。')
        if args.episodes is None:
            args.episodes = 1
        if not 1 <= args.episodes <= 100:
            run.error('每条 OOD 指令支持 1–100 场。')
        args.tasks = selection('all' if args.all else args.task)
        if args.ood and args.tasks != ['comb10']:
            run.error('工作站批量 OOD 仅支持 Comb10，请使用 -t 10。Comb01–09 目前只支持固定 ID 演示。')
        if args.step == 5000 and not set(args.tasks) <= {'comb08','comb10'}:
            run.error('只有 8 和 10 提供 step5000。')
    return args


def main():
    args = parse_args(sys.argv[1:])
    if args.command == 'list':
        list_tasks()
        print('运行示例  ./deploy.sh run --task comb05')
        print('参数说明  ./deploy.sh run --help')
        return 0
    tasks = args.tasks
    if not tasks:
        return 0
    if not (ROOT / '.venv-ssd/bin/python').exists():
        raise RuntimeError('请先安装策略环境，运行 bash install.sh --offline --policy-only')
    if not ((ROOT/'third_party/comb10-v1').is_dir() or (ROOT/'comb10-linux-py310-v1.tar.gz').is_file()):
        raise RuntimeError('缺少共用仿真包。联网时运行 bash sim.sh --git --download-only')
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
        print(f'SSD-VLA  |  单卡闭环仿真  |  共 {len(tasks)} 个任务\n输出目录  {folder}\n',flush=True)
        check = [sys.executable, 'scripts/deploy.py', '--offline','--policy-only','--check',
                 '--task', 'all' if len(tasks)>1 else tasks[0], '--step',str(args.step)]
        print('正在校验基座、权重、场景和运行环境…',flush=True)
        check_log = folder/'preflight.log'
        with check_log.open('w') as log:
            status = subprocess.run(check, cwd=ROOT, env=dict(os.environ, SSD_VLA_WORKSTATION='1'),
                                    stdout=log, stderr=subprocess.STDOUT)
        if status.returncode:
            print('\n'.join(check_log.read_text(errors='replace').splitlines()[-5:]), file=sys.stderr)
            raise RuntimeError(f'预检失败，完整日志见 {check_log}')
        print('预检通过。', flush=True)
        if args.ood:
            run_ood(folder, args)
            return 0
        index = folder/'README.md'
        index.write_text(f'# SSD-VLA · step{args.step} · 每次预测推理 {args.calls} 轮，执行前 {args.execution_horizon} 步\n\n'
                         '每个模型运行一个固定 ID 场景。任务成功时立即停止，视频校验单独记录。\n\n')
        failures = []
        for number, task in enumerate(tasks, 1):
            print(f'\n[{number}/{len(tasks)}] {task}  |  {catalog.CASES[task][1]}', flush=True)
            try:
                with policy(task,folder,args) as session:
                    video, record = episode(task,folder,args,session)
                link = folder / (task + '.mp4')
                link.symlink_to(video.relative_to(folder))
                status = '任务成功' if record['success'] else '达到步数上限，未成功'
                summary = f'{status} · 执行 {record["steps"]}/{record["max_steps"]} 步，预测 {record["chunks"]} 次'
                print(f'  {summary}，视频校验通过。\n  视频  {link}',flush=True)
                result = f'{summary} · [视频]({link.name}) · [记录]({video.with_name("receipt.json").relative_to(folder)})'
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                failures.append(task)
                print(f'{task} 未完成。{exc}',file=sys.stderr,flush=True)
                result = f'未完成 · [策略日志]({task}-policy.log) · [仿真日志]({task}-sim.log)'
            with index.open('a') as report:
                report.write(f'- {task} · {catalog.CASES[task][1]} · {result}\n')
        print(f'\n已生成 {len(tasks)-len(failures)}/{len(tasks)} 个视频  |  运行记录  {index}')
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
