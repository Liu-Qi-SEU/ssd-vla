"""Run fixed demos or batched ID and OOD episodes with one policy at a time."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import http.client
import json
import os
from pathlib import Path
import random
import secrets
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'simulation'))
import catalog
import comb10
from ood_prompt import Instruction, validate_prompt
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
    targets = args.conditions.get(task, ())
    limits = {catalog.definition(task, target, args.split)['max_control_steps'] for target in targets or (None,)}
    default_limit, = limits
    limit = args.max_steps or default_limit
    check_port(port)
    print(f'  加载权重 step{step}  |  推理 {calls} 轮  |  每次执行 {args.execution_horizon} 步'
          f'  |  上限 {limit} 步', flush=True)
    log_path = folder / f'{task}-policy.log'
    env = dict(os.environ, SSD_VLA_RUNS=str(folder), SSD_VLA_ROOT=str(DATA),
               DREAM_VL_CHECKPOINT=str(DATA/'Dream-VL-7B'), HF_HUB_OFFLINE='1',
               DREAM_VLX_ROOT=os.getenv('DREAM_VLX_ROOT',str(ROOT/'third_party/Dream-VLX-SSD')))
    params = ['--task',task,'--step',str(step),'--port',str(port)]
    service = [sys.executable,'simulation/serve_comb10.py',*params]
    for target in targets:
        service.extend([f'--{args.split.lower()}-target', target])
    if args.prompts:
        service.append('--custom-prompts')
    sim = ['bash','sim.sh','--offline',*params,'--calls',str(calls),
           '--exec',str(args.execution_horizon),'--max-steps',str(limit)]
    env['SSD_VLA_WORKSTATION'] = '1'
    env.pop('SSD_VLA_PROMPT_ID', None)
    with log_path.open('w') as log, child(service,env,log) as proc:
        ready(proc,port,task,step)
        print('  策略已就绪，正在初始化场景和相机…', flush=True)
        yield sim, env, limit


def episode(task, folder, args, session, *, target=None, pair=None, prompt_id=None):
    sim, env, limit = session
    step, calls = args.step, args.calls
    instruction = Instruction(args.prompts[prompt_id - 1], prompt_id, args.scored) if prompt_id else None
    if instruction:
        env = dict(env, SSD_VLA_PROMPT_ID=str(prompt_id))
        folder = instruction.root(folder)
        folder.mkdir(exist_ok=True)
    sim_log = folder / f'{task}-sim.log'
    if target is not None:
        kind = 'id' if args.split == 'ID' else 'paraphrase'
        if task == 'comb10':
            sim = [*sim, '--condition', kind, '--target', target, '--pair', str(pair)]
        else:
            sim = [*sim, f'--{args.split.lower()}-target', target, '--index', str(pair)]
        sim_log = folder / f'{task}-{target}-{pair:03d}-sim.log'
    with child(sim,env,subprocess.PIPE) as sim_proc:
        show_progress(sim_proc,sim_log)
        if sim_proc.wait():
            raise RuntimeError(f'仿真异常，查看 {sim_log} 和 {task}-policy.log')
    if target is None:
        receipt, = (folder/task).rglob('receipt.json')
    elif task == 'comb10':
        receipt = (folder / task / f'step{step}' / kind / target
                   / run_label(args, comb10.DEFAULT_LIMIT) / f'pair{pair:03d}' / 'receipt.json')
    else:
        doc, _, seed, prompt = catalog.scene(task, target, pair, args.split)
        receipt = (folder / task / f'step{step}' / args.split.lower() / target
                   / run_label(args, doc['max_control_steps']) / f'case{pair:03d}' / 'receipt.json')
    record = json.loads(receipt.read_text())
    if target is not None:
        if task == 'comb10':
            expected = dict(condition=kind, spec=comb10.episode(kind, target, pair)['spec'])
            prompt = expected['spec']['instruction']
            if instruction:
                expected['spec'] = dict(expected['spec'], instruction=instruction.text)
        else:
            expected = dict(task=task, condition=doc['name'], seed=seed, prompt=prompt, index=pair,
                            split=args.split, success_criterion=doc['success_criterion'] if args.scored else None)
            expected[args.split.lower() + '_target'] = target
        if instruction:
            expected.update(instruction.metadata(prompt))
        if any(k not in record or record[k] != v for k, v in expected.items()):
            raise RuntimeError(f'{args.split} 指令或场景编号与请求不符，查看 {receipt}')
    video = receipt.with_name('head.mp4')
    valid_result = (type(record.get('success')) is bool if args.scored
                    else 'success' in record and record['success'] is None and record['steps'] == limit)
    if (record['tag'] != catalog.tag(task,step) or record['calls'] != calls
            or record['execution_horizon'] != args.execution_horizon or record['max_steps'] != limit
            or record['prediction_horizon'] != PREDICTION_HORIZON
            or not 0 < record['steps'] <= limit
            or not valid_result
            or (record['steps'] < limit and not record['success'])
            or record['chunks'] != (record['steps'] + args.execution_horizon - 1) // args.execution_horizon
            or not video.is_file() or video.stat().st_size == 0):
        raise RuntimeError('输出与所选模型、控制参数不匹配或视频缺失。')
    return video, record


def validate_batch(args):
    """Check every selected identity and external asset before loading the first model."""
    from workstation.initial import reference
    for task, targets in args.conditions.items():
        for target in targets:
            seen = set()
            for i in args.indices[task]:
                doc, row, seed, _ = catalog.scene(task, target, i, args.split)
                if task == 'comb10':
                    comb10.validate(row, 'id' if args.split == 'ID' else 'paraphrase', target, i)
                else:
                    reference(doc['comb'], doc, row, i, seed)
                if seed in seen:
                    raise ValueError(f'{task} {target} 的场景种子重复，索引 {i}')
                seen.add(seed)


def prompt_ids(args):
    return range(1, len(args.prompts) + 1) if args.prompts else (None,)


def trials(args, task):
    for index in args.indices[task]:
        for target in args.conditions[task]:
            for number in prompt_ids(args):
                yield target, index, number


def describe(args):
    total = sum(map(len, args.conditions.values())) * args.episodes * len(prompt_ids(args))
    mode = '按原场景目标评分，达标即停' if args.scored else '只观察，执行至步数上限，未评分'
    sampling = f'抽样种子 {args.seed}' if args.seed is not None else (
        f'指定场景 {args.index}' if args.index is not None else '按发布顺序')
    return total, f'{sampling} · {mode}'


def preview(args):
    total, details = describe(args)
    print(f'预览 {args.split} · step{args.step} · 共 {total} 场 · {details}')
    for task in args.conditions:
        for target, index, number in trials(args, task):
            _, _, seed, original = catalog.scene(task, target, index, args.split)
            print(f'{task} · {target} · 场景 {index} · 种子 {seed} · 原指令 {original}')
            if number:
                print(f'  → P{number:02d}  {args.prompts[number - 1]}')


def markdown_text(text):
    # Keep user text literal in GFM tables (including pipes, links and HTML).
    return ''.join(f'&#{ord(c)};' if c in r'\|<>&*_~[]!`' else c for c in text)


def run_batch(folder, args):
    total, details = describe(args)
    index = folder / 'README.md'
    plan = dict(split=args.split, conditions=args.conditions, indices=args.indices, seed=args.seed,
                prompts=args.prompts, scored=args.scored, episodes=args.episodes, total=total,
                step=args.step, calls=args.calls, execution_horizon=args.execution_horizon, max_steps=args.max_steps)
    (folder / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{args.split}  |  共 {total} 场  |  {details}  |  结果 {index}', flush=True)
    scores = {(task, key, pid): [] for task, keys in args.conditions.items() for key in keys for pid in prompt_ids(args)}
    choices = {(target, pid): [] for target in args.conditions.get('comb05', ()) for pid in prompt_ids(args)}
    number = 0
    with index.open('w', encoding='utf-8') as report:
        category = '自定义指令' if args.prompts else '预设指令'
        print(f'# SSD-VLA {args.split} · {category} · step{args.step} · soft{args.calls} · 共 {total} 场\n', file=report)
        print(f'{details} · [运行计划](plan.json)\n', file=report)
        limit = f'上限为 {args.max_steps} 步' if args.max_steps else '上限按场景配置'
        print(f'每次预测执行至多 {args.execution_horizon} 步，每场{limit}。', file=report)
        if args.scored:
            print('成功率仅统计通过校验的已完成场次。', file=report)
            if 'comb05' in args.conditions:
                print('Comb05 另列选对目标容器的比例。', file=report)
        if args.prompts:
            print('自定义文字不改变场景的原始目标。请结合视频核对行为。\n', file=report)
            for pid, text in enumerate(args.prompts, 1):
                print(f'- P{pid:02d} · {markdown_text(text)}', file=report)
        print('\n| 任务 | 条件 | 场景 | 种子 | 实际指令 | 结果 | 步数 | 输出 |\n'
              '| --- | --- | ---: | ---: | --- | --- | ---: | --- |', file=report, flush=True)
        try:
            for task in args.conditions:
                with policy(task, folder, args) as session:
                    for target, pair, pid in trials(args, task):
                        number += 1
                        label = f' · P{pid:02d}' if pid else ''
                        print(f'\n[{number}/{total}] {task} · {target}  |  场景 {pair}{label}', flush=True)
                        options = {'prompt_id': pid} if pid else {}
                        if pid:
                            print(f'  指令  {args.prompts[pid - 1]}', flush=True)
                        video, record = episode(task, folder, args, session, target=target, pair=pair, **options)
                        results = scores[task, target, pid]
                        status = '未评分'
                        if args.scored:
                            status = '成功' if record['success'] else '失败'
                            if task == 'comb05':
                                choice = record['outcome']['selection']
                                choices[target, pid].append(choice['correct'])
                                status += ' · ' + {'correct': '选对', 'wrong': '选错', 'unselected': '未选择'}[choice['status']]
                        results.append(record['success'])
                        path = video.relative_to(folder)
                        spec = record.get('spec', record)
                        prompt = markdown_text(spec.get('instruction', spec.get('prompt', '')))
                        if pid:
                            prompt = f'P{pid:02d} · {prompt}'
                        print(f'| {task} | {target} | {pair} | {spec.get("seed", "")} | {prompt} '
                              f'| {status} | {record["steps"]} | [视频]({path}) '
                              f'· [记录]({path.with_name("receipt.json")}) |', file=report, flush=True)
                        tally = f'累计成功 {sum(results)}/{len(results)}' if args.scored else f'已录制 {len(results)} 场'
                        print(f'  {status}  |  {target}{label} {tally}  |  {video}', flush=True)
        finally:
            print('\n## 各条件结果\n', file=report)
            for (task, target, pid), results in scores.items():
                count = len(results)
                label = f' · P{pid:02d}' if pid else ''
                summary = f'{task} · {target}{label} · 完成 {count}/{args.episodes} 场'
                if args.scored:
                    score = f'{sum(results)}/{count}（{sum(results)/count:.1%}）' if count else '暂无有效结果'
                    summary += f' · 成功 {score}'
                    if task == 'comb05' and choices[target, pid]:
                        correct = sum(choices[target, pid])
                        summary += f' · 选对 {correct}/{count}（{correct/count:.1%}）'
                else:
                    summary += ' · 未评分'
                print(summary, flush=True)
                print(f'- {summary}', file=report)
            print(f'结果与视频索引  {index}', flush=True)


def list_tasks():
    print('SSD-VLA  |  工作站闭环仿真\n')
    print('编号  任务      默认 ID 场景  |  --id 条件  |  --ood 条件')
    for i, (task, (_, label)) in enumerate(catalog.CASES.items(), 1):
        print(f'{i:>3}   {task}    {label}  |  {", ".join(catalog.ID[task])}  |  {", ".join(catalog.OOD[task])}')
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


def read_prompts(args):
    if args.prompt_file is not None:
        lines = args.prompt_file.read_text(encoding='utf-8-sig').splitlines()
        values = [line for line in lines if line.strip()]
        if not values:
            raise ValueError('指令文件中没有非空指令。')
    else:
        values = []
        for value in args.prompt or ():
            if value is None:
                print('请输入一条任务指令，回车确认  ', end='', flush=True)
                value = sys.stdin.readline().rstrip('\r\n')
            values.append(value)
    return [validate_prompt(value) for value in values]


def scene_indices(task, args):
    if args.index is not None:
        return [args.index]
    indices = list(range(catalog.budget(task)))
    if args.seed is not None:
        # A fresh permutation per pool keeps paired targets and prompt variants aligned.
        random.Random(args.seed).shuffle(indices)
    return indices[:args.episodes]


def parse_args(argv):
    parser = argparse.ArgumentParser(prog='./deploy.sh', description='SSD-VLA 工作站闭环仿真')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='查看默认演示、ID 和 OOD 条件')
    run = commands.add_parser('run', description='单卡离线运行。默认演示固定 ID 场景，用 --id 或 --ood 批量评测。',
                              help='运行所选模型', formatter_class=argparse.RawDescriptionHelpFormatter,
                              epilog="""示例
  ./deploy.sh run --task comb05
  ./deploy.sh run --model 10 --ood open -p "Please open the cabinet." -n 3
  ./deploy.sh run -t 6 --ood left_shelf --prompt-file prompts.txt --seed 42 -n 5 --score-scene
  ./deploy.sh run --all --id -n 25 -c 2
  ./deploy.sh run -t 3 --id knife_to_bowl --index 0
  ./deploy.sh run --all --ood -n 25 -c 2
  ./deploy.sh run -t 6 --ood all -n 25
  ./deploy.sh run -t 10 --ood stack -n 25
  ./deploy.sh run -t 10 --ood both -n 25 -c 2
  ./deploy.sh run -t 5 -c 10 -e 8 -m 150
  ./deploy.sh run --all --calls 2 --exec 10 --max-steps 200""")
    task = run.add_mutually_exclusive_group()
    task.add_argument('-t', '--task', '--model', metavar='ID', default='menu', help='comb01–comb10 或 1–10，省略时打开菜单')
    task.add_argument('--all', action='store_true', help='依次运行十个任务')
    split = run.add_mutually_exclusive_group()
    for flag in ('id', 'ood'):
        split.add_argument('--' + flag, nargs='?', const='all', metavar='CONDITION',
                           help=f'全部 {flag.upper()} 条件，或指定一个条件名（用 ./deploy.sh list 查看）')
    run.add_argument('-n', '--episodes', type=int, metavar='N', help='每个 ID 或 OOD 条件测试 1–25 场，Comb10 可至 100，默认 1')
    prompts = run.add_mutually_exclusive_group()
    prompts.add_argument('-p', '--prompt', action='append', nargs='?', metavar='TEXT',
                         help='自定义 OOD 指令，可重复。只写 -p 则在终端输入。默认随机抽场景，只录像不评分')
    prompts.add_argument('--prompt-file', type=Path, metavar='FILE', help='UTF-8 文本，每个非空行一条指令')
    run.add_argument('--score-scene', action='store_true', help='自定义指令沿用所选场景的目标打分，达标即停')
    cases = run.add_mutually_exclusive_group()
    cases.add_argument('--seed', type=int, metavar='S', help='指定抽样种子，同一条件内无放回抽样')
    cases.add_argument('--index', type=int, metavar='I', help='指定一个场景编号，从 0 开始，需 -n 1')
    run.add_argument('--dry-run', action='store_true', help='校验 ID 或 OOD 初态和所需餐刀文件，预览场次和指令，不加载模型或启动仿真')
    add_rollout_options(run)
    run.add_argument('--step', type=int, choices=(5000,10000), default=10000,
                     help='训练权重步数，默认 10000，仅 Comb08 和 Comb10 提供 5000')
    run.add_argument('--port', type=int, default=8988, help='本机策略端口，默认 8988')
    run.add_argument('--offline', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == 'run':
        if not 1 <= args.port <= 65535:
            run.error('端口应在 1–65535 之间。')
        args.split = 'ID' if args.id is not None else 'OOD' if args.ood is not None else None
        if args.split is None and (args.episodes is not None or args.seed is not None
                                   or args.index is not None or args.dry_run):
            run.error('批量评测请指定 --id 或 --ood，例如 --all --id -n 25。')
        if args.split != 'OOD' and (args.prompt or args.prompt_file or args.score_scene):
            run.error('自定义指令仅用于 --ood。ID 评测使用发布时的原指令。')
        if args.score_scene and not (args.prompt or args.prompt_file):
            run.error('预设指令默认按场景评分。--score-scene 仅用于 -p 或 --prompt-file。')
        if args.episodes is None:
            args.episodes = 1
        if not 1 <= args.episodes <= 100:
            run.error('每个条件支持 1–100 场。')
        args.tasks = selection('all' if args.all else args.task)
        args.conditions = {}
        if args.index is not None and args.episodes != 1:
            run.error('--index 指定单个场景，请省略 -n 或使用 -n 1。')
        if args.split:
            groups, selected = (catalog.ID, args.id) if args.split == 'ID' else (catalog.OOD, args.ood)
            for name in args.tasks:
                available = groups[name]
                if selected == 'all' or (name == 'comb10' and selected == 'both'):
                    args.conditions[name] = tuple(available)
                elif selected in available:
                    args.conditions[name] = (selected,)
                else:
                    run.error(f'{name} 可选 --{args.split.lower()} all 或 {", ".join(available)}。')
                if args.episodes > catalog.budget(name):
                    run.error(f'{name} 每个 {args.split} 条件最多 {catalog.budget(name)} 场。')
                if args.index is not None and args.index not in range(catalog.budget(name)):
                    run.error(f'{name} 的场景编号范围为 0–{catalog.budget(name)-1}。')
        if args.step == 5000 and not set(args.tasks) <= {'comb08','comb10'}:
            run.error('只有 8 和 10 提供 step5000。')
        try:
            args.prompts = read_prompts(args) if args.tasks else []
        except (ValueError, OSError) as exc:
            run.error(f'无法读取自定义指令，请检查输入或 UTF-8 文件。{exc}')
        args.scored = not args.prompts or args.score_scene
        if args.prompts and args.seed is None and args.index is None:
            args.seed = secrets.randbits(32)
        args.indices = {name: scene_indices(name, args) for name in args.conditions}
    return args


def main():
    args = parse_args(sys.argv[1:])
    if args.command == 'list':
        list_tasks()
        print('运行示例  ./deploy.sh run --task comb05')
        print('自定指令  ./deploy.sh run -t 10 --ood open -p "Open the cabinet." -n 3')
        print('全部 ID   ./deploy.sh run --all --id -n 25')
        print('全部 OOD  ./deploy.sh run --all --ood -n 25')
        print('参数说明  ./deploy.sh run --help')
        return 0
    tasks = args.tasks
    if not tasks:
        return 0
    if args.dry_run:
        validate_batch(args)
        for target in args.conditions.get('comb03', ()):
            if target in ('exclude_blue', 'knife_to_bowl'):
                print(f'Comb03 {target} 餐刀文件校验通过（9/9）。')
        preview(args)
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
        if args.split:
            validate_batch(args)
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
        if args.split:
            run_batch(folder, args)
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
