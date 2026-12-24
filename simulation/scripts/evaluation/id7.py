"""Evaluate one paired Task7 scene with the collected geometry and predicate."""
import ssd_paths as paths
from pathlib import Path
import argparse
import copy
import json
import os
import sys
import time

PROJECT = paths.PROJECT_DIR
sys.path.insert(0, str(PROJECT))
sys.path.insert(0,str(Path(__file__).parent))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)



def freeze(path,new):
    import fcntl
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(new,default=lambda a:a.tolist(),allow_nan=False))
            tmp.replace(path)
        return json.loads(path.read_text())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--condition')
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    import yaml
    c = yaml.safe_load(args.config.read_text())
    assert 0 <= args.index < c['episodes'] == 100
    conditions = {'color_id': (False, 'color'), 'side_ood': (False, 'side'),
                  'marker_color_ood': (True, 'color'), 'relation_ood': (True, 'relation')}
    markers, wording = conditions[c['condition']]
    root = Path(c['source_data'])
    reference_root = root if markers else root / 'empty_top'
    reference = json.loads((reference_root / 'evaluation/records' / f'episode_{(args.index if args.index<25 else args.index%8):07d}.json').read_text())
    reference['seed']=800000+args.index
    reference['spec']['index']=args.index
    config = yaml.safe_load((root / ('config.yaml' if markers else 'config_empty_top.yaml')).read_text())
    from task7_open5cm_protocol import CRITERION, configure_scene, install
    config = configure_scene(config, c)
    config['scene']['include_markers'] = markers
    spec = copy.deepcopy(reference['spec'])
    if wording == 'color':
        prompt = f"Open the {spec['target']} drawer."
    elif wording == 'side':
        prompt = f"Open the drawer on your {'left' if spec['target_side'] == 0 else 'right'}."
    else:
        prompt = f"Open the drawer below the {spec['marker']}."
    spec['instruction'] = prompt
    out = Path(c['output'])
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / 'episodes' / f'episode_{args.index:04d}.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        assert saved['success_criterion'] == CRITERION, 'Old-protocol output; use a separate output directory'
        assert saved['prompt'] == prompt and saved['seed'] == reference['seed']
        assert Path(saved['video']).stat().st_size
        print('ALREADY_COMPLETE', args.index, flush=True)
        return
    runtime = Path(c['runtime'])
    os.chdir(runtime)
    sys.path[:0] = [str(runtime), str(runtime / 'scripts')]
    import importlib
    import warp
    warp.torch = importlib.import_module('warp._src.torch')
    warp.config.kernel_cache_dir = str(Path(c['log_root']) / 'cache/warp')
    import numpy as np
    import imageio.v2 as imageio
    import subprocess
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import simulation_args
    from custom_tasks.task7_drawer_relation.task import task7_drawer_relation
    from custom_tasks.new_tasks_generation.run import scene_error
    import eval_policy_xpolicylab as native
    simulation = simulation_args(config, out)
    simulation.update(eval_mode=True, eval_video_log=True, collect_data=False, save_data=False,
                      eval_video_save_dir=str(out / 'video'), policy_name='DreamRoboTwin',
                      ckpt_setting=Path(c['checkpoint']).name, spec=spec)
    task = task7_drawer_relation()
    started = time.monotonic()
    task.setup_demo(now_ep_num=args.index, seed=reference['seed'], **copy.deepcopy(simulation))
    # Custom tasks are absent from RoboTwin's standard task-limit registry.
    # Use this experiment's explicit budget rather than its 1000-step fallback.
    task.step_lim = int(c['max_control_steps'])
    expected=reference['table_initial'] if args.index<25 else freeze(Path(c['reference_initials'])/f'{args.index}.json',task.initial_scene)
    initial_error = scene_error(expected, task.initial_scene)
    assert initial_error < 1e-5, f'Task7 paired initial scene mismatch: {initial_error}'
    # Retain the accepted rollout's removal of expert-only motion filtering.
    for arm in ('left', 'right'):
        wrapped = getattr(task.robot, arm + '_plan_path')
        defaults = getattr(wrapped, '__kwdefaults__', None) or {}
        if '_native' in defaults:
            setattr(task.robot, arm + '_plan_path', defaults['_native'])
    task.debug_directory = None
    task.marker_initial = {name: actor.get_pose().p.copy() for name, actor in task.markers.items()}
    task.begin_policy()  # Instrumentation only; no expert grasp or motion.
    install(task)
    task.set_instruction(instruction=prompt)
    head = task.get_obs()['observation']['head_camera']['rgb']
    assert head.shape == (480, 640, 3)
    imageio.imwrite(out / f'initial_scene_{args.index:02d}.png', head)
    write(out / 'initial_states' / f'episode_{args.index:04d}.json',
          dict(seed=reference['seed'], prompt=prompt, condition=c['condition'],
               initial=task.initial_scene, reference_initial_error=initial_error,
               framing=task.framing_verification, no_expert_prefix=True,
               max_control_steps=task.step_lim))
    if args.preflight_only:
        write(out / f'preflight_{args.index:02d}.json', dict(passed=True, reference_initial_error=initial_error))
        task.close_env()
        print('TASK7_SCENE_PREFLIGHT_PASSED', c['condition'], args.index, flush=True)
        return
    video = out / 'video' / f'episode{args.index}.mp4'
    video.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen([os.environ.get('DREAM_ROBOTWIN_FFMPEG', '/usr/bin/ffmpeg'),
        '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
        '-video_size', '640x480', '-framerate', '10', '-i', '-', '-pix_fmt', 'yuv420p',
        '-c:v', 'libx264', '-crf', '23', str(video)], stdin=subprocess.PIPE)
    task._set_eval_video_ffmpeg(encoder)
    task.eval_video_path = None
    original_step = task.scene.step
    steps = [0]
    def video_step():
        original_step()
        steps[0] += 1
        if steps[0] % 25 == 0:
            task._update_render()
            task.cameras.update_picture()
            encoder.stdin.write(np.ascontiguousarray(task.cameras.get_rgb()['head_camera']['rgb']).tobytes())
    task.scene.step = video_step
    encoder.stdin.write(np.ascontiguousarray(head).tobytes())
    client = native.build_policy_client(dict(protocol='ws', host='127.0.0.1', port=c['port'],
        xpolicylab_root=c['xpolicylab_root'], evaluation_id='task7-' + c['condition'],
        trial_id=str(args.index), action_case_id=c['condition']))
    native.prepare_policy_case(client, config['task_name'], reference['seed'], prompt, 'ee')
    native.reset_policy(client)
    task.eval_success = False
    task.take_action_cnt = 0
    initial_ee = {arm: np.asarray(task.get_arm_pose(arm)[:3]) for arm in ('left', 'right')}
    max_motion = {arm: 0. for arm in initial_ee}
    first_opened = None
    chunks = 0
    try:
        while not native.is_episode_end(task):
            obs = task.get_obs()
            xobs = native.robotwin_obs_to_xpolicylab(obs, instruction=prompt, env_idx=0, frequency=30, task_env=task)
            client.call(func_name='update_obs', obs=xobs)
            actions = native.normalize_action_chunk(client.call(func_name='get_action'))
            assert len(actions) == c['action_chunk'] == 25
            for action in actions[:c['execution_horizon']]:
                flat, mode = native.xpolicylab_action_to_robotwin(action, action_type='ee', current_observation=obs)
                assert mode == 'ee' and flat.shape == (16,) and np.isfinite(flat).all()
                task.take_action(flat, action_type='ee')
                for arm in initial_ee:
                    max_motion[arm] = max(max_motion[arm], float(np.linalg.norm(np.asarray(task.get_arm_pose(arm)[:3]) - initial_ee[arm])))
                if first_opened is None:
                    opened = [(name, float(actor.get_qpos()[0])) for name, actor in task.drawers.items()]
                    first_opened = next((name for name, value in sorted(opened, key=lambda row: -row[1]) if value >= .01), None)
                if native.is_episode_end(task):
                    break
                obs = task.get_obs()
            chunks += 1
            write(out / 'current_episode.json', dict(index=args.index, chunks=chunks,
                control_steps=task.take_action_cnt, outcome=task.outcome(), max_arm_motion_m=max_motion))
            print('TASK7_POLICY_CHUNK_EXECUTED', c['condition'], args.index, chunks, flush=True)
        outcome = task.outcome()
        success = bool(task.eval_success)
    finally:
        task.scene.step = original_step
        task._del_eval_video_ffmpeg()
        code = encoder.wait(timeout=30)
        native.close_policy_client(client)
    assert code == 0 and video.stat().st_size > 0
    row = dict(task_protocol=c['task_protocol'],episode_index=args.index, seed=reference['seed'], condition=c['condition'],
        prompt=prompt, target=spec['target'], expected_arm=spec['expected_arm'],
        success=success, outcome=outcome, video=str(video), chunks=chunks,
        control_steps=task.take_action_cnt, max_arm_motion_m=max_motion,
        first_opened_drawer=first_opened, reference_initial_error=initial_error,
        success_criterion=CRITERION, minimum_opening_m=0.05,
        seconds=time.monotonic() - started)
    write(receipt, row)
    task.close_env()
    print('TASK7_EPISODE_COMPLETED', json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
