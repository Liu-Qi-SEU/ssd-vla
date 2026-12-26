"""Control timing shared by the workstation launcher and both simulators."""
import argparse
import os

PREDICTION_HORIZON = 25
MAX_CALLS = 250


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('请输入正整数')
    return number


def inference_calls(value):
    number = positive_int(value)
    if number > MAX_CALLS:
        raise argparse.ArgumentTypeError(f'每次预测的推理轮数应在 1–{MAX_CALLS} 之间')
    return number


def execution_steps(value):
    number = positive_int(value)
    if number > PREDICTION_HORIZON:
        raise argparse.ArgumentTypeError(f'每次预测后最多执行 {PREDICTION_HORIZON} 步')
    return number


def add_rollout_options(parser):
    parser.add_argument('-c', '--calls', '--inference-steps', type=inference_calls, default=2,
                        metavar='N', help=f'每次预测的推理轮数，1–{MAX_CALLS}，默认 2')
    parser.add_argument('-e', '--exec', '--exec-steps', '--execution-horizon',
                        dest='execution_horizon', type=execution_steps, default=PREDICTION_HORIZON,
                        metavar='N', help='每次预测后执行前多少步再重新观测，1–25，默认 25')
    parser.add_argument('-m', '--max-steps', type=positive_int, metavar='N',
                        help='每场最多执行的控制步数，默认使用所选场景的上限')


def run_label(args, default_limit):
    label = f'calls{args.calls}'
    limit = args.max_steps or default_limit
    if args.execution_horizon != PREDICTION_HORIZON or limit != default_limit:
        label += f'-exec{args.execution_horizon}-max{limit}'
    return label


def action_prefixes(limit, horizon):
    """Number of actions to execute from each fresh prediction, including the tail."""
    for start in range(0, limit, horizon):
        yield min(horizon, limit - start)


def report_progress(steps, limit, chunks):
    if os.getenv('SSD_VLA_WORKSTATION'):
        print(f'SSD_VLA_PROGRESS {steps} {limit} {chunks}', flush=True)
