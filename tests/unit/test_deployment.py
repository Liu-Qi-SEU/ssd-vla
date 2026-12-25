"""Regression coverage for existing workstation checkouts and policy-only deployments."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from deploy import DeployError, apply_dream_patch, existing_or_clone
from dream_robotwin.soft_feedback.runtime import policy_dtype


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, text=True,
                          capture_output=True).stdout.strip()


def test_existing_manual_patch_and_wrong_version_preserve_local_work(tmp_path):
    repo = tmp_path / 'backend'
    repo.mkdir()
    git(repo, 'init')
    source = repo / 'source'
    source.write_text('old\n')
    git(repo, 'add', 'source')
    git(repo, '-c', 'user.name=Test', '-c', 'user.email=test@example.org', 'commit', '-m', 'base')
    base = git(repo, 'rev-parse', 'HEAD')
    source.write_text('patched\n')
    patches = tmp_path / 'integrations'
    patches.mkdir()
    (patches / 'dream-vlx.patch').write_text(git(repo, 'diff') + '\n')
    apply_dream_patch(tmp_path, repo)  # manually applied, no marker
    git(repo, 'restore', 'source')
    (repo / '.ssd_vla_patch_sha256').write_text('stale')
    apply_dream_patch(tmp_path, repo)
    existing_or_clone(repo, '', base, offline=True)
    assert source.read_text() == 'patched\n'
    source.write_text('local edits\n')
    with pytest.raises(DeployError):
        existing_or_clone(repo, '', '0' * 40, offline=True)
    assert source.read_text() == 'local edits\n'


def test_native_precision_on_turing_and_ampere(monkeypatch):
    for arch, expected in [((7, 5), torch.float16), ((8, 0), torch.bfloat16)]:
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: arch)
        assert policy_dtype(torch.device('cuda:0')) == expected
    assert policy_dtype(torch.device('cpu')) == torch.float32


def test_standalone_bimanual_action_order(monkeypatch):
    pytest.importorskip('transformers')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'simulation'))
    from policy.inference import state_vector, unpack_actions
    row = np.array([1, 2, 3, 1, 0, 0, 0, .2, 4, 5, 6, 1, 0, 0, 0, .8], dtype=np.float32)
    action, = unpack_actions(row[None])
    np.testing.assert_allclose(action['right_ee_pose'], [4, 5, 6, 1, 0, 0, 0])
    np.testing.assert_allclose(action['left_ee_joint_state'], [.2])
    np.testing.assert_allclose(state_vector({'state': action}),
                               [1, 2, 3, 0, 0, 0, .2, 4, 5, 6, 0, 0, 0, .8])
