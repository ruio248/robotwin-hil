"""CPU-only parity of frozen D100/D50 SARSA validation with archived curves."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch


REPO = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
BASE = REPO / 'outputs/offline_q_oracle_benchmark_20261130'
OLD = REPO / 'outputs/failure_shoes_20261129/place_dual_shoes'
OUT = REPO / 'outputs/sliding_window_q_learning_20261130'
sys.path.insert(0, str(BASE))
from train_offline_q import Q, evaluate, load_data, mlp


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    torch.set_num_threads(4)
    split = json.loads((OLD / 'split.json').read_text())
    payload = torch.load(OLD / 'models/d.pt', map_location='cpu', weights_only=False)
    d = mlp(1550).eval()
    d.load_state_dict(payload['model'])
    d.requires_grad_(False)
    validation = load_data(OLD, split['validation'], d, payload['normalization'], 'cpu')
    assert len(validation['reward']) == 409
    expected_extra = json.loads((BASE / 'extra_train.json').read_text())
    rows = []
    for size in (50, 100):
        expected_train = split['train'] + (expected_extra if size == 100 else [])
        for seed in (1042, 2042, 3042):
            folder = BASE / 'jg_runs/sarsa' / str(size) / str(seed)
            curve = json.loads((folder / 'curve.json').read_text())
            for step in (1000, 3000, 5000, 10000):
                path = folder / f'q_{step}.pt'
                saved = torch.load(path, map_location='cpu', weights_only=False)
                assert (saved['method'], saved['seed'], saved['step']) == ('sarsa', seed, step)
                assert saved['train_ids'] == expected_train
                assert saved['validation_ids'] == split['validation']
                assert all(torch.equal(saved['normalization'][key], payload['normalization'][key])
                           for key in payload['normalization'])
                model = Q(saved['normalization']).eval()
                model.load_state_dict(saved['model'])
                actual = evaluate(model, validation)
                expected = next(row['validation'] for row in curve if row['step'] == step)
                errors = {key: abs(actual[key] - expected[key]) for key in actual}
                assert max(errors.values()) < 1e-4, (size, seed, step, errors)
                rows.append(dict(data_size=size, seed=seed, step=step,
                                 checkpoint_sha256=sha(path), validation=actual,
                                 max_abs_curve_error=max(errors.values())))
    command = [sys.executable, str(BASE / 'verify_transition_equivalence.py')]
    parity = subprocess.run(command, cwd=REPO, text=True, capture_output=True, check=True)
    assert 'historical shoes D50 transition equivalence verified' in parity.stdout
    result = dict(status='passed', device='cpu', frozen_discriminator_sha256=sha(OLD / 'models/d.pt'),
                  validation_episodes=10, validation_query_transitions=409,
                  checkpoint_count=len(rows), checkpoints=rows,
                  d50_historical_transition_parity=parity.stdout,
                  max_abs_validation_curve_error=max(row['max_abs_curve_error'] for row in rows))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'STRIDE10_PARITY.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'device', 'checkpoint_count',
                       'validation_query_transitions', 'max_abs_validation_curve_error')}, indent=2))


if __name__ == '__main__':
    main()
