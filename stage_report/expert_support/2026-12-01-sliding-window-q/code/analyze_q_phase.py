"""Diagnose the development-locked Stride2 Q on verified training windows."""
import json
import sys

import numpy as np
import torch

from dataset import BASE, OUT, digest
from lock_development_selection import choose

sys.path.insert(0, str(BASE))
from train_offline_q import Q

PHASES = (0, 2, 4, 6, 8)
FIELDS = {'feature': (1536,), 'state': (14,), 'action': (10, 14),
          'time': (1,), 'reward': (), 'mc_return': (), 'phase': (), 'original': ()}


def locked_checkpoint():
    """Resolve the 10k model from the frozen development rule, not a CLI choice."""
    development_file = OUT/'oracle_development_evaluation.json'
    lock = json.loads((OUT/'oracle_selection_lock.json').read_text())
    development = json.loads(development_file.read_text())
    if (development['stage'] != 'development' or len(development['anchors']) != 8 or
            lock['selection_basis'] != 'development_only' or
            lock['development_evaluation_sha256'] != digest(development_file)):
        raise ValueError('Development selection evidence is incomplete or changed')
    key = choose(development['models'], 'stride2')
    if lock['sliding_model_key'] != key or not key.endswith('/step10000'):
        raise ValueError('Phase model differs from development-locked Stride2 checkpoint')
    seed = int(key.split('/')[1].removeprefix('seed'))
    if seed not in (1042, 2042, 3042):
        raise ValueError('Unexpected selected seed')
    checkpoint = OUT/'training/stride2'/str(seed)/'q_10000.pt'
    if digest(checkpoint) != development['models'][key]['checkpoint_sha256']:
        raise ValueError('Selected checkpoint differs from development evaluation')
    dataset = OUT/'datasets/d100_stride2.npz'
    stats = json.loads((OUT/'datasets/d100_stride2_statistics.json').read_text())
    training = json.loads((OUT/'TRAINING_COMPLETE.json').read_text())
    if (stats['stride'] != 2 or stats['training_transitions'] != 18536 or
            stats['original_query_transitions'] != 3861 or
            training['seeds'] != [1042, 2042, 3042] or
            stats['dataset_sha256'] != digest(dataset) or
            training['dataset_sha256'] != stats['dataset_sha256']):
        raise ValueError('Verified Stride2 dataset or training completion changed')
    return key, checkpoint


def validate_data(data):
    n = len(data['reward'])
    if n != 18536:
        raise ValueError(f'Expected 18536 verified Stride2 rows, got {n}')
    for name, shape in FIELDS.items():
        if name not in data or data[name].shape != (n, *shape):
            raise ValueError(f'Invalid phase dataset field: {name}')
    if any(data[name].dtype != np.float32 for name in
           ('feature', 'state', 'action', 'time', 'reward', 'mc_return')):
        raise ValueError('Q inputs and targets must be float32, as in Stride2 training')
    if (data['phase'].dtype.kind not in 'iu' or
            data['original'].dtype != np.bool_ or
            int(data['original'].sum()) != 3861 or
            not np.all(data['phase'][data['original']] == 0)):
        raise ValueError('Original query phase or count differs')
    for name in ('feature', 'state', 'action', 'time', 'reward', 'mc_return'):
        if not np.isfinite(data[name]).all():
            raise ValueError(f'Nonfinite phase dataset field: {name}')
    if set(np.unique(data['phase'])) != set(PHASES):
        raise ValueError('Unexpected or missing Stride2 query phase')


def phase_statistics(data, q):
    """MC errors on observed windows; reward stats come from the frozen dataset."""
    n = len(data['reward'])
    if (len(q) != n or not np.isfinite(q).all() or
            not np.isfinite(data['reward']).all() or
            not np.isfinite(data['mc_return']).all() or
            set(np.unique(data['phase'])) != set(PHASES)):
        raise ValueError('Incomplete or nonfinite phase diagnostics')
    error = (np.asarray(q, dtype=np.float64)-data['mc_return'].astype(np.float64))**2
    result = {}
    for phase in PHASES:
        ix = data['phase'] == phase
        result[str(phase)] = dict(count=int(ix.sum()),
            mc_mse=float(error[ix].mean()), mc_rmse=float(np.sqrt(error[ix].mean())),
            mc_return_mean=float(data['mc_return'][ix].mean()),
            reward_mean=float(data['reward'][ix].mean()),
            reward_std=float(data['reward'][ix].std()),
            q_mean=float(q[ix].mean()), q_std=float(q[ix].std()))
    return result


def main():
    key, checkpoint = locked_checkpoint()
    dataset = OUT/'datasets/d100_stride2.npz'
    with np.load(dataset, allow_pickle=False) as source:
        data = {name: source[name] for name in FIELDS}
    validate_data(data)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    seed = int(key.split('/')[1].removeprefix('seed'))
    if (payload['dataset_sha256'] != digest(dataset) or
            payload['seed'] != seed or payload['stride'] != 2 or
            payload['step'] != 10000 or payload['method'] != 'sarsa_style'):
        raise ValueError('Q checkpoint metadata differs from locked Stride2 run')
    if not all(torch.isfinite(value).all() for value in payload['model'].values()):
        raise ValueError('Nonfinite Q checkpoint parameter')
    torch.set_num_threads(4)
    model = Q(payload['normalization']).eval().float()
    model.load_state_dict(payload['model'])
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(data['reward']), 1024):
            end = start+1024
            predictions.append(model(
                torch.from_numpy(data['feature'][start:end]),
                torch.from_numpy(data['state'][start:end]),
                torch.from_numpy(data['action'][start:end]),
                torch.from_numpy(data['time'][start:end])).cpu().numpy())
    q = np.concatenate(predictions)
    groups = phase_statistics(data, q)
    error = (q.astype(np.float64)-data['mc_return'].astype(np.float64))**2
    result = dict(stage='development_locked', model_key=key,
        selection_lock_sha256=digest(OUT/'oracle_selection_lock.json'),
        development_evaluation_sha256=digest(OUT/'oracle_development_evaluation.json'),
        checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
        dataset=str(dataset), dataset_sha256=digest(dataset),
        dataset_statistics_sha256=digest(OUT/'datasets/d100_stride2_statistics.json'),
        training_complete_sha256=digest(OUT/'TRAINING_COMPLETE.json'),
        count=len(q), original_query_count=int(data['original'].sum()),
        phase=groups,
        original_query_mc_mse=float(error[data['original']].mean()),
        extra_window_mc_mse=float(error[~data['original']].mean()))
    target = OUT/'PHASE_DIAGNOSTICS.json'
    target.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
