"""Audit immutable D100 filtering inputs before any model training."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from filtering import aligned_mask, bootstrap_reference_counts, sampling_probabilities


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for piece in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    return dict(n=int(len(a)), mean=float(a.mean()), median=float(np.median(a)),
                p10=float(np.quantile(a, .1)), p90=float(np.quantile(a, .9)))


def run(dataset_path, metrics_path, output):
    with np.load(dataset_path, allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    with np.load(metrics_path, allow_pickle=False) as z:
        metrics = {key: z[key] for key in z.files}
    mask = aligned_mask(data, metrics)
    if len(mask) != 18536 or int(mask.sum()) != 5656 or int((~mask).sum()) != 12880:
        raise ValueError('Stride2 mask count changed from locked protocol')
    if int(data['original'].sum()) != 3861 or int((mask & data['original']).sum()) != 1174:
        raise ValueError('Stride10 original-query mask count changed')
    if not np.array_equal(data['next_action_valid'], ~data['done']):
        raise ValueError('original Bellman next-action mask changed')
    result = dict(dataset_sha256=digest(dataset_path), metrics_sha256=digest(metrics_path),
                  mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                  mask_definition='failure and start>=200 and joint_rms<0.01 and shoe_max_m<0.005 and reward>=0.95',
                  strides={})
    for stride in (10, 2):
        selected = data['original'] if stride == 10 else np.ones(len(mask), dtype=bool)
        sub = {key: value[selected] for key, value in data.items()}
        submask = mask[selected]
        boot = bootstrap_reference_counts(sub['scene_seed'], sub['start'], sub['end'],
                                          sub['done'], submask)
        # A next action can exist without a separate sampled sliding row near
        # terminal time. The immutable next_state/next_action tensor remains
        # the Bellman source; count such rows without relabeling them terminal.
        groups = {}
        for variant in ('baseline', 'soft', 'hard'):
            p = sampling_probabilities(submask, variant)
            keep = p > 0
            draws = 10000 * 256
            seeds = np.unique(sub['scene_seed'])
            groups[variant] = dict(total_rows=int(len(submask)), sampled_rows=int(keep.sum()),
                stagnant_rows=int(submask.sum()), removed_terminal=int(np.sum(submask & sub['done']))
                if variant == 'hard' else 0,
                success_rows=int(np.sum(keep & sub['episode_success'])),
                failure_rows=int(np.sum(keep & ~sub['episode_success'])),
                time_bins={f'{a}-{b}':int(np.sum(keep & (sub['start'] >= a) & (sub['start'] < b)))
                           for a, b in ((0, 200), (200, 400), (400, 600))},
                reward=stats(sub['reward'][keep]), mc_return=stats(sub['mc_return'][keep]),
                episode_rows={str(int(s)):int(np.sum(keep & (sub['scene_seed'] == s))) for s in seeds},
                sampling_ess=float(1 / np.square(p).sum()),
                sampling_ess_over_rows=float(1 / (len(p) * np.square(p).sum())),
                stagnant_sample_probability=float(p[submask].sum()),
                expected_draws_per_stagnant_row=float(draws * p[submask].mean()),
                expected_draws_per_normal_row=float(draws * p[~submask].mean()),
                expected_total_stagnant_draws=float(draws * p[submask].sum()))
        result['strides'][str(stride)] = dict(masked_rows=int(submask.sum()),
            hard_retained=int((~submask).sum()),
            bootstrap_to_filtered=boot, groups=groups)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = run(args.dataset, args.metrics, args.output)
    print(json.dumps({stride: {k: v[k] for k in ('masked_rows', 'hard_retained', 'bootstrap_to_filtered')}
                      for stride, v in out['strides'].items()}, indent=2))
