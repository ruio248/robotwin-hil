"""Compare D scores on the archived, motion-audited Stride2 windows."""
import argparse
import json
from pathlib import Path

import numpy as np

from d_stride_ablation import ROOT, TRACE
from evaluate_d_stride import RESULTS, model, score

WINDOWS = Path(__file__).resolve().parents[2] / 'stage_report/expert_support/2026-12-01-sliding-window-q/stagnation_diagnostic/window_metrics.npz'
EXTRA = Path('/hdd/robotwin-hil-worktrees/advantage-dstride-source/extra_train.json')


def describe(values):
    values = np.asarray(values, dtype=float)
    return dict(count=int(len(values)), mean=float(values.mean()) if len(values) else None,
                saturation_fraction=float(np.mean((values < .01) | (values > .99))) if len(values) else None)


def main(seed):
    directory = RESULTS / f'd_stride_seed{seed}'
    split = json.loads((ROOT / 'split.json').read_text())
    heldout = set(json.loads(EXTRA.read_text()))
    with np.load(WINDOWS) as archive:
        windows = {key: archive[key].copy() for key in archive.files}
    scores = {}
    for name, path in dict(old=ROOT/'models/d.pt', str10=directory/'d_stride10.pt',
                           str2=directory/'d_stride2.pt').items():
        network, norm = model(path)
        all_scores = np.empty(len(windows['seed']), dtype=float)
        adjacent = []
        for episode in np.unique(windows['seed']):
            indices = np.flatnonzero(windows['seed'] == episode)
            with np.load(TRACE / f'{episode}_full.npz') as trace:
                steps = windows['start'][indices]
                assert int(steps.max()) < len(trace['features'])
                all_scores[indices] = score(network, norm, trace['features'][steps], trace['state'][steps])
                nearby = score(network, norm, trace['features'][::2], trace['state'][::2])
                adjacent.extend(np.abs(np.diff(nearby)))
        masks = dict(train=np.isin(windows['seed'], split['train']),
                     heldout=np.isin(windows['seed'], list(heldout)),
                     success=windows['success'], failure=~windows['success'],
                     high_motion=(windows['joint_rms'] >= .01) | (windows['shoe_max_m'] >= .005),
                     low_motion=(windows['joint_rms'] < .01) & (windows['shoe_max_m'] < .005),
                     failed_early=(~windows['success']) & (windows['start'] < 200),
                     failed_late=(~windows['success']) & (windows['start'] >= 400),
                     failed_late_low=(~windows['success']) & (windows['start'] >= 400) &
                                     (windows['joint_rms'] < .01) & (windows['shoe_max_m'] < .005))
        result = {key:describe(all_scores[mask]) for key,mask in masks.items()}
        result['adjacent_stride2_score_change'] = describe(adjacent)
        result['time_curve'] = []
        for lower in range(0, 600, 50):
            band = (windows['start'] >= lower) & (windows['start'] < lower + 50)
            result['time_curve'].append(dict(start=lower,success=describe(all_scores[band & windows['success']]),
                                             failure=describe(all_scores[band & ~windows['success']])))
        scores[name] = result
    (directory/'stagnation_evaluation.json').write_text(json.dumps(scores,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    main(parser.parse_args().seed)
