"""Read-only motion and reward audit of the verified Stride2 physical traces."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'stagnation_diagnostic'
OUT.mkdir(exist_ok=True)
DATA = ROOT / 'datasets/d100_stride2.npz'
JOINTS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
STEPS = ((0, 200), (200, 400), (400, 600))
THRESHOLDS = ((0.005, 0.001), (0.01, 0.005), (0.02, 0.01))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def describe(a):
    a = np.asarray(a, dtype=np.float64)
    return dict(n=int(a.size), mean=float(a.mean()), median=float(np.median(a)),
                p10=float(np.quantile(a, .1)), p90=float(np.quantile(a, .9)))


def group_report(rows, selected):
    r = {key: value[selected] for key, value in rows.items()}
    if len(r['seed']) == 0:
        return dict(windows=0)
    seeds = np.unique(r['seed'])
    result = dict(episodes=int(len(seeds)), windows=int(len(r['seed'])),
                  joint_endpoint_rms=describe(r['joint_rms']),
                  joint_within_step_rms=describe(r['joint_step_rms']),
                  joint_path_length=describe(r['joint_path']),
                  shoe_max_displacement_m=describe(r['shoe_max_m']),
                  adjacent_feature_rms=describe(r['adjacent_feature_rms']),
                  feature_endpoint_rms=describe(r['feature_endpoint_rms']),
                  reward=describe(r['reward']),
                  abs_reward_change=describe(r['reward_delta']),
                  reward_ge_095=float(np.mean(r['reward'] >= .95)),
                  reward_ge_099=float(np.mean(r['reward'] >= .99)),
                  shoe_lt_1mm=float(np.mean(r['shoe_max_m'] < .001)),
                  shoe_lt_5mm=float(np.mean(r['shoe_max_m'] < .005)),
                  shoe_lt_10mm=float(np.mean(r['shoe_max_m'] < .01)),
                  stage_unchanged=float(np.mean(~r['stage_changed'])))
    result['thresholds'] = {}
    for arm, shoe in THRESHOLDS:
        quiet = (r['joint_rms'] < arm) & (r['shoe_max_m'] < shoe)
        per_episode = [float(np.mean(quiet[r['seed'] == seed])) for seed in seeds]
        key = f'arm_rms_lt_{arm}_shoe_lt_{shoe}m'
        result['thresholds'][key] = dict(window_fraction=float(quiet.mean()),
                                          episode_mean_fraction=float(np.mean(per_episode)),
                                          episode_median_fraction=float(np.median(per_episode)))
    return result


def longest_quiet_span(starts, quiet, end):
    """Union duration of the longest run of overlapping Stride2 quiet H10 windows."""
    best = 0
    begin = None
    run_end = None
    for start, yes, stop in zip(starts, quiet, end):
        if yes:
            if begin is None or start > run_end:
                begin = int(start)
            run_end = int(stop)
            best = max(best, run_end - begin)
        else:
            begin = None
            run_end = None
    return best


def main():
    with np.load(DATA, allow_pickle=False) as d:
        seed = d['scene_seed'].astype(np.int32)
        start = d['start'].astype(np.int32)
        end = d['end'].astype(np.int32)
        success = d['episode_success'].astype(bool)
        original = d['original'].astype(bool)
        reward = d['reward'].astype(np.float64)
    n = len(seed)
    joint_rms = np.empty(n)
    joint_step_rms = np.empty(n)
    joint_path = np.empty(n)
    shoe_max_m = np.empty(n)
    adjacent_feature_rms = np.empty(n)
    feature_endpoint_rms = np.empty(n)
    stage_changed = np.empty(n, dtype=bool)
    reward_delta = np.empty(n)
    episodes = []
    trace_hashes = {}
    for item in np.unique(seed):
        ix = np.where(seed == item)[0]
        path = ROOT / 'physical_trace' / f'{item}_full.npz'
        report = json.loads(path.with_suffix('.json').read_text())
        if sha256(path) != report['trace_sha256']:
            raise ValueError(f'trace SHA mismatch: {item}')
        trace_hashes[str(item)] = report['trace_sha256']
        with np.load(path, allow_pickle=False) as t:
            state = t['state'].astype(np.float64)
            shoes = t['geometry'][:, :2].astype(np.float64)
            features = t['features'].astype(np.float64)
            stage = t['task_stage']
            length = int(t['length'])
            outcome = bool(t['success'])
            if outcome != bool(success[ix[0]]) or int(end[ix].max()) != length:
                raise ValueError(f'outcome/length mismatch: {item}')
            feature_step = np.sqrt(np.mean(np.diff(features, axis=0) ** 2, axis=1))
            for j in ix:
                a, b = int(start[j]), int(end[j])
                joint_rms[j] = np.sqrt(np.mean((state[b, JOINTS] - state[a, JOINTS]) ** 2))
                within = np.diff(state[a:b + 1, JOINTS], axis=0)
                joint_step_rms[j] = np.sqrt(np.mean(within ** 2))
                joint_path[j] = np.linalg.norm(within, axis=1).sum()
                shoe_max_m[j] = np.linalg.norm(shoes[a + 1:b + 1] - shoes[a], axis=2).max()
                adjacent_feature_rms[j] = feature_step[a:b].mean()
                feature_endpoint_rms[j] = np.sqrt(np.mean((features[b] - features[a]) ** 2))
                stage_changed[j] = bool(np.any(stage[a + 1:b + 1] != stage[a]))
                reward_delta[j] = abs(float(t['d_score'][b]) - float(t['d_score'][a]))
        quiet = (joint_rms[ix] < .01) & (shoe_max_m[ix] < .005)
        order = np.argsort(start[ix])
        episodes.append(dict(seed=int(item), success=outcome, length=length,
                             windows=int(len(ix)), quiet_fraction=float(quiet.mean()),
                             longest_quiet_span_steps=longest_quiet_span(start[ix][order],
                                 quiet[order], end[ix][order]),
                             reward_median=float(np.median(reward[ix]))))
    rows = dict(seed=seed, start=start, end=end, success=success, original=original,
                reward=reward, joint_rms=joint_rms,
                joint_step_rms=joint_step_rms, joint_path=joint_path,
                shoe_max_m=shoe_max_m, reward_delta=reward_delta,
                adjacent_feature_rms=adjacent_feature_rms,
                feature_endpoint_rms=feature_endpoint_rms,
                stage_changed=stage_changed)
    np.savez_compressed(OUT / 'window_metrics.npz', **rows)
    mask_all = np.ones(n, dtype=bool)
    result = dict(protocol='verified D100 physical trace; H10 windows with stride2',
                  input_dataset_sha256=sha256(DATA), trace_sha256=trace_hashes,
                  metric_definitions=dict(joint_endpoint_rms='RMS of end minus start across 12 arm joints; grippers excluded',
                    shoe_max_displacement_m='Maximum Euclidean displacement from window start across left and right shoe and all physical steps in window; box excluded',
                    joint_within_step_rms='RMS of adjacent physical-step changes across 12 arm joints over the window',
                    joint_path_length='Sum of adjacent physical-step 12-joint Euclidean displacements over the window',
                    adjacent_feature_rms='Mean per-step RMS L2 distance in 1536D frozen ResNet features over the window',
                    quiet='joint endpoint RMS < 0.01 and shoe maximum displacement < 0.005m; threshold sensitivity also reported',
                    longest_quiet_span_steps='Union span of consecutive overlapping Stride2 windows satisfying the quiet criterion'),
                  overall=group_report(rows, mask_all),
                  success=group_report(rows, success),
                  failure=group_report(rows, ~success),
                  success_first200=group_report(rows, success & (start < 200)),
                  failure_first200=group_report(rows, ~success & (start < 200)),
                  failure_time_buckets={f'{a}-{b}':group_report(rows, (~success) &
                      (start >= a) & (start < b)) for a,b in STEPS},
                  episodes=episodes)
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('overall', 'success', 'failure')}, indent=2))


if __name__ == '__main__':
    main()
