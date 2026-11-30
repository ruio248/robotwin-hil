"""Build sliding H10 Q data only from exact, archived-action simulator replay."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from window import make_windows, materialize_window
from replay_validation import validate_operational_replay_gate


REPO = Path(os.environ.get('SLIDING_REPO','/hdd/robotwin-hil-worktrees/dagger-audit'))
BASE = Path(os.environ.get('SLIDING_BASE',str(REPO/'outputs/offline_q_oracle_benchmark_20261130')))
OLD = Path(os.environ.get('SLIDING_OLD',str(REPO/'outputs/failure_shoes_20261129/place_dual_shoes')))
NEW = Path(os.environ.get('SLIDING_NEW',str(BASE/'collect50/place_dual_shoes')))
OUT = Path(os.environ.get('SLIDING_OUT',str(REPO/'outputs/sliding_window_q_learning_20261130')))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_trace_manifest(trace_file, report, source_hash, d_hash, encoder_hash):
    """Bind every cached trace to its independently checked replay report."""
    assert report['trace_sha256'] == digest(trace_file)
    assert report['source_sha256'] == source_hash
    assert report['discriminator_sha256'] == d_hash
    assert report['encoder_sha256'] == encoder_hash
    assert report['rgb_exact'] is True
    assert report['state_max_abs_error'] == 0
    assert report['geometry_max_abs_error'] <= 1e-6
    assert report['query_boundaries_checked'] >= 2


def build_episode_rows(archive, trace, original_scores, *, stride, horizon=10, gamma=.9):
    length = int(trace['length'])
    steps = np.asarray(archive['steps'])
    assert steps[0] == 0 and steps[-1] == length
    assert np.array_equal(steps[:-1], np.arange(len(steps)-1)*horizon)
    assert np.array_equal(trace['query_actions'], archive['actions'])
    assert np.array_equal(trace['physical_actions'],
                          archive['actions'].reshape(-1, archive['actions'].shape[-1])[:length])
    assert np.array_equal(trace['state'][steps], archive['query_state'])
    assert np.max(np.abs(trace['features'][steps]-archive['query_features'])) <= 1e-4
    assert len(original_scores) == len(steps)
    assert np.max(np.abs(trace['d_score'][steps]-original_scores)) <= 1e-4
    assert int(archive['limit']) == int(trace['limit'])
    rows = []
    for spec in make_windows(length, stride, horizon):
        row = materialize_window(trace, spec, horizon)
        if spec.original:
            query = spec.start // horizon
            assert spec.end == int(steps[query+1])
            row.update(feature=archive['query_features'][query],
                       state=archive['query_state'][query],
                       next_feature=archive['query_features'][query+1],
                       next_state=archive['query_state'][query+1],
                       time=1-float(steps[query])/int(archive['limit']),
                       next_time=1-float(steps[query+1])/int(archive['limit']),
                       reward=float(original_scores[query+1]),
                       mc_return=float(sum(gamma**k*float(value)
                            for k,value in enumerate(original_scores[query+1:]))))
        rows.append(row)
    return rows


def pack_rows(rows, *, scene_seed, episode_success=None):
    if not rows:
        raise ValueError('empty episode')
    action_shape = np.asarray(rows[0]['action']).shape
    for row in rows:
        assert np.asarray(row['action']).shape == action_shape
        assert row['next_action'] is None or np.asarray(row['next_action']).shape == action_shape
    def stack(name):
        return np.stack([row[name] for row in rows]).astype(np.float32)
    return dict(feature=stack('feature'),state=stack('state'),action=stack('action'),
                time=stack('time')[:,None],reward=stack('reward'),
                next_feature=stack('next_feature'),next_state=stack('next_state'),
                next_action=np.stack([
                    row['next_action'] if row['next_action'] is not None else np.zeros(action_shape)
                    for row in rows]).astype(np.float32),
                next_time=stack('next_time')[:,None],
                next_action_valid=np.array([row['next_action'] is not None for row in rows]),
                done=np.array([row['done'] for row in rows]),
                original=np.array([row['original'] for row in rows]),
                partial=np.array([row['partial'] for row in rows]),
                phase=np.array([row['phase'] for row in rows],dtype=np.int8),
                start=np.array([row['start'] for row in rows],dtype=np.int32),
                end=np.array([row['end'] for row in rows],dtype=np.int32),
                mc_return=stack('mc_return'),
                scene_seed=np.full(len(rows),scene_seed,dtype=np.int32),
                episode_success=np.full(len(rows),bool(episode_success)))


def original_query_scores(archive, d, norm):
    import torch
    with torch.inference_mode():
        f = torch.as_tensor(archive['query_features'],dtype=torch.float32)
        state = torch.as_tensor(archive['query_state'],dtype=torch.float32)
        x = torch.cat((f,(state-norm['state_mean'])/norm['state_scale']),dim=1)
        return d(x).flatten().sigmoid().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stride',type=int,choices=(10,5,2,1),required=True)
    args = parser.parse_args()
    import torch
    sys.path.insert(0,str(BASE))
    from train_offline_q import mlp
    audit = json.loads((OUT/'DATA_AUDIT.json').read_text())
    assert audit['intermediate_observations_in_archives'] is False
    assert (OUT/'gate/420000_comparison.json').is_file()
    gate = json.loads((OUT/'gate/420000_comparison.json').read_text())
    assert gate.get('operational_evidence')==validate_operational_replay_gate(gate)
    bulk=json.loads((OUT/'BULK_REPLAY_COMPLETE.json').read_text())
    assert bulk['episodes']==90 and bulk['gate_sha256']==digest(OUT/'gate/420000_comparison.json')
    payload = torch.load(OLD/'models/d.pt',map_location='cpu',weights_only=False)
    d = mlp(1550).eval()
    d.load_state_dict(payload['model'])
    d.requires_grad_(False)
    assert digest(OLD/'models/d.pt') == gate['first_run']['discriminator_sha256']
    started = time.monotonic()
    episodes = []
    episode_stats = []
    for seed in audit['splits']['d100_train']:
        record = audit['episodes'][str(seed)]
        source = REPO/record['path']
        trace_file = OUT/'physical_trace'/f'{seed}_full.npz'
        trace_report_file=trace_file.with_suffix('.json')
        assert source.is_file() and trace_file.is_file() and trace_report_file.is_file(), seed
        assert digest(source) == record['sha256'], seed
        trace_report=json.loads(trace_report_file.read_text())
        validate_trace_manifest(trace_file,trace_report,record['sha256'],
            gate['first_run']['discriminator_sha256'],gate['first_run']['encoder_sha256'])
        with np.load(source) as data:
            archive = {key:data[key] for key in data.files}
        with np.load(trace_file) as data:
            trace = {key:data[key] for key in data.files}
        assert str(trace['source_sha256']) == record['sha256'], seed
        assert str(trace['discriminator_sha256']) == gate['first_run']['discriminator_sha256']
        assert str(trace['encoder_sha256']) == gate['first_run']['encoder_sha256']
        assert bool(trace['success']) == record['success']
        scores = original_query_scores(archive,d,payload['normalization'])
        rows = build_episode_rows(archive,trace,scores,stride=args.stride)
        packed = pack_rows(rows,scene_seed=seed,episode_success=bool(archive['success']))
        assert int(packed['original'].sum()) == record['query_transitions']
        episodes.append(packed)
        episode_stats.append(dict(scene_seed=seed,success=bool(archive['success']),
            original_rows=int(packed['original'].sum()),extra_rows=int((~packed['original']).sum()),
            partial_original_rows=int(packed['partial'].sum()),
            reward_mean=float(packed['reward'].mean())))
    fields=episodes[0].keys()
    data={name:np.concatenate([episode[name] for episode in episodes]) for name in fields}
    assert len(data['reward']) == sum(row['original_rows']+row['extra_rows'] for row in episode_stats)
    expected=audit['summary']['d100_train']['stride_structural_upper_bounds'][str(args.stride)]['original_plus_extra_upper_bound']
    assert len(data['reward']) == expected, (len(data['reward']),expected)
    assert int(data['original'].sum()) == 3861
    assert np.array_equal(data['done'],~data['next_action_valid'])
    assert np.isfinite(data['feature']).all() and np.isfinite(data['reward']).all()
    out=OUT/'datasets'/f'd100_stride{args.stride}.npz'
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(out)
    result=dict(stride=args.stride,horizon=10,episodes=len(episodes),
        training_transitions=len(data['reward']),original_query_transitions=int(data['original'].sum()),
        new_sliding_transitions=int((~data['original']).sum()),
        successes=int(sum(row['success'] for row in episode_stats)),
        failures=int(sum(not row['success'] for row in episode_stats)),
        partial_original_rows=int(data['partial'].sum()),
        phase_counts={str(phase):int((data['phase']==phase).sum()) for phase in range(10)},
        success_transitions=int(data['episode_success'].sum()),
        failure_transitions=int((~data['episode_success']).sum()),
        average_sample_reuse_at_10k_updates=10000*256/len(data['reward']),
        processing_seconds=time.monotonic()-started,
        dataset_path=str(out),dataset_sha256=digest(out),episode_stats=episode_stats)
    (OUT/'datasets'/f'd100_stride{args.stride}_statistics.json').write_text(
        json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('stride','training_transitions',
        'original_query_transitions','new_sliding_transitions','dataset_sha256')},indent=2))


if __name__=='__main__':
    main()
