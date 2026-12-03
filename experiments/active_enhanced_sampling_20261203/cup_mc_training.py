"""Train one cup H10 MC Q from archived SFT rollouts and a frozen cup D.

The source archive predates the 500000-series formal test scenes. This is the
user-authorized exception to Phase 1's original no-retraining rule.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


AUDIT = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
SOURCE = AUDIT / 'outputs/occupancy_cup_20261125'
PAIRED_TD = AUDIT / 'outputs/occupancy_cup_paired_td_20261125'
SOURCE_CODE = AUDIT / 'experiments/occupancy_cup_20261125'
CHECKPOINT_STEPS = (1000, 3000, 5000, 10000)
SEED = 1042


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def atomic_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def validate_training_sources(source_manifest, historical_training, formal_scenes):
    source_manifest = Path(source_manifest)
    historical_training = Path(historical_training)
    formal_scenes = Path(formal_scenes)
    trace = json.loads(source_manifest.read_text())
    report = json.loads(historical_training.read_text())
    formal = json.loads(formal_scenes.read_text())
    if trace.get('status') != 'complete' or trace.get('infra_error_episodes') != 0:
        raise ValueError('Historical cup source rollout was not complete')
    source_ids = [int(row['scene_seed']) for row in trace['episodes']]
    train_ids, validation_ids = ([int(seed) for seed in group] for group in report['sft'])
    formal_ids = [int(row['scene_seed']) for row in formal['episodes']]
    if (len(source_ids) != 20 or len(train_ids) != 16 or len(validation_ids) != 4
            or len(formal_ids) != 100
            or len(set(source_ids)) != 20 or len(set(formal_ids)) != 100
            or set(train_ids + validation_ids) != set(source_ids)
            or len(set(train_ids + validation_ids)) != 20
            or not set(source_ids).isdisjoint(formal_ids)):
        raise ValueError('Cup training, validation, and formal scenes are not disjoint and complete')
    return dict(source_ids=source_ids, train_ids=train_ids,
                validation_ids=validation_ids, formal_ids=formal_ids)


def select_checkpoint_step(curve):
    if not curve or any(row['step'] not in CHECKPOINT_STEPS
                        or not np.isfinite(row['validation']['mc_rmse'])
                        for row in curve):
        raise ValueError('No finite archived validation MC RMSE checkpoints')
    return min(curve, key=lambda row: (row['validation']['mc_rmse'], row['step']))['step']


def evaluate(q, batch, episode_sizes, qscore):
    with torch.no_grad():
        prediction = qscore(q, batch['features'], batch['state'],
                            batch['actions'], batch['time'])
        squared = (prediction - batch['return']).square()
        if sum(episode_sizes) != len(squared):
            raise ValueError('Episode transition counts do not align')
        episode_mse = torch.stack([part.mean() for part in squared.split(episode_sizes)])
        return dict(mc_rmse=float(squared.mean().sqrt()),
                    episode_mean_rmse=float(episode_mse.sqrt().mean()),
                    prediction_mean=float(prediction.mean()),
                    prediction_std=float(prediction.std()))


def run(args):
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError('Cup MC training requires the verified GPU environment')
    split = validate_training_sources(SOURCE / 'collect/trace/manifest.json',
                                      PAIRED_TD / 'training.json', args.formal_scenes)
    historical = json.loads((PAIRED_TD / 'training.json').read_text())
    if historical['gamma'] != .9 or historical['cap'] != 5.:
        raise ValueError('Historical cup reward protocol changed')
    d_path = PAIRED_TD / 'd.pt'
    if sha256(d_path) != historical['d_sha256']:
        raise ValueError('Frozen cup D changed')
    sys.path.insert(0, str(SOURCE_CODE))
    import train_occupancy as source
    from score_outcomes import load_encoder

    if sha256(source.SPEC['encoder']) != historical['encoder_sha256']:
        raise ValueError('Frozen cup visual encoder changed')
    encoder = load_encoder(source.SPEC['encoder'], 'imagenet', 'cuda')
    episodes = {int(row['scene']): row for row in source.load_episodes('collect', encoder)}
    if set(episodes) != set(split['source_ids']):
        raise ValueError('Encoded cup rollout IDs differ from validated source IDs')
    d_payload = torch.load(d_path, map_location='cpu', weights_only=False)
    norm = d_payload['normalization']
    d = source.mlp(1550).cuda().eval()
    d.load_state_dict(d_payload['model'])
    d.requires_grad_(False)
    groups = [[episodes[seed] for seed in split[name]] for name in ('train_ids', 'validation_ids')]
    batches = [source.transition_batch(group, d, norm) for group in groups]
    train, validation = batches
    if len(train['return']) != historical['q_train_transitions'] or len(validation['return']) != historical['q_validation_transitions']:
        raise ValueError('Historical cup transition counts changed')
    sizes = [[len(ep['actions']) for ep in group] for group in groups]
    q = source.critic(norm)
    optimizer = torch.optim.AdamW(q.parameters(), lr=1e-4, weight_decay=1e-4)
    source_hashes = dict(rollout_manifest=sha256(SOURCE / 'collect/trace/manifest.json'),
                         historical_training=sha256(PAIRED_TD / 'training.json'),
                         discriminator=sha256(d_path),
                         encoder=sha256(source.SPEC['encoder']),
                         formal_scenes=sha256(args.formal_scenes))
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / 'latest.pt'
    curve_path = args.output / 'curve.json'
    curve = []
    begin_step = 0
    previous_elapsed = 0.
    if latest.is_file():
        saved = torch.load(latest, map_location='cuda', weights_only=False)
        if saved['method'] != 'mc' or saved['seed'] != SEED or saved['source_hashes'] != source_hashes:
            raise ValueError('Saved cup MC run has different sources')
        q.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng_cpu'])
        torch.cuda.set_rng_state(saved['rng_cuda'])
        begin_step = int(saved['step'])
        previous_elapsed = float(saved['elapsed_seconds'])
        curve = json.loads(curve_path.read_text())
        if not curve or curve[-1]['step'] != begin_step:
            raise ValueError('Cup MC checkpoint and curve disagree')
    started = time.perf_counter()
    for step in range(begin_step + 1, 10001):
        index = torch.randint(len(train['return']), (256,), device='cuda')
        predicted = source.qscore(q, train['features'][index], train['state'][index],
                                  train['actions'][index], train['time'][index])
        loss = F.mse_loss(predicted, train['return'][index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step in CHECKPOINT_STEPS:
            elapsed = previous_elapsed + time.perf_counter() - started
            row = dict(step=step, batch_mse=float(loss.detach()),
                       train=evaluate(q, train, sizes[0], source.qscore),
                       validation=evaluate(q, validation, sizes[1], source.qscore),
                       elapsed_seconds=elapsed)
            curve.append(row)
            payload = dict(method='mc', task='place_empty_cup', seed=SEED, step=step,
                           gamma=.9, reward='min(softplus(-frozen paired cup D(s_next)), 5)',
                           source_hashes=source_hashes,
                           train_ids=split['train_ids'], validation_ids=split['validation_ids'],
                           normalization=norm, model=q.state_dict(), optimizer=optimizer.state_dict(),
                           rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(),
                           elapsed_seconds=elapsed)
            atomic_checkpoint(args.output / f'q_{step}.pt', payload)
            atomic_checkpoint(latest, payload)
            atomic_json(curve_path, curve)
            print(json.dumps(row), flush=True)
    chosen = select_checkpoint_step(curve)
    checkpoint = args.output / f'q_{chosen}.pt'
    atomic_json(args.output / 'selected.json', dict(method='mc', task='place_empty_cup',
                seed=SEED, step=chosen, checkpoint=str(checkpoint),
                checkpoint_sha256=sha256(checkpoint), source_hashes=source_hashes,
                selection_rule='minimum historical four-episode validation MC RMSE; earliest step on tie',
                validation=next(row['validation'] for row in curve if row['step'] == chosen)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal-scenes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
