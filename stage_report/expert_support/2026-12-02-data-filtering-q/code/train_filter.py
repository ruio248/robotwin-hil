"""Train frozen-protocol Q with sampling-only stagnation filtering."""
import argparse
import copy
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

from filtering import aligned_mask, sampling_probabilities


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def target_for_batch(method, batch, ix, target):
    if method == 'mc':
        return batch['mc_return'][ix]
    if method != 'sarsa':
        raise ValueError(method)
    with torch.no_grad():
        bootstrap = target(batch['next_feature'][ix], batch['next_state'][ix],
                           batch['next_action'][ix], batch['next_time'][ix])
        return batch['reward'][ix] + .9 * (~batch['done'][ix]).float() * bootstrap


def evaluate(q, batch, original=None):
    ix = torch.ones_like(batch['reward'], dtype=torch.bool) if original is None else original
    with torch.inference_mode():
        qv = q(batch['feature'][ix], batch['state'][ix], batch['action'][ix], batch['time'][ix])
        err = (qv - batch['mc_return'][ix]).square()
        seeds = batch['scene_seed'][ix]
        means = torch.stack([err[seeds == seed].mean() for seed in seeds.unique()])
        return dict(mc_mse=float(err.mean()), mc_rmse=float(err.mean().sqrt()),
                    episode_mean_mse=float(means.mean()), pred_mean=float(qv.mean()),
                    pred_std=float(qv.std()))


def train(args):
    sys.path.insert(0, str(args.base))
    from train_offline_q import Q, load_data, evaluate as eval_old, mlp
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    with np.load(args.dataset, allow_pickle=False) as z:
        full = {key: z[key] for key in z.files}
    with np.load(args.metrics, allow_pickle=False) as z:
        metrics = {key: z[key] for key in z.files}
    full_mask = aligned_mask(full, metrics)
    assert len(full_mask) == 18536 and int(full_mask.sum()) == 5656
    use = full['original'] if args.stride == 10 else np.ones(len(full_mask), dtype=bool)
    mask = full_mask[use]
    assert (int(len(mask)), int(mask.sum())) == ((3861, 1174) if args.stride == 10 else (18536, 5656))
    data = {key: torch.as_tensor(value[use], device=device) for key, value in full.items()}
    probabilities = sampling_probabilities(mask, args.variant)
    if args.variant == 'hard':
        allowed = torch.as_tensor(np.flatnonzero(~mask), device=device)
    elif args.variant == 'soft':
        cdf = torch.as_tensor(np.cumsum(probabilities), dtype=torch.float64, device=device)
        cdf[-1] = 1.
    discriminator = torch.load(args.base/'models/d.pt', map_location='cpu', weights_only=False)
    norm = discriminator['normalization']
    d = mlp(1550).to(device).eval()
    d.load_state_dict(discriminator['model']); d.requires_grad_(False)
    split = json.loads((args.base/'split.json').read_text())
    val = load_data(args.base, split['validation'], d, norm, device)
    if len(val['reward']) != 409: raise ValueError('fixed validation changed')
    q = Q(norm).to(device)
    target = copy.deepcopy(q).requires_grad_(False) if args.method == 'sarsa' else None
    optim = torch.optim.AdamW(q.parameters(), lr=1e-4, weight_decay=1e-4)
    out = args.output/args.method/f'stride{args.stride}'/args.variant/str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads(args.audit.read_text())
    if audit['dataset_sha256'] != digest(args.dataset) or audit['metrics_sha256'] != digest(args.metrics):
        raise ValueError('input differs from audited archive')
    manifest = dict(method=args.method, stride=args.stride, variant=args.variant, seed=args.seed,
                    updates=10000, batch_size=256, learning_rate=1e-4, weight_decay=1e-4,
                    target_ema=.005 if target is not None else None, gamma=.9, gradient_clip=1.,
                    dataset_sha256=audit['dataset_sha256'], metrics_sha256=audit['metrics_sha256'],
                    mask_sha256=audit['mask_sha256'], validation_ids=split['validation'],
                    discriminator_sha256=digest(args.base/'models/d.pt'),
                    sampled_rows=int(np.count_nonzero(probabilities)),
                    masked_rows=int(mask.sum()), sampling_ess=float(1/np.square(probabilities).sum()))
    (out/'training_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    rows = []; masked_draws = 0; started = time.monotonic()
    mask_tensor = torch.as_tensor(mask, device=device)
    for step in range(1, 10001):
        if args.variant == 'hard':
            ix = allowed[torch.randint(len(allowed), (256,), device=device)]
        elif args.variant == 'soft':
            ix = torch.searchsorted(cdf, torch.rand(256, device=device, dtype=torch.float64))
        else:
            ix = torch.randint(len(mask), (256,), device=device)
        masked_draws += int(mask_tensor[ix].sum())
        y = target_for_batch(args.method, data, ix, target)
        pred = q(data['feature'][ix], data['state'][ix], data['action'][ix], data['time'][ix])
        loss = F.mse_loss(pred, y)
        optim.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        if target is not None:
            with torch.no_grad():
                for dst, src in zip(target.parameters(), q.parameters()): dst.lerp_(src, .005)
        if step in (1000, 3000, 5000, 10000):
            row = dict(step=step, loss=float(loss), train_original=evaluate(q, data, data['original']),
                       train_all=evaluate(q, data), validation=eval_old(q, val),
                       masked_draws=masked_draws, elapsed_seconds=time.monotonic()-started)
            rows.append(row)
            checkpoint = out/f'q_{step}.pt'
            torch.save(dict(model=q.state_dict(), normalization=norm, step=step,
                method=args.method, seed=args.seed, stride=args.stride, variant=args.variant,
                dataset_sha256=audit['dataset_sha256'], mask_sha256=audit['mask_sha256']), checkpoint)
            (out/'curve.json').write_text(json.dumps(rows, indent=2)+'\n')
            print(json.dumps(row), flush=True)
    manifest['masked_draws'] = masked_draws
    manifest['checkpoint_sha256'] = {str(s): digest(out/f'q_{s}.pt') for s in (1000,3000,5000,10000)}
    (out/'training_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('base','dataset','metrics','audit','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--method', choices=('sarsa','mc'), required=True)
    p.add_argument('--stride', type=int, choices=(10,2), required=True)
    p.add_argument('--variant', choices=('baseline','soft','hard'), required=True)
    p.add_argument('--seed', type=int, choices=(1042,2042,3042), required=True)
    p.add_argument('--device', default='cuda')
    train(p.parse_args())
