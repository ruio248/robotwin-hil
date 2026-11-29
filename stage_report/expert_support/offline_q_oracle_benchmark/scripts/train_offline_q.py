"""Train frozen-discriminator offline Q baselines on cached shoes rollouts.

This script needs only NumPy and PyTorch, so it can run on JG without RoboTwin.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mlp(dim):
    layers = []
    for _ in range(3):
        layers += [nn.Linear(dim, 256), nn.LayerNorm(256), nn.SiLU()]
        dim = 256
    return nn.Sequential(*layers, nn.Linear(dim, 1))


class Q(nn.Module):
    def __init__(self, norm):
        super().__init__()
        for name in ('state_mean', 'state_scale', 'action_mean', 'action_scale'):
            self.register_buffer(name, torch.as_tensor(norm[name], dtype=torch.float32).clone())
        self.net = mlp(1536 + 1 + 14 + 140)

    def forward(self, feat, state, action, time):
        x = torch.cat((feat, time, (state-self.state_mean)/self.state_scale,
                       ((action-self.action_mean)/self.action_scale).flatten(1)), 1)
        return self.net(x).flatten()


def load_data(root, ids, d, norm, device):
    rows = []
    for seed in ids:
        with np.load(root/'data'/f'{seed}_sft.npz') as z:
            feat = torch.as_tensor(z['query_features'], dtype=torch.float32, device=device)
            state = torch.as_tensor(z['query_state'], dtype=torch.float32, device=device)
            action = torch.as_tensor(z['actions'], dtype=torch.float32, device=device)
            step = np.asarray(z['steps'])
            limit = int(z['limit'])
        n = len(action)
        assert feat.shape == (n+1, 1536) and state.shape == (n+1, 14)
        assert action.shape == (n, 10, 14) and step.shape == (n+1,)
        assert np.array_equal(step[:-1], np.arange(n)*10)
        time = torch.as_tensor((1-step[:-1, None]/limit).astype('f'), device=device)
        with torch.no_grad():
            reached = torch.cat((feat[1:], (state[1:]-norm['state_mean'].to(device))/norm['state_scale'].to(device)), 1)
            reward = d(reached).flatten().sigmoid()
        assert bool(torch.isfinite(reward).all())
        ret = reward.clone()
        for i in range(n-2, -1, -1):
            ret[i] += .9*ret[i+1]
        rows.append(dict(seed=seed, feat=feat[:-1], state=state[:-1], action=action,
                         time=time, reward=reward, ret=ret, n=n))
    fields = ('feat', 'state', 'action', 'time', 'reward', 'ret')
    batch = {key:torch.cat([r[key] for r in rows]) for key in fields}
    offset = 0
    nxt, done, multi_reward, multi_next, multi_bootstrap = [], [], [], [], []
    for r in rows:
        n = r['n']
        for i in range(n):
            nxt.append(offset + min(i+1, n-1))
            done.append(i == n-1)
            count = min(5, n-i)
            multi_reward.append(sum((.9**k)*float(r['reward'][i+k]) for k in range(count)))
            multi_next.append(offset+min(i+5,n-1))
            multi_bootstrap.append(i+5 < n)
        offset += n
    batch['next'] = torch.tensor(nxt, device=device)
    batch['done'] = torch.tensor(done, device=device)
    batch['multi_reward'] = torch.tensor(multi_reward, device=device)
    batch['multi_next'] = torch.tensor(multi_next, device=device)
    batch['multi_bootstrap'] = torch.tensor(multi_bootstrap, device=device)
    batch['episode_sizes'] = [r['n'] for r in rows]
    return batch


def predict(q, b, ix):
    return q(b['feat'][ix], b['state'][ix], b['action'][ix], b['time'][ix])


def evaluate(q, b):
    with torch.no_grad():
        pred = predict(q,b,slice(None))
        error = (pred-b['ret']).square()
        parts = error.split(b['episode_sizes'])
        return dict(mc_mse=float(error.mean()), mc_rmse=float(error.mean().sqrt()),
                    episode_mean_mse=float(torch.stack([p.mean() for p in parts]).mean()),
                    pred_mean=float(pred.mean()), pred_std=float(pred.std()))


def train(args):
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = 'cuda'
    split = json.loads((args.data/'split.json').read_text())
    d_payload = torch.load(args.data/'models'/'d.pt', map_location='cpu', weights_only=False)
    norm = d_payload['normalization']
    d = mlp(1550).to(device).eval()
    d.load_state_dict(d_payload['model'])
    d.requires_grad_(False)
    train_ids = split['train'] + (json.loads(args.extra.read_text()) if args.extra else [])
    assert len(set(train_ids+split['validation'])) == len(train_ids)+len(split['validation'])
    train_b = load_data(args.data, train_ids, d, norm, device)
    val_b = load_data(args.data, split['validation'], d, norm, device)
    q = Q(norm).to(device)
    target = copy.deepcopy(q).requires_grad_(False) if args.method != 'mc' else None
    v = mlp(1551).to(device) if args.method == 'iql' else None
    q_opt = torch.optim.AdamW(q.parameters(), lr=1e-4, weight_decay=1e-4)
    v_opt = torch.optim.AdamW(v.parameters(), lr=1e-4, weight_decay=1e-4) if v else None
    out = args.output/args.method/str(len(train_ids)+len(split['validation']))/str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    curve = []
    for step in range(1, args.steps+1):
        ix = torch.randint(len(train_b['reward']), (256,), device=device)
        if v is not None:
            with torch.no_grad(): target_q = predict(target,train_b,ix)
            v_in = torch.cat((train_b['feat'][ix],
                              (train_b['state'][ix]-norm['state_mean'].to(device))/norm['state_scale'].to(device),
                              train_b['time'][ix]), 1)
            v_loss = F.mse_loss(v(v_in).flatten(), target_q)
            v_opt.zero_grad(set_to_none=True); v_loss.backward(); v_opt.step()
        with torch.no_grad():
            if args.method == 'mc':
                y = train_b['ret'][ix]
            elif args.method == 'sarsa':
                y = train_b['reward'][ix] + .9*(~train_b['done'][ix])*predict(target,train_b,train_b['next'][ix])
            elif args.method == 'td5':
                y = train_b['multi_reward'][ix] + (.9**5)*train_b['multi_bootstrap'][ix]*predict(target,train_b,train_b['multi_next'][ix])
            else:
                ni = train_b['next'][ix]
                next_v = torch.cat((train_b['feat'][ni],
                                    (train_b['state'][ni]-norm['state_mean'].to(device))/norm['state_scale'].to(device),
                                    train_b['time'][ni]), 1)
                y = train_b['reward'][ix] + .9*(~train_b['done'][ix])*v(next_v).flatten()
        loss = F.mse_loss(predict(q,train_b,ix),y)
        q_opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(),1.,error_if_nonfinite=True)
        q_opt.step()
        if target is not None:
            with torch.no_grad():
                for dst,src in zip(target.parameters(),q.parameters()): dst.lerp_(src,.005)
        if step in (1000,3000,5000,10000) or step == args.steps:
            row = dict(step=step,train=evaluate(q,train_b),validation=evaluate(q,val_b),loss=float(loss))
            curve.append(row)
            torch.save(dict(model=q.state_dict(),normalization=norm,step=step,method=args.method,
                            seed=args.seed,train_ids=train_ids,validation_ids=split['validation']),out/f'q_{step}.pt')
            (out/'curve.json').write_text(json.dumps(curve,indent=2)+'\n')
            print(json.dumps(row),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',choices=('sarsa','mc','td5','iql'),required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--extra',type=Path)
    p.add_argument('--steps',type=int,default=10000)
    train(p.parse_args())
