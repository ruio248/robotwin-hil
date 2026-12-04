"""Finite-data descriptive statistics and CPU evaluation of archived torch networks."""

import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn

MODELS = ["MC5k", "MC10k", "EGRminus", "EGRplus", "MCAdv", "TDAdv"]
L, R = np.triu_indices(32, 1)
JOINT = np.r_[0:6, 7:13]
GRIP = np.array([6, 13])
DIST_GROUPS = {
    "all": np.arange(14),
    "joint": JOINT,
    "grip": GRIP,
    "Ljoint": np.arange(6),
    "Rjoint": np.arange(7, 13),
    "Lgrip": np.array([6]),
    "Rgrip": np.array([13]),
}
ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def dump(p, x):
    p.write_text(
        json.dumps(clean(x), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def stats(x):
    x = np.asarray(x).ravel()
    x = x[np.isfinite(x)]
    names = ["mean", "sd", "p10", "p25", "median", "p75", "p90", "p95", "max"]
    if not len(x):
        return dict.fromkeys(names, np.nan)
    return dict(
        zip(
            names,
            [x.mean(), x.std(), *np.percentile(x, [10, 25, 50, 75, 90, 95]), x.max()],
        )
    )


def corr(a, b, rank=False):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    if rank:
        a, b = rankdata(a), rankdata(b)
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


def rms(a, axis=None):
    return np.sqrt(np.mean(np.square(a), axis=axis))


def bins(d):
    return np.searchsorted(np.quantile(d, [0.25, 0.5, 0.75]), d, side="right")


def spread(x):
    return dict(
        q_range=np.ptp(x),
        q_std=np.std(x),
        q_iqr=np.subtract(*np.percentile(x, [75, 25])),
        q_pair_abs=np.abs(x[L] - x[R]).mean(),
        q_max_mean=x.max() - x.mean(),
        q_mean_min=x.mean() - x.min(),
    )


class Frozen:
    def __init__(self, cache, name):
        ck = torch.load(
            cache / "models" / (name + ".pt"), map_location="cpu", weights_only=False
        )
        self.norm = {
            k: np.asarray(t, dtype=np.float32) for k, t in ck["normalization"].items()
        }
        self.scale = self.norm["action_scale"]
        assert self.scale.shape == (14,) and (self.scale > 0).all()
        if name in MODELS:
            layers = []
            width = 1691
            for _ in range(3):
                layers.extend([nn.Linear(width, 256), nn.LayerNorm(256), nn.SiLU()])
                width = 256
            self.net = nn.Sequential(*layers, nn.Linear(256, 1))
            self.net.load_state_dict(
                {k[4:]: v for k, v in ck["model"].items() if k.startswith("net.")}
            )
            self.net.eval().requires_grad_(False)

    @torch.inference_mode()
    def score(self, feat, state, actions, time):
        out = []
        n = self.norm
        for i in range(0, len(actions), 16):
            sl = slice(i, i + 16)
            a = actions[sl]
            count = len(a)
            f = np.broadcast_to(feat[sl, None, :], (count, 32, 1536))
            s = np.broadcast_to(
                ((state[sl] - n["state_mean"]) / n["state_scale"])[:, None, :],
                (count, 32, 14),
            )
            t = np.broadcast_to(time[sl, None, None], (count, 32, 1))
            aa = ((a - n["action_mean"]) / n["action_scale"]).reshape(count, 32, 140)
            x = np.concatenate([f, t, s, aa], axis=2).astype("float32")
            out.append(self.net(torch.from_numpy(x)).numpy()[:, :, 0])
        return np.concatenate(out)


def weighted_episode(df, keys, cols):
    return (
        df.groupby(keys + ["seed"], dropna=False)[cols]
        .mean()
        .groupby(keys, dropna=False)
        .mean()
        .reset_index()
    )


def top_agree(x, y, k):
    # Stable candidate-index ordering for ties; Oracle sampling uses explicitly tie-aware weights.
    a = np.argsort(-x, kind="stable")[:k]
    b = np.argsort(-y, kind="stable")[:k]
    return len(set(a) & set(b)) / k
