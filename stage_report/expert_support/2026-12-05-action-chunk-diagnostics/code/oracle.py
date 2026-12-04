"""Fixed-anchor branch analysis and offline selection of complete actions."""

import itertools
import json
import numpy as np
import pandas as pd
from core import L, MODELS, R, ROOT, bins, corr, read, rms, spread
from scipy.special import softmax
from scipy.optimize import brentq
from collections import defaultdict


def policy_weights(q):
    n = len(q)
    u = np.full(n, 1 / n)
    order = np.argsort(-q, kind="stable")
    yield "uniform", 0.0, u
    for k in [1, 2, 4, 8, 16]:
        cut = q[order[k - 1]]
        hi = q > cut
        ties = q == cut
        w = hi.astype(float) / k
        w[ties] = (k - hi.sum()) / (k * ties.sum())
        yield ("argmax" if k == 1 else "top" + str(k)), np.nan, w
    for b in [0, 1, 5, 10, 20, 50, 100]:
        yield "raw", b, softmax(b * (q - q.max()))
    stand = (q - q.mean()) / (q.std() + 1e-8)
    for b in [0.5, 1, 2]:
        yield "normalized", b, softmax(b * stand)
    for target in [8, 16, 24]:

        def f(b):
            p = softmax(b * (q - q.max()))
            return 1 / (p @ p) - target

        hi = 1.0
        while f(hi) > 0 and hi < 1e12:
            hi *= 2
        if f(hi) > 0:
            continue
        b = brentq(f, 0, hi)
        yield "ess" + str(target), b, softmax(b * (q - q.max()))


def split_stats(x, seed):
    rng = np.random.default_rng(seed)
    avg = x.mean(1)
    a = x[:, ::2].mean(1)
    b = x[:, 1::2].mean(1)
    allr = []
    for left in itertools.combinations(range(1, 8), 3):
        ids = [0, *left]
        other = list(set(range(8)) - set(ids))
        v = corr(x[:, ids].mean(1), x[:, other].mean(1), True)
        if np.isfinite(v):
            allr.append(v)
    # Independent candidate permutations inside each archived continuation stream.
    ix = rng.random((1999, 32, 8)).argsort(axis=1)
    null = np.take_along_axis(x[None, :, :], ix, axis=1).mean(2).var(1)
    p = (1 + np.count_nonzero(null >= np.var(avg) - 1e-13)) / 2000
    da = a[L] - a[R]
    db = b[L] - b[R]
    good = (da * db) > 0
    return dict(
        oracle_range=np.ptp(avg),
        oracle_std=avg.std(),
        half_rho=corr(a, b, True),
        half_pearson=corr(a, b),
        split35_median=np.median(allr) if allr else np.nan,
        split35_defined=len(allr),
        split35_min=min(allr) if allr else np.nan,
        split35_max=max(allr) if allr else np.nan,
        split35_positive=sum(v > 0 for v in allr),
        perm_p=p,
        reliable_pairs=int(good.sum()),
    ), good


def oracle_analysis(cache, models):
    entries = read(cache / "locks/anchors.json")
    adv = read(cache / "locks/adv_oracle.json")["scores"]
    saved = {
        m: (
            adv[m]
            if m in adv
            else read(cache / "locks" / (m + "_scores.json"))["candidates"]
        )
        for m in MODELS
    }
    rel = []
    rows = []
    opts = []
    bins_out = []
    scores_out = []
    pairs = defaultdict(list)
    parity = defaultdict(list)
    for entry in entries:
        seed = entry["scene_seed"]
        key = dict(seed=seed, split=entry["split"], phase=entry["planned_phase"])
        with np.load(cache / "oracle" / f"{seed}.npz") as z:
            acts = z["chunks"]
            f = z["features"]
            s = z["state"]
            t = float(z["time"])
            ref = {"QD": z["returns"].astype(float), "QF": z["failures"].astype(float)}
        assert (
            all(x.shape == (32, 8) for x in ref.values())
            and np.isin(ref["QF"], [0, 1]).all()
        )
        qd, qf = ref["QD"].mean(1), ref["QF"].mean(1)
        sc = models["MC5k"].scale
        dis = rms((acts[L].astype(float) - acts[R]) / sc, (1, 2))
        db = bins(dis)
        pairs["distance"].append(dis)
        pairs["qf_diff"].append(qf[L] - qf[R])
        pairs["qd_diff"].append(qd[L] - qd[R])
        good = {}
        for lab, x in ref.items():
            oracle = x.mean(1)
            yd = oracle[L] - oracle[R]
            ay = abs(yd)
            stats_, good[lab] = split_stats(x, seed)
            rel.append(
                dict(
                    **key,
                    target=lab,
                    **stats_,
                    action_rho=corr(dis, ay, True),
                    action_pearson=corr(dis, ay),
                    oracle_ties=int((yd == 0).sum()),
                    candidate_values=json.dumps(oracle.tolist()),
                    oracle_mean=oracle.mean(),
                )
            )
            for b in range(4):
                mask = db == b
                bins_out.append(
                    dict(
                        **key,
                        target=lab,
                        bin=b + 1,
                        n=int(mask.sum()),
                        dist=dis[mask].mean(),
                        absolute_risk_delta=ay[mask].mean(),
                        max_delta=ay[mask].max(),
                        reliable_fraction=good[lab][mask].mean(),
                    )
                )
        for m in MODELS:
            calc = models[m].score(
                f[None, :], s[None, :], acts[None, :], np.array([t])
            )[0]
            q = np.array(saved[m][str(seed)], float)
            err = abs(q - calc).max()
            parity[m].append(err)
            assert err < 0.001, (m, seed, err)
            dq = q[L] - q[R]
            pairs[m].append(dq)
            for i in range(32):
                scores_out.append(
                    dict(
                        **key,
                        model=m,
                        candidate=i,
                        q=q[i],
                        QF=qf[i],
                        QD=qd[i],
                        failures="".join(str(int(v)) for v in ref["QF"][i]),
                        returns=json.dumps(ref["QD"][i].tolist()),
                    )
                )
            for lab, y in [("QD", qd), ("QF", qf)]:
                dy = y[L] - y[R]
                keep = dy != 0
                raw = q - q.mean()
                yy = y - y.mean()
                row = dict(
                    **key,
                    model=m,
                    target=lab,
                    **spread(q),
                    score_rho=corr(q, y, True),
                    score_pearson=corr(q, y),
                    delta_rho=corr(abs(dq), abs(dy), True),
                    delta_pearson=corr(abs(dq), abs(dy)),
                    action_r2=(1 - sum((raw - yy) ** 2) / sum(yy**2))
                    if lab == "QD" and yy @ yy > 0
                    else np.nan,
                    score_linear_r2=corr(q, y) ** 2,
                    oracle_tied=int((~keep).sum()),
                    oracle_tie_pred_tied=int(((dy == 0) & (dq == 0)).sum()),
                )
                for label, mask in [("all", keep), ("reliable", good[lab] & keep)]:
                    aligned = np.sign(dq[mask]) * np.sign(dy[mask])
                    row.update(
                        {
                            label + "_pairs": int(mask.sum()),
                            label + "_correct": int((aligned > 0).sum()),
                            label + "_pred_ties": int((aligned == 0).sum()),
                            label + "_strict_accuracy": (aligned > 0).mean()
                            if len(aligned)
                            else np.nan,
                            label + "_accuracy": (
                                (aligned > 0).sum() + 0.5 * (aligned == 0).sum()
                            )
                            / len(aligned)
                            if len(aligned)
                            else np.nan,
                        }
                    )
                rows.append(row)
            for pol, b, w in policy_weights(q):
                pos = w > 0
                opts.append(
                    dict(
                        **key,
                        model=m,
                        policy=pol,
                        beta=b,
                        ESS=1 / (w @ w),
                        KL=sum(w[pos] * np.log(w[pos] * 32)),
                        max_prob=max(w),
                        top4_mass=sum(np.sort(w)[-4:]),
                        expected_QD=w @ qd,
                        expected_QF=w @ qf,
                        FSG=100 * (w @ qf - qf.mean()),
                    )
                )
    df = pd.DataFrame(rel)
    for lab in ["QD", "QF"]:
        indices = df.query("target==@lab").sort_values("perm_p").index
        df.loc[indices, "holm_p"] = np.minimum(
            1,
            np.maximum.accumulate(
                df.loc[indices, "perm_p"].values * np.arange(len(indices), 0, -1)
            ),
        )
    rr = pd.DataFrame(rows)
    oo = pd.DataFrame(opts)
    bb = pd.DataFrame(bins_out)
    root = ROOT / "plot_data"
    root.mkdir(exist_ok=True)
    df.to_csv(root / "oracle_reliability.csv", index=False)
    bb.to_csv(root / "oracle_distance_bins.csv", index=False)
    rr.merge(df, on=["seed", "split", "phase", "target"]).to_csv(
        ROOT / "per_anchor_metrics.csv", index=False
    )
    oo.to_csv(root / "policies.csv", index=False)
    pd.DataFrame(scores_out).to_csv(root / "oracle_candidates.csv.gz", index=False)
    np.savez_compressed(
        root / "oracle_pairs.npz",
        seed=np.array([e["scene_seed"] for e in entries]),
        **{k: np.stack(v) for k, v in pairs.items()},
    )
    summary = {}
    for spl in ["development", "final"]:
        ids = np.array([e["split"] == spl for e in entries])
        subset = rr[rr.split == spl]
        rrs = df[df.split == spl]
        pp = oo[oo.split == spl]
        summary[spl] = dict(
            reliability=[],
            models=[],
            selection=[],
            distance_bins=bb[bb.split == spl]
            .groupby(["target", "bin"])[
                ["dist", "absolute_risk_delta", "max_delta", "reliable_fraction"]
            ]
            .mean()
            .reset_index()
            .to_dict("records"),
        )
        for lab, gg in rrs.groupby("target"):
            values = (
                gg[
                    [
                        "oracle_range",
                        "oracle_std",
                        "half_rho",
                        "split35_median",
                        "action_rho",
                        "action_pearson",
                        "reliable_pairs",
                    ]
                ]
                .mean()
                .to_dict()
            )
            summary[spl]["reliability"].append(
                dict(
                    target=lab,
                    defined_half=int(gg.half_rho.notna().sum()),
                    holm_significant=int((gg.holm_p < 0.05).sum()),
                    **values,
                )
            )
        for (m, lab), gg in subset.groupby(["model", "target"]):
            d = np.asarray(pairs[m])[ids].ravel()
            y = np.asarray(pairs[lab.lower() + "_diff"])[ids].ravel()
            keep = y != 0
            row = (
                gg[
                    [
                        "q_range",
                        "q_std",
                        "score_rho",
                        "delta_rho",
                        "all_accuracy",
                        "reliable_accuracy",
                        "action_r2",
                        "score_linear_r2",
                    ]
                ]
                .mean()
                .to_dict()
            )
            row.update(
                model=m,
                target=lab,
                defined_rho=int(gg.score_rho.notna().sum()),
                defined_reliable=int(gg.reliable_accuracy.notna().sum()),
                n_non_tie=int(keep.sum()),
                n_reliable=int(gg.reliable_pairs.sum()),
                pooled_accuracy=(gg.all_correct.sum() + 0.5 * gg.all_pred_ties.sum())
                / max(1, gg.all_pairs.sum()),
                pooled_delta_rho=corr(abs(d), abs(y), True),
            )
            summary[spl]["models"].append(row)
        pp = pp.copy()
        pp["level"] = np.where(pp.policy.isin(["raw", "normalized"]), pp.beta, 0)
        summary[spl]["selection"] = (
            pp.groupby(["model", "policy", "level"])[
                [
                    "ESS",
                    "KL",
                    "max_prob",
                    "top4_mass",
                    "FSG",
                    "expected_QD",
                    "expected_QF",
                ]
            ]
            .mean()
            .reset_index()
            .to_dict("records")
        )
    return summary, {k: max(v) for k, v in parity.items()}
