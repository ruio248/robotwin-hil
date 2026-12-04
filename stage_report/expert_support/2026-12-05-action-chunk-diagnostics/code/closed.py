"""Analyze archived, progress-stratified closed-loop decisions on CPU."""

import itertools
import numpy as np
import pandas as pd
from core import (
    DIST_GROUPS,
    L,
    MODELS,
    R,
    ROOT,
    bins,
    corr,
    rms,
    spread,
    stats,
    top_agree,
    weighted_episode,
)
from collections import defaultdict


def analyze(cache, models):
    states = []
    steps = []
    spec = []
    critics = []
    agreements = []
    binned = []
    totals = []
    plotpairs = {}
    parity = {}
    axis_steps = []
    score_rows = []
    for task in ["Shoes", "Cup", "Clock"]:
        with np.load(cache / "data" / (task + ".npz")) as z:
            data = {k: z[k] for k in z.files}
        scale = models["MC5k" if task == "Shoes" else task].scale
        scores = (
            {
                m: models[m].score(
                    data["feature"], data["state"], data["actions"], data["time"]
                )
                for m in MODELS
            }
            if task == "Shoes"
            else {task + "MC": data["scores"]}
        )
        if task == "Shoes":
            err = np.abs(scores["MC5k"] - data["scores"])
            parity["max_closed_score_error"] = float(err.max())
            parity["median_closed_score_error"] = float(np.median(err))
            parity["top1_matches"] = int(
                (scores["MC5k"].argmax(1) == data["scores"].argmax(1)).sum()
            )
            parity["live_vs_replay_macro_rank"] = float(
                np.mean(
                    [corr(x, y, True) for x, y in zip(scores["MC5k"], data["scores"])]
                )
            )
        packed = defaultdict(list)
        key_metrics = defaultdict(list)
        for j, a0 in enumerate(data["actions"]):
            a = a0.astype(float)
            sigma = scale.astype(float)
            state = data["state"][j]
            arm = str(data["arm"][j])
            key = dict(
                task=task,
                seed=int(data["seed"][j]),
                query=int(data["index"][j]),
                quarter=int(data["quarter"][j]) + 1,
                stage=str(data["stage"][j]),
            )
            row = dict(**key, arm=arm, n_queries=int(data["count"][j]))
            diff = a[L] - a[R]
            normalized = diff / sigma
            dist = rms(normalized, (1, 2))
            change = a - state
            groups = dict(DIST_GROUPS)
            if arm in ["left", "right"]:
                groups["active_joint"] = groups["Ljoint" if arm == "left" else "Rjoint"]
                groups["active_grip"] = groups["Lgrip" if arm == "left" else "Rgrip"]
            for name, idx in groups.items():
                for unit, array, measure in [
                    ("norm", normalized, "rms"),
                    ("norm", normalized, "l2"),
                    ("raw", diff, "rms"),
                    ("raw", diff, "l2"),
                ]:
                    if unit == "raw" and name == "all":
                        continue
                    values = (
                        rms(array[:, :, idx], (1, 2))
                        if measure == "rms"
                        else np.sqrt((array[:, :, idx] ** 2).sum((1, 2)))
                    )
                    prefix = f"{unit}_{name}_{measure}"
                    row.update({prefix + "_" + k: v for k, v in stats(values).items()})
                    key_metrics[prefix].append(values.astype("float32"))
            for h, vals in enumerate(a.std(axis=0)):
                axis_steps.append(
                    dict(
                        **key, step=h + 1, **{f"axis{k}": v for k, v in enumerate(vals)}
                    )
                )
            for name, idx in groups.items():
                unit = "norm" if name == "all" else "raw"
                s = sigma[idx] if unit == "norm" else 1.0
                move = rms(change[:, :, idx] / s, (1, 2)).mean()
                spread_dist = rms(diff[:, :, idx] / s, (1, 2)).mean()
                internal = rms((a[:, :, idx] - a[:, :1, idx]) / s, (1, 2)).mean()
                row["internal_motion_" + name] = internal
                row["div_internal_motion_" + name] = (
                    spread_dist / internal if internal > 0 else np.nan
                )
                row["motion_" + name] = move
                row["div_motion_" + name] = spread_dist / move if move > 0 else np.nan
                for h in range(a.shape[1]):
                    dh = rms(diff[:, h, :][:, idx] / s, 1)
                    steps.append(
                        dict(
                            **key,
                            group=name,
                            step=h + 1,
                            candidate_std=np.std(a[:, h, :][:, idx] / s, axis=0).mean(),
                            pair_rms=dh.mean(),
                            pair_norm_rms=rms(normalized[:, h, :][:, idx], 1).mean(),
                            target_state_rms=rms(change[:, h, :][:, idx] / s, 1).mean(),
                        )
                    )
            flat = (a / sigma).reshape(32, -1)
            flat -= flat.mean(0)
            eig = np.linalg.eigvalsh(flat @ flat.T / 31)[::-1][:31].clip(min=0)
            prop = eig / eig.sum() if eig.sum() > 0 else np.zeros(31)
            nz = prop > 0
            row.update(
                eff_rank=np.exp(-sum(prop[nz] * np.log(prop[nz])))
                if nz.any()
                else np.nan,
                participation=1 / (prop @ prop) if nz.any() else np.nan,
                top1_var=prop[:1].sum(),
                top3_var=prop[:3].sum(),
                top5_var=prop[:5].sum(),
                pc90=int(np.searchsorted(prop.cumsum(), 0.9) + 1)
                if nz.any()
                else np.nan,
            )
            for k, (v, p) in enumerate(zip(eig, prop)):
                spec.append(dict(**key, pc=k + 1, eigenvalue=v, fraction=p))
            states.append(row)
            idxbin = bins(dist)
            packed["distance"].append(dist.astype("float32"))
            for model, mat in scores.items():
                q = mat[j].astype(float)
                dq = abs(q[L] - q[R])
                packed[model].append(dq.astype("float32"))
                weight = np.exp(q - q.max())
                weight /= weight.sum()
                score_rows.append(
                    dict(**key, model=model, **{f"q{k}": v for k, v in enumerate(q)})
                )
                critics.append(
                    dict(
                        **key,
                        model=model,
                        **spread(q),
                        beta1_ess=1 / (weight @ weight),
                        beta1_kl=sum(weight * np.log(weight * 32)),
                        pearson=corr(dist, dq),
                        spearman=corr(dist, dq, True),
                    )
                )
                for k in range(4):
                    mask = idxbin == k
                    binned.append(
                        dict(
                            **key,
                            model=model,
                            bin=k + 1,
                            n=mask.sum(),
                            distance=dist[mask].mean(),
                            dq=dq[mask].mean(),
                        )
                    )
            for ma, mb in itertools.combinations(scores, 2):
                x, y = scores[ma][j], scores[mb][j]
                agreements.append(
                    dict(
                        **key,
                        a=ma,
                        b=mb,
                        rho=corr(x, y, True),
                        **{f"top{k}": top_agree(x, y, k) for k in [1, 4, 8]},
                    )
                )
        for name, vs in key_metrics.items():
            totals.append(dict(task=task, metric=name, **stats(np.concatenate(vs))))
        for name, vs in packed.items():
            plotpairs[task + "_" + name] = np.asarray(vs)
    raw = ROOT / "plot_data"
    raw.mkdir(exist_ok=True)
    for name, rows in [
        ("per_state_metrics", states),
        ("step", steps),
        ("axis_step_std", axis_steps),
        ("state_candidate_scores", score_rows),
        ("spectrum", spec),
        ("critic", critics),
        ("agreement", agreements),
        ("distance_bins", binned),
        ("pooled_distances", totals),
    ]:
        p = (
            ROOT / "per_state_metrics.csv"
            if name == "per_state_metrics"
            else raw / (name + ".csv.gz")
        )
        pd.DataFrame(rows).to_csv(p, index=False, float_format="%.9g")
    np.savez_compressed(raw / "closed_pairs.npz", **plotpairs)
    df = pd.DataFrame(states)
    cd = pd.DataFrame(critics)
    ad = pd.DataFrame(agreements)
    keys = [
        "norm_all_rms_mean",
        "raw_joint_rms_mean",
        "raw_grip_rms_mean",
        "eff_rank",
        "participation",
        "top1_var",
        "top3_var",
        "top5_var",
        "pc90",
        "div_motion_joint",
        "div_internal_motion_joint",
    ]
    tables = {}
    for k in [["task"], ["task", "quarter"], ["task", "stage"]]:
        name = "_".join(k)
        tab = weighted_episode(df, k, keys)
        ns = (
            df.groupby(k)
            .agg(states=("seed", "size"), episodes=("seed", "nunique"))
            .reset_index()
        )
        tables[name] = tab.merge(ns, on=k).to_dict("records")
    for k in [
        ["task", "model"],
        ["task", "stage", "model"],
        ["task", "quarter", "model"],
    ]:
        tables["_".join(k)] = weighted_episode(
            cd,
            k,
            [
                "q_range",
                "q_std",
                "q_iqr",
                "q_pair_abs",
                "q_max_mean",
                "q_mean_min",
                "spearman",
                "pearson",
                "beta1_ess",
                "beta1_kl",
            ],
        ).to_dict("records")
    tables["agreements"] = weighted_episode(
        ad, ["a", "b"], ["rho", "top1", "top4", "top8"]
    ).to_dict("records")
    for m in MODELS + ["CupMC", "ClockMC"]:
        t = "Cup" if m == "CupMC" else "Clock" if m == "ClockMC" else "Shoes"
        d = plotpairs[t + "_distance"].ravel()
        q = plotpairs[t + "_" + m].ravel()
        tables.setdefault("pooled_pair_corr", []).append(
            dict(task=t, model=m, rho=corr(d, q, True), pearson=corr(d, q))
        )
    return tables, parity
