"""Independent checks on the published numerical tables, selections, links, and figures."""

import json
import numpy as np
import pandas as pd
from core import ROOT, read
import re
from urllib.parse import unquote
from scipy.special import softmax


def main():
    metric = read(ROOT / "metrics.json")
    assert len(metric["closed"]["agreements"]) == 15
    p = ROOT / "plot_data"
    states = pd.read_csv(ROOT / "per_state_metrics.csv")
    assert all(
        len(g) == 4 and g.quarter.nunique() == 4
        for _, g in states.groupby(["task", "seed"])
    )
    assert (
        len(states) == 1200
        and states.norm_all_rms_mean.gt(0).all()
        and states.eff_rank.between(1, 31).all()
    )
    raw = np.load(p / "closed_pairs.npz")
    for task, t in states.groupby("task"):
        assert raw[task + "_distance"].shape == (400, 496)
        np.testing.assert_allclose(
            raw[task + "_distance"].mean(1), t.norm_all_rms_mean, rtol=1e-6
        )
    spec = pd.read_csv(p / "spectrum.csv.gz")
    np.testing.assert_allclose(
        spec.groupby(["task", "seed", "query"]).fraction.sum(), 1, atol=1e-7
    )
    steps = pd.read_csv(p / "axis_step_std.csv.gz")
    assert len(steps) == 12000
    c = pd.read_csv(p / "oracle_candidates.csv.gz", dtype={"failures": str})
    pol = pd.read_csv(p / "policies.csv")
    assert len(pol) == 12 * 6 * 19 and len(c) == 12 * 6 * 32
    assert len(pd.read_csv(ROOT / "per_anchor_metrics.csv")) == 12 * 6 * 2
    for (seed, model), g in c.groupby(["seed", "model"]):
        assert g.candidate.tolist() == list(range(32))
        q = g.q.to_numpy()
        QF = g.QF.to_numpy()
        np.testing.assert_allclose(
            QF, [x.count("1") / 8 for x in g.failures], atol=1e-9
        )
        np.testing.assert_allclose(
            g.QD, [np.mean(json.loads(v)) for v in g.returns], atol=1e-9
        )
        pp = pol[(pol.seed == seed) & (pol.model == model)]
        for _, v in pp.iterrows():
            if v.policy in ["uniform", "raw", "normalized"] or v.policy.startswith(
                "ess"
            ):
                logits = (
                    q if v.policy != "normalized" else (q - q.mean()) / (q.std() + 1e-8)
                )
                w = softmax(logits * (0 if v.policy == "uniform" else v.beta))
            else:
                k = 1 if v.policy == "argmax" else int(v.policy[3:])
                cut = sorted(q, reverse=True)[k - 1]
                w = (q > cut).astype(float) / k
                w[q == cut] = (1 - w.sum()) / (q == cut).sum()
            assert (
                abs(1 / (w @ w) - v.ESS) < 1e-6
                and abs((w @ QF - QF.mean()) * 100 - v.FSG) < 1e-7
            )
            if v.policy.startswith("ess"):
                assert abs(v.ESS - int(v.policy[3:])) < 1e-7
    for md in ROOT.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", md.read_text()):
            if target.startswith(("http", "#")):
                continue
            assert (ROOT / unquote(target.split("#")[0])).exists(), (md, target)
    assert (
        len(list((ROOT / "figures").glob("*.pdf")))
        == len(list((ROOT / "figures").glob("*.png")))
        == 8
    )
    print(
        "Verified 1,200 states, spectrum sums, 144 anchor/model/target rows, all offline policy expectations, local links and eight figure pairs."
    )


if __name__ == "__main__":
    main()
