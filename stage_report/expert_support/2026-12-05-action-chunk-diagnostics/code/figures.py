"""Plot the deliverable CSV/NPZ inputs. All panels are directly reproducible."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import ROOT, MODELS

P = ROOT / "plot_data"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
TASKS = ["Shoes", "Cup", "Clock"]
colors = ["#176b87", "#b85d24", "#4a7e4d", "#9662a1", "#6788a9", "#b59840"]
labels = dict(
    MC5k="MC 5k",
    MC10k="MC 10k",
    EGRminus="EGR−",
    EGRplus="EGR+",
    MCAdv="MC Adv",
    TDAdv="TD Adv",
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e6e9e8",
        "grid.linewidth": 0.55,
        "legend.frameon": False,
    }
)


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(OUT / (name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def sub(nr, nc, w, h):
    return plt.subplots(nr, nc, figsize=(w, h), layout="constrained", squeeze=False)


def box(ax, vals, names, cs):
    b = ax.boxplot(
        vals,
        showfliers=False,
        patch_artist=True,
        tick_labels=names,
        widths=0.64,
        medianprops={"color": "black", "linewidth": 1},
    )
    for pp, c in zip(b["boxes"], cs):
        pp.set_facecolor(c)
        pp.set_alpha(0.65)


def cdf(ax, v, c, label):
    v = np.sort(np.asarray(v).ravel())
    x = np.linspace(0, len(v) - 1, min(601, len(v))).astype(int)
    ax.plot(v[x], (x + 1) / len(v), color=c, label=label, lw=1.8)


def main():
    state = pd.read_csv(ROOT / "per_state_metrics.csv")
    critic = pd.read_csv(P / "critic.csv.gz")
    pairs = np.load(P / "closed_pairs.npz")
    fig, aa = sub(1, 3, 9, 2.7)
    for j, (field, title) in enumerate(
        [
            ("distance", "All 496 pairs · normalized RMS"),
            ("raw_joint_rms_mean", "State mean · joints (rad)"),
            ("raw_grip_rms_mean", "State mean · gripper command"),
        ]
    ):
        for c, t in zip(colors, TASKS):
            vs = (
                pairs[t + "_distance"]
                if j == 0
                else state[state.task == t][field].values
            )
            cdf(aa[0, j], vs, c, t)
        ax = aa[0, j]
        ax.set_xlabel(title)
        ax.set_ylim(0, 1.02)
        ax.set_xscale("log")
    aa[0, 0].set_ylabel("Empirical CDF")
    aa[0, 0].legend()
    save(fig, "01_pairwise_distance")
    step = pd.read_csv(P / "step.csv.gz")
    fig, aa = sub(1, 3, 9, 2.8)
    for j, (group, title, col) in enumerate(
        [
            ("joint", "Joint dispersion (rad)", "candidate_std"),
            ("grip", "Gripper dispersion (command)", "candidate_std"),
            ("all", "Normalized pair RMS", "pair_norm_rms"),
        ]
    ):
        for c, t in zip(colors, TASKS):
            v = (
                step[(step.task == t) & (step.group == group)]
                .groupby(["seed", "step"])[col]
                .mean()
                .groupby("step")
            )
            mean = v.mean()
            se = v.sem()
            ax = aa[0, j]
            ax.fill_between(
                mean.index, mean - 1.96 * se, mean + 1.96 * se, color=c, alpha=0.12
            )
            ax.plot(mean.index, mean, c=c, label=t)
        ax.set_xlabel("Action prefix step")
        ax.set_ylabel(title)
        ax.set_xlim(0.9, 10.1)
        ax.set_xticks([1, 3, 5, 7, 10])
    aa[0, 0].legend()
    save(fig, "02_prefix_diversity")
    spec = pd.read_csv(P / "spectrum.csv.gz")
    fig, aa = sub(1, 2, 7.5, 2.8)
    for c, t in zip(colors, TASKS):
        v = (
            spec[spec.task == t]
            .groupby(["seed", "pc"])
            .fraction.mean()
            .groupby("pc")
            .mean()
        )
        aa[0, 0].plot(v.index, v, c=c, label=t)
    aa[0, 0].set(
        xlabel="Principal component", ylabel="Explained variance fraction", yscale="log"
    )
    aa[0, 0].legend()
    box(aa[0, 1], [state[state.task == t].eff_rank for t in TASKS], TASKS, colors)
    aa[0, 1].set_ylabel("Effective rank (per state)")
    save(fig, "03_covariance")
    fig, aa = sub(2, 2, 9, 5.4)
    for j, col in enumerate(["q_range", "q_std"]):
        shoe = critic[critic.task == "Shoes"]
        box(
            aa[0, j],
            [shoe[shoe.model == m][col] for m in MODELS],
            [labels[m] for m in MODELS],
            colors,
        )
        aa[0, j].set_ylabel("Score range" if j == 0 else "Score SD")
        aa[0, j].set_title("Shoes · shared states")
        aa[0, j].tick_params(axis="x", rotation=22)
        ax = aa[1, j]
        for c, t, m in zip(colors, TASKS, ["MC5k", "CupMC", "ClockMC"]):
            d = (
                critic[(critic.task == t) & (critic.model == m)]
                .groupby(["seed", "quarter"])[col]
                .mean()
                .groupby("quarter")
            )
            ax.plot(d.mean().index, d.mean(), marker="o", color=c, label=t)
            ax.fill_between(
                d.mean().index, d.quantile(0.25), d.quantile(0.75), color=c, alpha=0.12
            )
        ax.set(
            xticks=[1, 2, 3, 4],
            xlabel="Trajectory progress quartile",
            ylabel="Score range" if j == 0 else "Score SD",
        )
    aa[1, 0].legend()
    save(fig, "04_critic_spread")
    fig, aa = sub(1, 3, 9, 2.8)
    for j, (t, m) in enumerate(zip(TASKS, ["MC5k", "CupMC", "ClockMC"])):
        x = pairs[t + "_distance"].ravel()
        y = pairs[t + "_" + m].ravel()
        ax = aa[0, j]
        ax.hexbin(
            x,
            y,
            gridsize=46,
            bins="log",
            mincnt=1,
            cmap="Blues",
            linewidths=0,
            rasterized=True,
        )
        ax.set(
            title=t, xlabel="Normalized pair RMS", ylabel="Absolute score difference"
        )
    save(fig, "05_distance_score")
    risk = pd.read_csv(P / "oracle_distance_bins.csv")
    op = np.load(P / "oracle_pairs.npz")
    fig, aa = sub(2, 2, 7.8, 5.1)
    for j, lab in enumerate(["QF", "QD"]):
        ax = aa[0, j]
        x = op["distance"].ravel()
        y = np.abs(op[lab.lower() + "_diff"].ravel())
        ax.hexbin(
            x,
            y,
            gridsize=30,
            bins="log",
            mincnt=1,
            cmap="Blues",
            linewidths=0,
            rasterized=True,
        )
        ax.set(xlabel="Normalized pair RMS", ylabel="Absolute " + lab + " difference")
        ax = aa[1, j]
        for c, spl in zip(colors, ["development", "final"]):
            v = risk[(risk.target == lab) & (risk.split == spl)]
            for _, g in v.groupby("seed"):
                ax.plot(g.bin, g.absolute_risk_delta, color=c, alpha=0.16)
            t = v.groupby("bin").absolute_risk_delta.mean()
            ax.plot(
                t.index,
                t,
                c=c,
                label="Development" if spl == "development" else "Historical Final",
                marker="o",
            )
        ax.set(
            xticks=[1, 2, 3, 4],
            xlabel="Within-anchor action distance quartile",
            ylabel="Mean absolute " + lab + " difference",
        )
    aa[1, 0].legend()
    save(fig, "06_distance_oracle")
    pre = pd.read_csv(ROOT / "per_anchor_metrics.csv")
    fig, aa = sub(2, 2, 9.5, 5.7)
    for j, lab in enumerate(["QF", "QD"]):
        ax = aa[0, j]
        x = abs(op["MC5k"].ravel())
        y = abs(op[lab.lower() + "_diff"].ravel())
        ax.hexbin(
            x,
            y,
            gridsize=32,
            bins="log",
            mincnt=1,
            cmap="Purples",
            linewidths=0,
            rasterized=True,
        )
        ax.set(
            xlabel="Absolute MC 5k score difference",
            ylabel="Absolute " + lab + " difference",
        )
        ax = aa[1, j]
        for sidx, spl in enumerate(["development", "final"]):
            g = pre[(pre.split == spl) & (pre.target == lab)].groupby("model")
            for k, col in enumerate(["all_accuracy", "reliable_accuracy"]):
                v = g[col].mean().reindex(MODELS)
                ax.scatter(
                    np.arange(6) + (sidx - 0.5) * 0.22 + (k - 0.5) * 0.07,
                    v,
                    color=colors[sidx],
                    marker="o" if k == 0 else "^",
                    s=29,
                    label=("Dev" if sidx == 0 else "Final")
                    + (" · non-ties" if k == 0 else " · reliable"),
                )
        ax.axhline(0.5, color="0.45", ls="--", lw=0.8)
        ax.set(
            xticks=range(6),
            xticklabels=[labels[m] for m in MODELS],
            ylabel=lab + " ordering accuracy",
        )
        ax.tick_params(axis="x", rotation=22)
    aa[1, 0].legend(fontsize=7, ncol=2)
    save(fig, "07_score_oracle")
    data = pd.read_csv(P / "policies.csv")
    fig, aa = sub(2, 3, 10, 5)
    for i, spl in enumerate(["development", "final"]):
        for j, (field, title) in enumerate(
            [
                ("ESS", "Effective sample size"),
                ("KL", "KL to uniform (nats)"),
                ("beta", "Raw softmax β"),
            ]
        ):
            ax = aa[i, j]
            for c, m in zip(colors, MODELS):
                g = (
                    data[
                        (data.split == spl) & (data.model == m) & (data.policy == "raw")
                    ]
                    .groupby("beta")[[k for k in ["ESS", "KL", "FSG"]]]
                    .mean()
                    .reset_index()
                )
                ax.plot(g[field], g.FSG, c=c, marker=".", lw=1.25, label=labels[m])
                if field == "ESS":
                    same = (
                        data[
                            (data.split == spl)
                            & (data.model == m)
                            & data.policy.isin(["ess8", "ess16", "ess24"])
                        ]
                        .groupby("policy")[["ESS", "FSG"]]
                        .mean()
                    )
                    ax.scatter(
                        same.ESS,
                        same.FSG,
                        marker="D",
                        s=16,
                        edgecolors=c,
                        facecolors="none",
                        linewidths=0.8,
                    )
            ax.axhline(0, lw=0.7, c=".5")
            ax.set(
                xlabel=title,
                ylabel=("Dev" if i == 0 else "Historical Final") + " FSG (pp)",
            )
            if field == "beta":
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlim(0, 110)
                ax.set_xticks([0, 1, 5, 20, 100], labels=["0", "1", "5", "20", "100"])
    aa[0, 0].legend(fontsize=7, ncol=2)
    save(fig, "08_softmax")


if __name__ == "__main__":
    main()
