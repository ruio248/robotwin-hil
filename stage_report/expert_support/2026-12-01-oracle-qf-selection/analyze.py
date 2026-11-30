"""Offline Q-F correlation and failure-selection audit of the frozen Oracle pool.

Reads only existing branch JSON and frozen Q scores. No simulator or model inference.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get(
    "ORACLE_BENCHMARK_BASE", ROOT.parent / "offline_q_oracle_benchmark_20261130"
))
ORACLE = BASE / "oracle12"
STREAMS = tuple(range(701001, 701009))
SELECTED = "mc/D100/seed2042/step5000"
HISTORICAL = "historical_sarsa/step3000"
METHODS = (
    "random",
    "oracle_max_q_d",
    "oracle_max_q_f",
    "learned_mc_max_q",
    "historical_sarsa_max_q",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def correlation(x: np.ndarray, y: np.ndarray) -> dict:
    """Return undefined values for a constant candidate vector."""
    if np.ptp(y) <= 1e-12:
        return {"pearson": None, "spearman": None, "undefined_reason": "oracle_q_f_constant"}
    if np.ptp(x) <= 1e-12:
        return {"pearson": None, "spearman": None, "undefined_reason": "predictor_constant"}
    pearson = float(pearsonr(x, y).statistic)
    spearman = float(spearmanr(x, y).statistic)
    assert np.isfinite(pearson) and np.isfinite(spearman)
    return {"pearson": pearson, "spearman": spearman, "undefined_reason": None}


def choose(q_d: np.ndarray, q_f: np.ndarray, learned: np.ndarray, historical: np.ndarray) -> dict:
    """Random means the exact uniform expectation over the 32 frozen candidates."""
    random_failure = float(q_f.mean())
    scores = {
        "oracle_max_q_d": q_d,
        "oracle_max_q_f": q_f,
        "learned_mc_max_q": learned,
        "historical_sarsa_max_q": historical,
    }
    selected = {
        "random": {
            "candidate_index": None,
            "candidate_tie_count": 32,
            "failure_probability": random_failure,
            "failure_selection_gain_vs_random": 0.0,
        }
    }
    for name, values in scores.items():
        highest = values.max()
        tied = np.flatnonzero(np.isclose(values, highest, rtol=0, atol=1e-12))
        index = int(tied[0])
        failure_probability = float(q_f[index])
        selected[name] = {
            "candidate_index": index,
            "candidate_tie_count": int(len(tied)),
            "failure_probability": failure_probability,
            "failure_selection_gain_vs_random": failure_probability - random_failure,
        }
    return selected


def load_branches(anchor: dict, hashes: dict) -> tuple[np.ndarray, np.ndarray]:
    seed = anchor["scene_seed"]
    returns = np.empty((32, 8), dtype=np.float64)
    failures = np.empty((32, 8), dtype=np.float64)
    with np.load(ORACLE / str(seed) / "pool.npz") as pool:
        assert pool["chunks"].shape == (32, 10, 14)
        prefix_hash = str(pool["prefix_hash"])
        limit = int(pool["step_limit"])
    for index in range(32):
        for repeat, stream in enumerate(STREAMS):
            path = ORACLE / str(seed) / "branches" / str(stream) / f"{index}.json"
            result = read(path)
            assert result["scene_seed"] == seed
            assert result["anchor_query"] == anchor["query_index"]
            assert result["candidate"] == index
            assert result["continuation_seed"] == stream
            assert result["split"] == anchor["split"]
            assert result["prefix_hash"] == prefix_hash
            assert result["remaining_step_budget"] == limit - 10 * anchor["query_index"]
            assert max(result["restoration"].values()) <= 1e-6
            assert bool(result["success"]) != bool(result["failure"])
            assert 10 * anchor["query_index"] < result["final_step"] <= limit
            rewards = np.asarray(result["rewards"], dtype=np.float64)
            assert len(rewards) == (result["final_step"] - 10 * anchor["query_index"] + 9) // 10
            assert np.isfinite(rewards).all() and np.all((0 <= rewards) & (rewards <= 1))
            ret = float(result["discounted_return"])
            assert np.isfinite(ret)
            assert abs(ret - float(rewards @ (0.9 ** np.arange(len(rewards))))) < 1e-5
            returns[index, repeat] = ret
            failures[index, repeat] = int(result["failure"])
            hashes[str(path.relative_to(BASE))] = digest(path)
    return returns, failures


def per_anchor(anchor: dict, evaluation: dict, hashes: dict) -> dict:
    seed = str(anchor["scene_seed"])
    returns, failures = load_branches(anchor, hashes)
    q_d = returns.mean(axis=1)
    q_f = failures.mean(axis=1)
    frozen = evaluation["oracle"][seed]
    assert np.allclose(q_d, frozen["q_d"], atol=1e-12, rtol=0)
    assert np.array_equal(q_f, frozen["q_f"])
    learned = np.asarray(evaluation["models"][SELECTED]["q_scores"][seed], dtype=np.float64)
    historical = np.asarray(evaluation["models"][HISTORICAL]["q_scores"][seed], dtype=np.float64)
    assert learned.shape == historical.shape == q_d.shape == q_f.shape == (32,)
    assert np.isfinite(learned).all() and np.isfinite(historical).all()
    correlations = {
        "oracle_q_d_vs_oracle_q_f": correlation(q_d, q_f),
        "learned_mc_q_vs_oracle_q_f": correlation(learned, q_f),
        "historical_sarsa_q_vs_oracle_q_f": correlation(historical, q_f),
    }
    selections = choose(q_d, q_f, learned, historical)
    candidates = [
        {
            "candidate_index": i,
            "oracle_q_d": float(q_d[i]),
            "oracle_q_f": float(q_f[i]),
            "learned_mc_q": float(learned[i]),
            "historical_sarsa_q": float(historical[i]),
            "continuation_seeds": list(STREAMS),
            "continuation_returns": returns[i].tolist(),
            "continuation_failures": failures[i].astype(int).tolist(),
        }
        for i in range(32)
    ]
    return {
        "scene_seed": int(seed),
        "split": anchor["split"],
        "query_index": anchor["query_index"],
        "planned_phase": anchor["planned_phase"],
        "oracle_q_f_constant": bool(np.ptp(q_f) <= 1e-12),
        "correlations": correlations,
        "selections": selections,
        "candidates": candidates,
    }


def summary(anchors: list[dict]) -> dict:
    assert anchors
    correlations = {}
    for key in anchors[0]["correlations"]:
        correlations[key] = {}
        for metric in ("pearson", "spearman"):
            values = [a["correlations"][key][metric] for a in anchors]
            valid = [v for v in values if v is not None]
            correlations[key][metric] = {
                "mean_valid_anchors": float(np.mean(valid)) if valid else None,
                "valid_anchors": len(valid),
                "undefined_anchors": len(anchors) - len(valid),
            }
    selections = {}
    for method in METHODS:
        selections[method] = {
            "mean_empirical_failure_probability": float(np.mean(
                [a["selections"][method]["failure_probability"] for a in anchors])),
            "mean_failure_selection_gain_vs_random": float(np.mean(
                [a["selections"][method]["failure_selection_gain_vs_random"] for a in anchors])),
        }
    return {
        "anchors": len(anchors),
        "candidates_per_anchor": 32,
        "continuations_per_candidate": 8,
        "constant_q_f_anchor_seeds": [a["scene_seed"] for a in anchors if a["oracle_q_f_constant"]],
        "correlations_macro_over_valid_anchors": correlations,
        "selections_macro_over_all_anchors": selections,
    }


def figure(anchors: list[dict]):
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), constrained_layout=True)
    for ax, anchor in zip(axes.flat, anchors):
        candidates = anchor["candidates"]
        x = np.array([row["learned_mc_q"] for row in candidates])
        y = np.array([row["oracle_q_f"] for row in candidates])
        ax.scatter(x, y, s=20, alpha=0.75,
                   color="#2674a6" if anchor["split"] == "development" else "#db7b25")
        label = "Q-F constant" if anchor["oracle_q_f_constant"] else (
            f"Spearman={anchor['correlations']['learned_mc_q_vs_oracle_q_f']['spearman']:.2f}")
        ax.set_title(f"{anchor['scene_seed']} ({anchor['split']})\n{label}", fontsize=9)
        ax.set_xlabel("Learned MC Q", fontsize=8)
        ax.set_ylabel("Oracle Q-F", fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"learned_mc_q_vs_oracle_q_f.{ext}", dpi=200)
    plt.close(fig)


def report(data: dict):
    fmt = lambda x: "undefined" if x is None else f"{x:.3f}"
    lines = [
        "# Oracle Q-F 与失败选择：冻结分支离线分析", "",
        "本分析仅读取已经完成的 3072 条分支、原候选池和已保存的 Q 评分；没有运行模拟器或训练模型。",
        "锁定模型为 `mc/D100/seed2042/step5000`，历史对照为 `historical_sarsa/step3000`。",
        "每个候选的 Q-D 为 8 次折扣回报的平均，Q-F 为 8 次失败指示变量的平均。", "",
        "## 指标口径", "",
        "Random 是对同一 anchor 的 32 个候选均匀抽样，其经验失败概率取 32 个 Q-F 的平均；"
        "其他方法选分数最大候选，完全相同时取最小候选索引。",
        "Failure Selection Gain = 被选候选的经验 Q-F − Random 的经验 Q-F。正值表示选到了更高经验失败率的候选。",
        "相关系数在每个 anchor 的 32 个候选间计算；表中取有效 anchor 的等权平均。"
        "Q-F 恒定时相关系数记为 undefined，失败概率和增益仍保留。", "",
        "## Development 与 Final 分别汇总", "",
        "| Split | Anchors | Q-D vs Q-F Pearson / Spearman | MC Q vs Q-F Pearson / Spearman | SARSA Q vs Q-F Pearson / Spearman | Q-F 恒定 anchor |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for split in ("development", "final"):
        s = data["summary"][split]
        c = s["correlations_macro_over_valid_anchors"]
        cell = lambda key: f"{fmt(c[key]['pearson']['mean_valid_anchors'])} / {fmt(c[key]['spearman']['mean_valid_anchors'])} (n={c[key]['pearson']['valid_anchors']})"
        lines.append(f"| {split} | {s['anchors']} | {cell('oracle_q_d_vs_oracle_q_f')} | "
                     f"{cell('learned_mc_q_vs_oracle_q_f')} | {cell('historical_sarsa_q_vs_oracle_q_f')} | "
                     f"{', '.join(map(str, s['constant_q_f_anchor_seeds'])) or 'none'} |")
    lines += ["", "## 选择方式的经验失败概率与相对 Random 的增益", "",
              "| Split | 方法 | 经验失败概率 | Failure Selection Gain |",
              "| --- | --- | ---: | ---: |"]
    names = {
        "random": "Random (uniform expectation)",
        "oracle_max_q_d": "Oracle Max-Q-D",
        "oracle_max_q_f": "Oracle Max-Q-F",
        "learned_mc_max_q": "Learned MC Max-Q",
        "historical_sarsa_max_q": "Historical SARSA Max-Q",
    }
    for split in ("development", "final"):
        s = data["summary"][split]
        for method in METHODS:
            row = s["selections_macro_over_all_anchors"][method]
            lines.append(f"| {split} | {names[method]} | "
                         f"{row['mean_empirical_failure_probability']:.3f} | "
                         f"{row['mean_failure_selection_gain_vs_random']:+.3f} |")
    lines += ["", "Final 的固定 MC Max-Q 和历史 SARSA Max-Q 在这 4 个 anchor 上选中的候选，"
              "经验失败概率宏平均同为 0.844；MC Q 虽改善了对 Q-D 的离线排序，"
              "这里没有显示出相对历史 SARSA 的额外失败选择增益。"
              "Final 只有 2 个 Q-F 非恒定 anchor，不能据此推断一般场景的效果。"]
    lines += ["", "## 逐 anchor 结果", "",
              "| Split | Seed | Q-D/Q-F r, ρ | MC/Q-F r, ρ | SARSA/Q-F r, ρ | Random | Oracle-D | Oracle-F | MC | SARSA |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for anchor in data["anchors"]:
        corr = anchor["correlations"]
        cell = lambda name: f"{fmt(corr[name]['pearson'])}, {fmt(corr[name]['spearman'])}"
        p = anchor["selections"]
        lines.append(f"| {anchor['split']} | {anchor['scene_seed']} | "
                     f"{cell('oracle_q_d_vs_oracle_q_f')} | {cell('learned_mc_q_vs_oracle_q_f')} | "
                     f"{cell('historical_sarsa_q_vs_oracle_q_f')} | "
                     f"{p['random']['failure_probability']:.3f} | "
                     f"{p['oracle_max_q_d']['failure_probability']:.3f} | "
                     f"{p['oracle_max_q_f']['failure_probability']:.3f} | "
                     f"{p['learned_mc_max_q']['failure_probability']:.3f} | "
                     f"{p['historical_sarsa_max_q']['failure_probability']:.3f} |")
    lines += ["", "## 解释边界", "",
              "Oracle Max-Q-F 在用于评价的同一批 8 次续跑上挑选经验 Q-F 最大值，存在明显的同数据选择乐观偏差；"
              "Oracle Max-Q-D 也用同一批续跑的回报选候选，然后用这些续跑的失败结果评价，属于同数据分析。"
              "Max-Q-F 是同数据的经验上界，Max-Q-D 是同数据诊断；"
              "它们不是可直接部署方法的无偏闭环效果。",
              "Learned MC Q 与历史 SARSA Q 的候选分数在本次 Q-F 统计前已经固定；Final anchor 没有参与选模，"
              "所以 Final 上的固定 Q 选择没有上述逐候选挑最大同数据 Q-F 偏差。"
              "Development anchor 曾参与 MC 模型选择，Development 指标仍可能偏乐观。",
              "所有经验失败概率仅有每候选 8 次续跑，分辨率为 0.125；"
              "逐 anchor 相关和选择增益会受 Monte Carlo 噪声影响。",
              "", "![Learned MC Q vs Oracle Q-F](learned_mc_q_vs_oracle_q_f.png)", "",
              "完整 32 候选评分、逐次回报和失败指示见 `candidate_scores.json`；"
              "源文件哈希见 `source_manifest.json`。", ""]
    (ROOT / "REPORT.md").write_text("\n".join(lines))


def main():
    lock = read(BASE / "selection_lock.json")
    assert lock["model_key"] == SELECTED and lock["historical_key"] == HISTORICAL
    assert (ORACLE / "ORACLE_DEVELOPMENT_COMPLETE").is_file()
    assert (ORACLE / "ORACLE_FINAL_COMPLETE").is_file()
    anchor_plan = read(ORACLE / "anchor_plan.json")
    anchors = anchor_plan["anchors"]
    assert len(anchors) == 12
    assert sum(a["split"] == "development" for a in anchors) == 8
    assert sum(a["split"] == "final" for a in anchors) == 4
    hashes = {}
    details = []
    for split in ("development", "final"):
        evaluation = read(BASE / f"{split}_evaluation.json")
        assert evaluation["stage"] == split
        assert {SELECTED, HISTORICAL} <= set(evaluation["models"])
        assert evaluation["anchors"] == [a for a in anchors if a["split"] == split]
        details += [per_anchor(a, evaluation, hashes) for a in evaluation["anchors"]]
    assert len(hashes) == 3072
    assert len(details) == 12
    for name in ("selection_lock.json", "development_evaluation.json", "final_evaluation.json"):
        hashes[name] = digest(BASE / name)
    hashes["oracle12/anchor_plan.json"] = digest(ORACLE / "anchor_plan.json")
    for a in anchors:
        hashes[f"oracle12/{a['scene_seed']}/pool.npz"] = digest(ORACLE / str(a["scene_seed"]) / "pool.npz")
    manifest = {"base": str(BASE), "input_file_count": len(hashes),
                "branch_file_count": 3072, "files_sha256": hashes}
    write(ROOT / "source_manifest.json", manifest)
    summary_by_split = {split: summary([a for a in details if a["split"] == split])
                        for split in ("development", "final")}
    data = {"protocol": {"model_key": SELECTED, "historical_key": HISTORICAL,
                         "continuation_seeds": list(STREAMS),
                         "random_definition": "uniform expectation over 32 frozen candidates",
                         "gain_definition": "selected empirical Q-F minus within-anchor mean empirical Q-F",
                         "tie_break": "smallest candidate index"},
            "summary": summary_by_split, "anchors": details}
    write(ROOT / "candidate_scores.json", data)
    figure(details)
    report(data)
    print(json.dumps({"summary": summary_by_split,
                      "candidate_scores": str(ROOT / "candidate_scores.json"),
                      "report": str(ROOT / "REPORT.md")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
