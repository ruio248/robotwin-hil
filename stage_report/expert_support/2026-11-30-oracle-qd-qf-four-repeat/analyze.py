#!/usr/bin/env python3
"""Read-only four-continuation Oracle Q-D/Q-F analysis.

The input stream IDs are frozen by the original preliminary four-repeat audit.
This script writes only into its own report directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr


REPORT = Path(__file__).resolve().parent
DEFAULT_ORACLE = Path(
    "/hdd/robotwin-hil-worktrees/dagger-audit/outputs/"
    "offline_q_oracle_benchmark_20261130/oracle12"
)
DEFAULT_HISTORICAL = Path(
    "/hdd/robotwin-hil-worktrees/dagger-audit/outputs/oracle_shoes_20261129"
)
GROUPS = {"group_1": (701001, 701002), "group_2": (701005, 701006)}
HISTORICAL_STREAMS = (701001, 701002, 701003, 701004)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def correlation(qd: np.ndarray, qf: np.ndarray) -> dict:
    if np.ptp(qd) <= 1e-10 or np.ptp(qf) <= 1e-10:
        return {"pearson": None, "spearman": None,
                "undefined_reason": "constant Q-D" if np.ptp(qd) <= 1e-10 else "constant Q-F"}
    pearson = float(pearsonr(qd, qf).statistic)
    spearman = float(spearmanr(qd, qf).statistic)
    assert np.isfinite(pearson) and np.isfinite(spearman)
    return {"pearson": pearson, "spearman": spearman, "undefined_reason": None}


def average(rows: list[dict], key: str) -> dict:
    valid = [row[key] for row in rows if row[key] is not None]
    return {"mean": float(np.mean(valid)) if valid else None,
            "valid_anchors": len(valid), "undefined_anchors": len(rows) - len(valid)}


def branch_arrays(oracle: Path, anchor: dict, file_hash: hashlib._hashlib.HASH):
    seed, query = anchor["scene_seed"], anchor["query_index"]
    streams = GROUPS["group_1"] + GROUPS["group_2"]
    returns = np.empty((4, 32), dtype=np.float64)
    failures = np.empty((4, 32), dtype=np.float64)
    for si, stream in enumerate(streams):
        for candidate in range(32):
            path = oracle / str(seed) / "branches" / str(stream) / f"{candidate}.json"
            raw = path.read_bytes()
            file_hash.update(str(path.relative_to(oracle)).encode() + b"\0" + raw)
            record = json.loads(raw)
            assert (record["scene_seed"], record["anchor_query"],
                    record["candidate"], record["continuation_seed"]) == (
                        seed, query, candidate, stream)
            assert record["split"] == "development"
            assert record["failure"] == int(not record["success"])
            assert max(record["restoration"].values()) <= 1e-6
            expected = sum(reward * 0.9 ** i for i, reward in enumerate(record["rewards"]))
            assert abs(record["discounted_return"] - expected) < 1e-5
            returns[si, candidate] = record["discounted_return"]
            failures[si, candidate] = record["failure"]
    return returns, failures


def historical_arrays(root: Path, file_hash: hashlib._hashlib.HASH):
    base = root / "100002" / "branches"
    returns = np.empty((4, 32), dtype=np.float64)
    failures = np.empty((4, 32), dtype=np.float64)
    for si, stream in enumerate(HISTORICAL_STREAMS):
        for candidate in range(32):
            path = base / str(stream) / f"{candidate}.json"
            raw = path.read_bytes()
            file_hash.update(str(path.relative_to(root)).encode() + b"\0" + raw)
            record = json.loads(raw)
            assert (record["seed"], record["stream"], record["index"]) == (
                100002, stream, candidate)
            returns[si, candidate] = record["return"]
            failures[si, candidate] = record["failure"]
    return returns, failures


def make_figure(rows: list[dict], path: Path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for axis, row in zip(axes.flat, rows):
        points = row["candidates"]
        qd = [point["oracle_qd"] for point in points]
        qf = [point["oracle_qf"] for point in points]
        axis.scatter(qd, qf, s=24, alpha=0.75)
        axis.set_ylim(-0.06, 1.06)
        axis.set_title(f'{row["scene_seed"]} / {row["planned_phase"]} (query {row["query_index"]})')
        combined = row["correlations"]["combined"]
        if combined["pearson"] is None:
            caption = "Pearson/Spearman undefined: constant Q-F"
        else:
            caption = f'Pearson {combined["pearson"]:.3f}  Spearman {combined["spearman"]:.3f}'
        axis.text(0.02, 0.96, caption, va="top", transform=axis.transAxes,
                  fontsize=8, bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        axis.set_xlabel("Mean Oracle Q-D (discounted D return)")
        axis.set_ylabel("Empirical Oracle Q-F (failure rate)")
        axis.grid(alpha=0.2)
    fig.suptitle("Development anchors: 32 candidates × 4 frozen continuations", fontsize=15)
    fig.savefig(path.with_suffix(".png"), dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle-root", type=Path, default=DEFAULT_ORACLE)
    parser.add_argument("--historical-root", type=Path, default=DEFAULT_HISTORICAL)
    args = parser.parse_args()
    audit = load_json(args.oracle_root / "preliminary_four_repeat_audit.json")
    assert audit["streams"] == {"first": list(GROUPS["group_1"]),
                                "second": list(GROUPS["group_2"])}
    assert audit["summary"]["branch_count"] == 1024
    plan = load_json(args.oracle_root / "anchor_plan.json")
    anchors = [row for row in plan["anchors"] if row["split"] == "development"]
    assert len(anchors) == 8 and len({a["scene_seed"] for a in anchors}) == 8

    fingerprint = hashlib.sha256()
    rows = []
    for anchor in anchors:
        returns, failures = branch_arrays(args.oracle_root, anchor, fingerprint)
        q1, q2 = returns[:2].mean(0), returns[2:].mean(0)
        f1, f2 = failures[:2].mean(0), failures[2:].mean(0)
        combined_qd, combined_qf = returns.mean(0), failures.mean(0)
        correlations = {
            "combined": correlation(combined_qd, combined_qf),
            "group_1_qd_vs_group_2_qf": correlation(q1, f2),
            "group_2_qd_vs_group_1_qf": correlation(q2, f1),
        }
        rows.append({
            "scene_seed": anchor["scene_seed"],
            "query_index": anchor["query_index"],
            "planned_phase": anchor["planned_phase"],
            "correlations": correlations,
            "failure_rate_constant": bool(np.ptp(combined_qf) <= 1e-10),
            "group_1_failure_rate_constant": bool(np.ptp(f1) <= 1e-10),
            "group_2_failure_rate_constant": bool(np.ptp(f2) <= 1e-10),
            "candidates": [{
                "candidate": i,
                "oracle_qd": float(combined_qd[i]), "oracle_qf": float(combined_qf[i]),
                "group_1_qd": float(q1[i]), "group_1_qf": float(f1[i]),
                "group_2_qd": float(q2[i]), "group_2_qf": float(f2[i]),
            } for i in range(32)],
        })
    historical_fingerprint = hashlib.sha256()
    old_qd, old_qf = historical_arrays(args.historical_root, historical_fingerprint)
    historical = correlation(old_qd.mean(0), old_qf.mean(0))
    assert historical["pearson"] is not None and historical["spearman"] is not None
    assert abs(historical["pearson"] - 0.981) < 0.0005
    assert abs(historical["spearman"] - 0.957) < 0.0005

    summary = {}
    for comparison in ("combined", "group_1_qd_vs_group_2_qf", "group_2_qd_vs_group_1_qf"):
        summary[comparison] = {
            metric: average([row["correlations"][comparison] for row in rows], metric)
            for metric in ("pearson", "spearman")
        }
    summary["constant_failure_anchors"] = [row["scene_seed"] for row in rows
                                            if row["failure_rate_constant"]]
    result = {
        "scope": "8 development anchors × 32 candidates × 4 existing continuations; offline only",
        "groups": {key: list(value) for key, value in GROUPS.items()},
        "branch_count": 1024,
        "source_branch_sha256": fingerprint.hexdigest(),
        "historical_100002": {
            "streams": list(HISTORICAL_STREAMS), "branch_count": 128,
            "source_branch_sha256": historical_fingerprint.hexdigest(),
            "pearson": historical["pearson"], "spearman": historical["spearman"],
        },
        "anchors": rows, "summary": summary,
    }
    (REPORT / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    make_figure(rows, REPORT / "qd_vs_qf_8_anchors")
    print(json.dumps({"summary": summary, "historical_100002": result["historical_100002"]}, indent=2))


if __name__ == "__main__":
    main()
