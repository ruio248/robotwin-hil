"""Generate numeric diagnostics from the frozen Ubuntu extraction and archived models."""

import argparse
import hashlib
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from core import Frozen, MODELS, ROOT, dump, read
from closed import analyze
from oracle import oracle_analysis


def main(cache):
    raw = ROOT / "plot_data"
    raw.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    mods = {m: Frozen(cache, m) for m in MODELS + ["Cup", "Clock"]}
    closed, cp = analyze(cache, mods)
    oracle, op = oracle_analysis(cache, mods)
    audit = read(cache / "data/audit.json")
    mm = pd.DataFrame(audit["mismatch"])
    mm.to_csv(ROOT / "first_pool_audit.csv", index=False)
    first = pd.DataFrame(audit["first"])
    first.to_csv(raw / "first_obs_pools.csv", index=False)
    extra = read(cache / "data/extra_audit.json")
    cup = pd.DataFrame(extra["cup"])
    cup.to_csv(raw / "cup_first_numeric.csv", index=False)
    summary = dict(
        full_pool_inventory=extra["counts"],
        cup_first=cup.groupby("other")
        .agg(
            exact=("numeric_equal", "sum"),
            noise=("noise_equal", "sum"),
            max_abs=("all_maxabs", "max"),
            joint_rmse=("joint_rmse", lambda x: np.sqrt(np.mean(x * x))),
        )
        .to_dict("index"),
        counts=audit["counts"],
        first_pairs=first.groupby("task")[["obs_equal", "pool_equal"]]
        .sum()
        .to_dict("index"),
        first_shoes=mm.groupby("method")
        .agg(
            obs=("obs_equal", "sum"),
            noise=("noise_equal", "sum"),
            byte_equal=("identical_bytes", "sum"),
            joint_mae=("joint_mae", "mean"),
            joint_rmse=("joint_rmse", lambda x: np.sqrt(np.mean(x * x))),
            joint_max=("joint_maxabs", "max"),
            grip_mae=("grip_mae", "mean"),
            grip_rmse=("grip_rmse", lambda x: np.sqrt(np.mean(x * x))),
            grip_max=("grip_maxabs", "max"),
            all_mae=("all_numeric_mae", "mean"),
            all_rmse=("all_numeric_rmse", lambda x: np.sqrt(np.mean(x * x))),
            all_max=("all_numeric_maxabs", "max"),
        )
        .to_dict("index"),
        closed=closed,
        oracle=oracle,
        closed_score_parity=cp,
        oracle_max_abs_score_parity=op,
    )
    dump(ROOT / "metrics.json", summary)
    src = read(cache / "inputs.json")
    codehash = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "code").glob("*.py"))
    }
    dump(
        ROOT / "SOURCE_MANIFEST.json",
        dict(
            base_git="0dda451e75701e69d23410def0fa67a46b0ff6d5",
            code_sha256=codehash,
            data_git=dict(
                shoes="77a0a23b763b5d972d95684bf55b2955776f385a",
                cup="bb2b8eb3b9863d3ae185f5ab828b3630211bb340",
                clock="e68ce82ce9ee5cfdcfc041a629b9fd3ced294714",
                jg_closed="f536c309e46921beef6d7a203a1006fcce29d275",
            ),
            versions={
                k: version(k)
                for k in ["numpy", "scipy", "torch", "matplotlib", "pandas"]
            },
            python=platform.python_version(),
            frozen_inputs=src,
            adv_scores_file_hashes=read(cache / "locks/adv_oracle.json")["hashes"],
            action_scales={m: v.scale.tolist() for m, v in mods.items()},
            ubuntu_original_files=audit["files"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    main(p.parse_args().cache)
