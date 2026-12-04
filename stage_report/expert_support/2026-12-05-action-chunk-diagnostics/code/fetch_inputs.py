"""Copy frozen inputs into scratch. Hosts are SSH aliases for the two original machines."""

import argparse, hashlib, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W = "/hdd/robotwin-hil-worktrees"
M = "/ssd_data/mc_egr_mechanism_20261203"
D = W + "/advantage-dstride-20261202"
C = (
    W
    + "/active-enhanced-sampling-20261203/outputs/active_enhanced_sampling_20261203/cup_mc/seed1042"
)
AC = "/hdd/click_alarmclock_mc_s10_20261204"


def main(cache, ubuntu, jg):
    cache.mkdir(exist_ok=True, parents=True)
    model = cache / "models"
    model.mkdir(exist_ok=True)
    data = cache / "data"
    data.mkdir(exist_ok=True)
    records = {}
    hosts = {"Ubuntu": ubuntu, "JG": jg}

    def get(host, source, target, expected=None):
        dest = cache / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            subprocess.run(
                [
                    "scp",
                    "-q",
                    "-o",
                    "ClearAllForwardings=yes",
                    hosts[host] + ":" + source,
                    str(dest),
                ],
                check=True,
            )
        actual = hashlib.sha256(dest.read_bytes()).hexdigest()
        if expected:
            assert actual == expected, source
        records[str(target)] = {"host": host, "path": source, "sha256": actual}
        return dest

    def metadata(host, source, target):
        return json.loads(get(host, source, target).read_text())

    study = M + "/source/stage_report/expert_support/2026-12-03-mc-egr-mechanism"
    paths = metadata("JG", study + "/CHECKPOINT_MANIFEST.json", "locks/mechanism.json")
    anchors = metadata("JG", study + "/ORACLE_INPUTS.json", "locks/anchors.json")
    for label, kind, step in [
        ("MC5k", "historical_5k", 5000),
        ("MC10k", "matched_mc", 10000),
        ("EGRminus", "negative_0.1", 10000),
        ("EGRplus", "positive_0.1", 10000),
    ]:
        x = next(
            z
            for z in paths
            if z["seed"] == 2042 and z["step"] == step and z["method"] == kind
        )
        get("JG", x["path"], "models/" + label + ".pt", x["sha256"])
        get(
            "JG",
            study + "/scores/" + kind + "/2042/" + str(step) + ".json",
            "locks/" + label + "_scores.json",
        )
    for x in anchors:
        get("JG", x["file"], "oracle/" + str(x["scene_seed"]) + ".npz", x["sha256"])
    adv = D + "/stage_report/expert_support/2026-12-02-advantage-learning"
    locks = metadata("Ubuntu", adv + "/selection_lock.json", "locks/adv_selection.json")
    paths = metadata(
        "Ubuntu", adv + "/CHECKPOINT_MANIFEST.json", "locks/adv_checkpoints.json"
    )["checkpoints"]
    for method, name in [("mc_s10", "MCAdv"), ("td_s10", "TDAdv")]:
        step = locks["groups"][method]["selected_step"]
        path = D + "/results/advantage_v2/2042/" + method + "_" + str(step) + ".pt"
        x = next(v for v in paths if v["path"] == path)
        get("Ubuntu", path, "models/" + name + ".pt", x["sha256"])
    ref = {"hashes": {}, "scores": {}}
    for part in ["development", "final"]:
        name = part + "_full_metrics.json"
        archive = get("Ubuntu", adv + "/" + name, "locks/" + name)
        ref["hashes"][name] = hashlib.sha256(archive.read_bytes()).hexdigest()
        blob = json.loads(archive.read_text())["models"]
        for model, tag in [
            ("MCAdv", "mc_s10_seed2042_step5000"),
            ("TDAdv", "td_s10_seed2042_step1000"),
        ]:
            for anchor in blob[tag]["anchors"]:
                ref["scores"].setdefault(model, {})[str(anchor["anchor"])] = anchor[
                    "candidates"
                ]["score"]
    (cache / "locks/adv_oracle.json").write_text(json.dumps(ref))
    cm = metadata("Ubuntu", C + "/selected.json", "locks/cup.json")
    get(
        "Ubuntu",
        C + "/q_" + str(cm["step"]) + ".pt",
        "models/Cup.pt",
        cm["checkpoint_sha256"],
    )
    cl = metadata("Ubuntu", AC + "/frozen_models.json", "locks/clock.json")
    get(
        "Ubuntu",
        AC + "/weights/mc/100/2042/q_5000.pt",
        "models/Clock.pt",
        cl["q_sha256"],
    )
    (cache / "inputs.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--ubuntu", default="ubuntu")
    p.add_argument("--jg", default="w")
    args = p.parse_args()
    main(args.cache, args.ubuntu, args.jg)
