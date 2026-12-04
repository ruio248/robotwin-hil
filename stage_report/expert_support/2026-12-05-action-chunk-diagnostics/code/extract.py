"""Read immutable Ubuntu archives. Write compact analysis inputs to the given scratch directory."""

import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np

WORK = Path("/hdd/robotwin-hil-worktrees")
SHOES = (
    WORK / "shoes-mc-s10-closed-loop-20261203/outputs/shoes_mc_s10_closed_loop_20261203"
)
EGR = WORK / "shoes-egr-same-host-20261203/outputs/shoes_egr_same_host_20261203"
CUP = (
    WORK
    / "active-enhanced-sampling-20261203/stage_report/expert_support/2026-12-03-active-enhanced-sampling/phase1"
)
CLOCK = Path("/hdd/click_alarmclock_mc_s10_20261204")
J = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
G = [6, 13]


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mixed_groups(n):
    for q in range(4):
        members = [i for i in range(n) if min(3, 4 * i // n) == q]
        if members:
            yield q, members[len(members) // 2]


def extract(out):
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    totals = {}
    mismatch = []
    first_pairs = []

    def record(p):
        if str(p) not in checks:
            checks[str(p)] = digest(p)
        return p

    for task in ["Shoes", "Cup", "Clock"]:
        rows = defaultdict(list)
        num = 0
        eps = 0

        def add(
            seed, i, q, n, A, score, pick, state, executed, stage, arm, feat, limit
        ):
            assert (
                A.shape == (32, 10, 14)
                and score.shape == (32,)
                and np.isfinite(A).all()
                and np.isfinite(score).all()
            )
            assert pick == score.argmax() and np.allclose(
                A[pick], executed, atol=1e-6, rtol=0
            )
            row = dict(
                seed=seed,
                index=i,
                quarter=q,
                count=n,
                actions=A,
                scores=score,
                pick=pick,
                state=state,
                stage=stage,
                arm=arm,
                feature=feat,
                time=1 - 10 * i / limit,
            )
            for key, val in row.items():
                rows[key].append(val)

        if task == "Clock":
            for p in sorted((CLOCK / "formal/max").glob("*/episode.json")):
                ep = read(record(p))
                seed = ep["scene"]["seed"]
                eps += 1
                t = record(p.with_name("trajectory.npz"))
                assert checks[str(t)] == ep["trajectory_sha256"]
                with np.load(t) as z:
                    A, S, Q, ex, geo = (
                        z["pools"],
                        z["query_state"],
                        z["scores"],
                        z["actions"],
                        z["geometry"],
                    )
                    n = len(A)
                    num += n
                    for q, i in mixed_groups(n):
                        hist = geo[: 10 * i + 1]
                        g = hist[-1]
                        stage = (
                            "button_contact"
                            if g[2]
                            else "after_button_contact"
                            if hist[:, 2].any()
                            else "clock_contact"
                            if g[1]
                            else "precontact"
                        )
                        add(
                            seed,
                            i,
                            q,
                            n,
                            A[i],
                            Q[i],
                            ep["decisions"][i]["pick"],
                            S[i],
                            ex[i],
                            stage,
                            ep["scene"]["arm"],
                            [],
                            400,
                        )
                others = [
                    read(record(CLOCK / "formal" / m / str(seed) / "episode.json"))[
                        "decisions"
                    ][0]
                    for m in ["random", "max", "min"]
                ]
                first_pairs.append(
                    dict(
                        task=task,
                        seed=seed,
                        obs_equal=len({x["obs"] for x in others}) == 1,
                        pool_equal=len({x["pool_hash"] for x in others}) == 1,
                    )
                )
        else:
            armroot = (SHOES if task == "Shoes" else CUP / "formal") / "max"
            for b in sorted(armroot.glob("batch_[0-9][0-9]")):
                for ep in read(record(b / "trace/manifest.json"))["episodes"]:
                    assert ep["counted_in_official_result"] and not ep["exception"]
                    seed = ep["scene_seed"]
                    n = len(ep["queries"])
                    num += n
                    eps += 1
                    if task == "Shoes":
                        with np.load(record(b / "reached" / f"{seed}.npz")) as z:
                            state, feat, pose = (
                                z["state"],
                                z["features"],
                                z["pose"],
                            )
                        ref = b.parent.parent / "random" / b.name
                        ref_p = record(ref / "pools" / f"scene_{seed}_query_000.npz")
                        with np.load(ref_p) as z:
                            refact, noise = z["actions"], z["noise_sha256"].tolist()
                        with np.load(record(ref / "reached" / f"{seed}.npz")) as z:
                            refobs = str(z["initial_observation"])
                        for name, root in [
                            ("MC Max", SHOES / "max"),
                            ("MC Min", SHOES / "min"),
                            ("EGR- Max", EGR / "max"),
                            ("EGR- Min", EGR / "min"),
                        ]:
                            bb = root / b.name
                            with np.load(record(bb / "pools" / ref_p.name)) as z:
                                x = z["actions"]
                                d = x.astype(float) - refact
                                same_noise = z["noise_sha256"].tolist() == noise
                            with np.load(record(bb / "reached" / f"{seed}.npz")) as z:
                                same_obs = refobs == str(z["initial_observation"])
                            v = dict(
                                seed=seed,
                                method=name,
                                identical_bytes=x.tobytes() == refact.tobytes(),
                                noise_equal=same_noise,
                                obs_equal=same_obs,
                            )
                            for group, dims in [
                                ("joint", J),
                                ("grip", G),
                                ("all_numeric", list(range(14))),
                            ]:
                                diff = d[:, :, dims]
                                v.update(
                                    {
                                        group + "_mae": abs(diff).mean(),
                                        group + "_rmse": np.sqrt((diff**2).mean()),
                                        group + "_maxabs": abs(diff).max(),
                                    }
                                )
                            mismatch.append(v)
                    else:
                        with np.load(record(CUP / "replay/max" / f"{seed}.npz")) as z:
                            cup, coast = z["cup"], z["coaster"]
                        pool_hash = []
                        obs_hash = []
                        for mode in ["random", "max", "min"]:
                            bb = CUP / "formal" / mode / b.name
                            with np.load(
                                record(bb / "pools" / f"scene_{seed}_query_000.npz")
                            ) as z:
                                pool_hash.append(str(z["candidate_sha256"]))
                            first = (
                                bb
                                / "trace"
                                / ep["directory"]
                                / ep["queries"][0]["file"]
                            )
                            with np.load(record(first)) as z:
                                h = hashlib.sha256()
                                for key in sorted(
                                    k
                                    for k in z.files
                                    if k.startswith(("rgb_", "state_"))
                                ):
                                    h.update(z[key].tobytes())
                                obs_hash.append(h.hexdigest())
                        first_pairs.append(
                            dict(
                                task=task,
                                seed=seed,
                                obs_equal=len(set(obs_hash)) == 1,
                                pool_equal=len(set(pool_hash)) == 1,
                            )
                        )
                    for q, i in mixed_groups(n):
                        at = 10 * i
                        with np.load(
                            record(b / "pools" / f"scene_{seed}_query_{i:03d}.npz")
                        ) as z:
                            A, Q, k = z["actions"], z["scores"], int(z["selected"])
                            assert (
                                str(z["candidate_sha256"])
                                == hashlib.sha256(A.tobytes()).hexdigest()
                            )
                        with np.load(
                            record(
                                b / "trace" / ep["directory"] / ep["queries"][i]["file"]
                            )
                        ) as z:
                            ex = z["absolute_joint_chunk"]
                            s = np.concatenate(
                                [
                                    z["state_" + key]
                                    for key in [
                                        "left_arm_joint_state",
                                        "left_ee_joint_state",
                                        "right_arm_joint_state",
                                        "right_ee_joint_state",
                                    ]
                                ]
                            )
                        if task == "Cup":
                            h = cup[at, 2] - cup[0, 2]
                            lifted = (cup[: at + 1, 2] - cup[0, 2]).max() > 0.03
                            near = np.linalg.norm(cup[at, :2] - coast[at, :2]) < 0.05
                            stage = (
                                "near_target"
                                if lifted and near
                                else "after_lift"
                                if lifted
                                else "before_lift"
                            )
                            arm = "right" if cup[0, 0] > 0 else "left"
                            f = []
                            limit = 500
                        else:
                            assert np.allclose(s, state[i])
                            ht = pose[: at + 1, :2, 2] - pose[0, :2, 2]
                            xy = (
                                abs(
                                    pose[at, :2, :2]
                                    - np.array([[0, -0.17], [0, -0.09]])
                                )
                                < 0.05
                            ).all(1)
                            stage = (
                                "near_target_after_lift"
                                if (xy & (ht.max(0) > 0.04)).any()
                                else "after_lift"
                                if (ht > 0.04).any()
                                else "before_lift"
                            )
                            f = feat[i]
                            arm = "both"
                            limit = 600
                        add(seed, i, q, n, A, Q, k, s, ex, stage, arm, f, limit)
        assert eps == 100
        np.savez_compressed(
            out / (task + ".npz"), **{k: np.asarray(v) for k, v in rows.items()}
        )
        totals[task] = dict(
            episodes=eps, full_max_pools=num, selected=len(rows["seed"])
        )
    (out / "audit.json").write_text(
        json.dumps(
            dict(counts=totals, first=first_pairs, mismatch=mismatch, files=checks),
            default=lambda x: x.item(),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    extract(p.parse_args().output)
