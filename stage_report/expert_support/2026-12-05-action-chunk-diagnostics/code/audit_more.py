"""CPU audit of first Cup pools and complete per-arm pool inventory."""

import json
import numpy as np
from extract import CLOCK, CUP, EGR, G, J, SHOES, read


def run():
    counts = {}
    cup = []
    for task, arms in [
        (
            "Shoes",
            {
                "Random": SHOES / "random",
                "MCMax": SHOES / "max",
                "MCMin": SHOES / "min",
                "EGRMax": EGR / "max",
                "EGRMin": EGR / "min",
            },
        ),
        ("Cup", {m: CUP / "formal" / m for m in ["random", "max", "min"]}),
    ]:
        counts[task] = {}
        for method, path in arms.items():
            files = sum(1 for _ in path.glob("batch_[0-9][0-9]/pools/*.npz"))
            eps = sum(
                len(read(p)["episodes"])
                for p in path.glob("batch_[0-9][0-9]/trace/manifest.json")
            )
            assert eps == 100
            counts[task][method] = dict(pools=files, episodes=eps)
    counts["Clock"] = {}
    from zipfile import ZipFile

    for m in ["random", "max", "min"]:
        n = 0
        files = sorted((CLOCK / "formal" / m).glob("*/episode.json"))
        for p in files:
            e = read(p)
            with (
                ZipFile(p.with_name("trajectory.npz")) as archive,
                archive.open("pools.npy") as f,
            ):
                version = np.lib.format.read_magic(f)
                header = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )(f)
                assert header[0] == (e["queries"], 32, 10, 14)
                n += e["queries"]
        counts["Clock"][m] = dict(pools=n, episodes=len(files))
    for p in sorted(
        (CUP / "formal/random").glob("batch_[0-9][0-9]/pools/*_query_000.npz")
    ):
        name = p.name
        b = p.parent.parent.name
        with np.load(p) as z:
            x = z["actions"]
            nx = z["noise_sha256"].tolist()
        for m in ["max", "min"]:
            with np.load(CUP / "formal" / m / b / "pools" / name) as z:
                y = z["actions"]
                ny = z["noise_sha256"].tolist()
            d = x.astype(float) - y.astype(float)
            cup.append(
                dict(
                    seed=int(name.split("_")[1]),
                    other=m,
                    random_dtype=str(x.dtype),
                    other_dtype=str(y.dtype),
                    noise_equal=nx == ny,
                    byte_equal=x.tobytes() == y.tobytes(),
                    numeric_equal=np.array_equal(x, y),
                    joint_rmse=np.sqrt(np.mean(d[:, :, J] ** 2)),
                    grip_rmse=np.sqrt(np.mean(d[:, :, G] ** 2)),
                    all_maxabs=abs(d).max(),
                )
            )
    print(json.dumps(dict(counts=counts, cup=cup), default=lambda x: x.item()))


if __name__ == "__main__":
    run()
