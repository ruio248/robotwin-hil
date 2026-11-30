"""Verify the saved Oracle Q-F audit against all frozen source files."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


manifest = read(ROOT / "source_manifest.json")
base = Path(os.environ.get("ORACLE_BENCHMARK_BASE", manifest["base"]))
assert manifest["branch_file_count"] == 3072
assert manifest["input_file_count"] == len(manifest["files_sha256"]) == 3088
for name, digest in manifest["files_sha256"].items():
    assert sha256(base / name) == digest, name

data = read(ROOT / "candidate_scores.json")
assert data["protocol"]["model_key"] == "mc/D100/seed2042/step5000"
assert data["protocol"]["historical_key"] == "historical_sarsa/step3000"
assert data["protocol"]["continuation_seeds"] == list(range(701001, 701009))
assert len(data["anchors"]) == 12
seen = set()
for anchor in data["anchors"]:
    split, seed = anchor["split"], anchor["scene_seed"]
    assert split in ("development", "final") and seed not in seen
    seen.add(seed)
    rows = anchor["candidates"]
    assert len(rows) == 32
    assert [row["candidate_index"] for row in rows] == list(range(32))
    returns = np.asarray([row["continuation_returns"] for row in rows])
    failures = np.asarray([row["continuation_failures"] for row in rows])
    assert returns.shape == failures.shape == (32, 8)
    assert np.isfinite(returns).all() and np.isin(failures, (0, 1)).all()
    q_d = returns.mean(1)
    q_f = failures.mean(1)
    assert np.allclose(q_d, [row["oracle_q_d"] for row in rows], atol=1e-12, rtol=0)
    assert np.array_equal(q_f, [row["oracle_q_f"] for row in rows])
    assert anchor["oracle_q_f_constant"] == bool(np.ptp(q_f) == 0)
    scores = {
        "oracle_q_d_vs_oracle_q_f": q_d,
        "learned_mc_q_vs_oracle_q_f": np.asarray([row["learned_mc_q"] for row in rows]),
        "historical_sarsa_q_vs_oracle_q_f": np.asarray([row["historical_sarsa_q"] for row in rows]),
    }
    for name, x in scores.items():
        c = anchor["correlations"][name]
        if np.ptp(q_f) == 0 or np.ptp(x) == 0:
            assert c["pearson"] is c["spearman"] is None
        else:
            assert abs(c["pearson"] - pearsonr(x, q_f).statistic) < 1e-12
            assert abs(c["spearman"] - spearmanr(x, q_f).statistic) < 1e-12
    choices = anchor["selections"]
    random = float(q_f.mean())
    assert choices["random"]["candidate_index"] is None
    assert choices["random"]["failure_probability"] == random
    for name, x in (
        ("oracle_max_q_d", q_d),
        ("oracle_max_q_f", q_f),
        ("learned_mc_max_q", scores["learned_mc_q_vs_oracle_q_f"]),
        ("historical_sarsa_max_q", scores["historical_sarsa_q_vs_oracle_q_f"]),
    ):
        item = choices[name]
        ix = int(np.argmax(x))
        assert item["candidate_index"] == ix
        assert item["failure_probability"] == float(q_f[ix])
        assert abs(item["failure_selection_gain_vs_random"] - (q_f[ix] - random)) < 1e-12

for split, expected in (("development", 8), ("final", 4)):
    anchors = [a for a in data["anchors"] if a["split"] == split]
    assert len(anchors) == expected
    group = data["summary"][split]
    assert group["anchors"] == expected
    assert group["constant_q_f_anchor_seeds"] == [a["scene_seed"] for a in anchors if a["oracle_q_f_constant"]]
    for method, result in group["selections_macro_over_all_anchors"].items():
        assert abs(result["mean_empirical_failure_probability"] -
                   np.mean([a["selections"][method]["failure_probability"] for a in anchors])) < 1e-12
        assert abs(result["mean_failure_selection_gain_vs_random"] -
                   np.mean([a["selections"][method]["failure_selection_gain_vs_random"] for a in anchors])) < 1e-12

assert (ROOT / "learned_mc_q_vs_oracle_q_f.png").stat().st_size > 1000
assert (ROOT / "learned_mc_q_vs_oracle_q_f.pdf").stat().st_size > 1000
report = ROOT / "REPORT.md"
if not report.is_file():
    report = ROOT / "README.md"
text = report.read_text()
assert "Development 与 Final 分别汇总" in text and "同数据" in text
print(json.dumps({"verified": True, "branch_files": 3072, "anchors": 12,
                  "candidate_scores": 384, "continuations": 3072}, ensure_ascii=False))
