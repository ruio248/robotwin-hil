"""Assets, output boundaries and historical code paths for the Shoes supplement."""
import hashlib
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
AUDIT = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
EVAL = Path('/hdd/h10_dagger_lora_5050_68_ubuntu_20261115/runtime/eval_runtime')
SIM = Path('/hdd/miniconda3/envs/robotwin_hil/bin/python')
TASK = 'place_dual_shoes'
OUT = BASE / 'outputs/shoes_mc_s10_closed_loop_20261203'
REPORT = BASE / 'stage_report/expert_support/2026-12-03-shoes-mc-s10-closed-loop'
HISTORY = BASE / 'stage_report/expert_support/2026-12-03-active-enhanced-sampling'
BENCH = AUDIT / 'outputs/offline_q_oracle_benchmark_20261130'
CUP = BASE / 'experiments/active_enhanced_sampling_20261203'
SUPPORT = AUDIT / 'experiments/support_three_tasks_20261123'
Q_HASH = 'ed9e5c69cb73a8273c68a67258371622eaf448524cd24cb8089f7d8bf4826a66'
D_HASH = '6e72a58b500a96e2d10f0b6451b038c417a31289be3dfdd9a3481b14bbb607fe'
ENC_HASH = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
MODES = ('native', 'random', 'max', 'min')
PORT = 19635
sys.path.extend([str(CUP), str(SUPPORT), str(BASE)])

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def assets():
    from run_online20 import SPECS
    source = read(HISTORY / 'ASSET_MANIFEST.json')['shoes']
    past = read(BENCH / 'online/online_protocol.json')
    lock = read(BENCH / 'selection_lock.json')
    spec = SPECS[TASK]
    q = Path(source['selected_mc_q'])
    d = Path(source['frozen_d'])
    actor = Path(source['actor'])
    assert past['model_key'] == lock['model_key'] == 'mc/D100/seed2042/step5000'
    assert digest(q) == source['selected_mc_q_sha256'] == past['q_sha256'] == Q_HASH
    assert digest(d) == source['frozen_d_sha256'] == past['d_sha256'] == D_HASH
    assert actor == spec['checkpoint'] and spec['horizon'] == 10
    assert digest(actor / 'params/manifest.ocdbt') == source['actor_manifest_sha256']
    config = read(BASE / 'stage_report/expert_support/offline_q_oracle_benchmark/CONFIG.json')
    norm = Path('assets') / spec['asset'] / 'norm_stats.json'
    expected = {row['path']: row['sha256'] for row in config['sft_checkpoint']['files']}
    assert digest(actor / norm) == expected[str(norm)]
    assert digest(spec['encoder']) == ENC_HASH == config['encoder_sha256'] and past['gamma'] == .9
    return q, d, spec
