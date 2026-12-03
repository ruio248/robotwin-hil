"""Shared paths and immutable protocol for the JG Shoes experiment."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get('SHOES_EGR_ROOT', '/ssd_data/mc_egr_mechanism_20261203'))
SOURCE = Path(__file__).resolve().parents[2]
REPORT = SOURCE / 'stage_report/expert_support/2026-12-03-mc-egr-mechanism'
OLD = SOURCE / 'stage_report/expert_support/2026-12-03-active-enhanced-sampling'
D100 = Path('/ssd_data/resample_offline_q_20261130')
SEEDS = (1042, 2042, 3042)
STEPS = (1000, 3000, 5000, 10000)
GRID = [('positive', .1)] + [(direction, value) for value in (.01, .5, 1.) for direction in ('negative', 'positive')]
MODELS = ROOT / 'training'
ASSET = ROOT / 'mapped_assets.json'
CACHE = ROOT / 'mapped_cache.json'
BASE = 'bb2b8eb3b9863d3ae185f5ab828b3630211bb340'
Q_SHA = 'ed9e5c69cb73a8273c68a67258371622eaf448524cd24cb8089f7d8bf4826a66'

def read(path):
    return Path(path).read_text()

def data(path):
    return json.loads(read(path))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)

def mirror(path):
    return ROOT / 'frozen' / Path(path).relative_to('/')

def tag(direction, weight, aligned=False):
    return f"{direction}_{weight:g}" + ('_aligned' if aligned else '')
