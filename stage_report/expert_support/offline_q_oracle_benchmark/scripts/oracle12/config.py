from common import *
import numpy as np

task = TASKS[0]
previous = REPO/'outputs/failure_shoes_20261129'/task
source = OUT/task
streams = tuple(range(701001, 701009))
plan = read(OUT/'anchor_plan.json')['anchors']
assert len(plan) == 12 and sum(row['split'] == 'development' for row in plan) == 8
assert sum(row['split'] == 'final' for row in plan) == 4

def record(seed, stream, candidate):
    record_root=Path(os.environ.get('ORACLE_RECORD_ROOT',str(OUT)))
    return record_root/str(seed)/'branches'/str(stream)/f'{candidate}.json'
