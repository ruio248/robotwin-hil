from datetime import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

CTL=Path(__file__).resolve().parent
OUT=CTL.parent
REPO=OUT.parents[2]
CUP='place_empty_cup'
TASKS=('place_dual_shoes',)
MODES=('min','random','max')
OLD=REPO/'outputs/occupancy_cup_paired_td_20261125'
sys.path.insert(0,str(REPO/'experiments/occupancy_cup_20261125'))
from run import EVAL as CUP_EVAL
from run_online20 import SPECS, SIM_PY, EVAL as OTHER_EVAL, write, port_open
def read(p): return json.loads(p.read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def runtime(task): return CUP_EVAL if task==CUP else OTHER_EVAL
def setup(task):
    root=runtime(task)
    os.chdir(root)
    sys.path[:0]=[str(root/'scripts'),str(root),str(root/'XPolicyLab'),str(REPO/'robotwin_hil/overlay/scripts')]
    import eval_fixed100 as ev
    cfg=dict(task_name=task,task_config='demo_clean',
             policy_name='Pi_05' if task==CUP else 'Pi_05_RobotTwin',
             protocol='ws',host=os.environ.get('ORACLE_POLICY_HOST','127.0.0.1'),
             port=int(os.environ.get('ORACLE_POLICY_PORT','19330')))
    args,_=ev.load_task_args(cfg)
    args.update(eval_mode=True,eval_video_log=False,save_data=False,render_freq=0,eval_instruction='seen')
    return ev,cfg,args
def progress(stage):
    groups={}
    for task in TASKS:
        for mode in MODES:
            folder=OUT/task/'records'/mode
            groups[f'{task}/{mode}']=dict(valid=len(list(folder.glob('*.json'))),directory=str(folder))
    write(CTL/'q_progress.json',dict(updated=datetime.now().astimezone().isoformat(),stage=stage,groups=groups,valid=sum(x['valid'] for x in groups.values())))
