"""Initialize an official scene on JG and compare its cameras and state at decision zero."""
import json
import os
import sys
from pathlib import Path
import numpy as np

root=Path(os.environ['SHOES_EGR_ROOT'])
runtime=root/'parity/runtime'
# Resolve Ubuntu-authored absolute asset locations in the isolated JG copy.
# Replace rather than edit in place; rsync may have hard-linked shared meshes.
for config_path in (runtime/'assets/embodiments/aloha-agilex').glob('curobo_*.yml'):
    original=config_path.read_text()
    mapped=original.replace('/hdd/robotwin-hil-enhanced-sampling/RoboTwin/assets/',str(runtime/'assets')+'/')
    if mapped!=original:
        tmp=config_path.with_suffix('.mapped.tmp')
        tmp.write_text(mapped)
        tmp.replace(config_path)
os.chdir(runtime)
sys.path[:0]=[str(runtime/'scripts'),str(runtime),str(runtime/'description/utils')]
import eval_fixed100 as ev
seed=int(sys.argv[1]); idx=seed-620000
scenes=json.loads(next((root/'frozen').rglob('2026-12-03-shoes-mc-s10-closed-loop/scenes.json')).read_text())['episodes']
row=scenes[idx]; assert row['scene_seed']==seed
config,_=ev.load_task_args(dict(task_name='place_dual_shoes',task_config='demo_clean',policy_name='Pi_05_RobotTwin'))
config.update(eval_mode=True,eval_video_log=False,save_data=False,render_freq=0)
env=ev.class_decorator('place_dual_shoes')
env.setup_demo(now_ep_num=idx,seed=seed,is_test=True,**config)
obs=ev.robotwin_obs_to_xpolicylab(env.get_obs(),task_env=env,instruction=row['instruction'],frequency=50)
archive=next((root/'frozen').glob(f'**/max/batch_00/trace/episodes/*seed_{seed}/query_0000.npz'))
with np.load(archive) as z:
    diffs=np.concatenate([(z['rgb_'+k].astype(float)-obs['vision'][k]['color']).ravel() for k in ('cam_head','cam_left_wrist','cam_right_wrist')])
    errors=[np.abs(z[k]-obs['state'][k[6:]]).max() for k in z if k.startswith('state_')]
    result=dict(seed=seed,shoe_id=int(env.shoe_id),expected_shoe_id=row['shoe_id'],limit=int(env.step_lim),rgb_max_abs=float(abs(diffs).max()),rgb_mean_abs=float(abs(diffs).mean()),state_max_abs=float(max(errors)))
(root/'parity'/f'render_{seed}.json').write_text(json.dumps(result))
env.close_env()
