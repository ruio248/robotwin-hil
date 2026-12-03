"""Entry point for the archived fixed-noise policy adapter, with saved Ubuntu inputs."""
import json
import os
from pathlib import Path
import numpy as np
import yaml
from XPolicyLab.policy.Pi_05_RobotTwin.model import Model
from XPolicyLab.utils.process_data import pack_robot_state

root=Path(os.environ['SHOES_EGR_ROOT']); dest=root/'parity'
assets=Path('/ssd_data/resample_oracle_server_20261130')
model=Model(yaml.safe_load((assets/'control/policy.yml').read_text()))
scene_path=next((root/'frozen').rglob('2026-12-03-shoes-mc-s10-closed-loop/scenes.json'))
scenes=json.loads(scene_path.read_text())['episodes']
out=[]
for row in scenes[:3]:
    seed=row['scene_seed']
    trace=next((root/'frozen').glob(f'**/max/batch_00/trace/episodes/*seed_{seed}/query_0000.npz'))
    pool=next((root/'frozen').rglob(f'scene_{seed}_query_000.npz'))
    with np.load(trace) as z, np.load(pool) as p:
        obs=dict(env_idx=0,instruction=row['instruction'],instructions=[row['instruction']],additional_info={'frequency':50},state={k[6:]:z[k] for k in z if k.startswith('state_')},vision={k[4:]:{'color':z[k]} for k in z if k.startswith('rgb_')})
        model.reset(); model.update_obs(obs)
        blocks=[];noise=[]
        for i in range(0,32,4):
            got=model.get_fixed_candidates([seed,0,i,4,'sha256'])
            blocks.extend([np.stack([pack_robot_state({'state':t},'joint',model.robot_action_dim_info,source_type='obs') for t in chunk]) for chunk in got['actions']])
            noise.append(got['noise_sha256'])
        errors=np.asarray(blocks)-p['actions']
        out.append(dict(seed=seed,noise_match=noise==p['noise_sha256'].tolist(),max_abs=float(np.abs(errors).max()),rms=float(np.sqrt(np.mean(errors**2)))))
    (dest/'actor_current.json').write_text(json.dumps(out))
