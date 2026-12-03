"""Capture true JG observations for gate and local repeatability checks."""
import argparse
import numpy as np
from settings import PRIOR, ROOT, REPORT, load_sim, read, scene_config, write
from pathlib import Path

def capture(backend, seed, tag):
    ev=load_sim(backend)
    row=next(r for r in read(REPORT/'SCENE_MANIFEST.json')['episodes'] if r['scene_seed']==seed)
    env=ev.class_decorator('place_dual_shoes')
    try:
        env.setup_demo(now_ep_num=seed-620000,seed=seed,is_test=True,**scene_config(ev))
        obs=ev.robotwin_obs_to_xpolicylab(env.get_obs(),task_env=env,instruction=row['instruction'],frequency=50)
        keys=('cam_head','cam_left_wrist','cam_right_wrist')
        cams=[obs['vision'][key]['color'] for key in keys]
        assert int(env.step_lim)==600 and env.shoe_id==row['shoe_id']
        ref=next((PRIOR/'frozen').glob(f'**/max/batch_00/trace/episodes/*seed_{seed}/query_0000.npz'))
        with np.load(ref) as z:
            diff=np.concatenate([(c.astype(float)-z['rgb_'+k]).ravel() for c,k in zip(cams,keys)])
            state_error=max(float(abs(z[k]-obs['state'][k[6:]]).max()) for k in z if k.startswith('state_'))
        for c in cams:
            assert c.dtype==np.uint8 and c.std()>8 and c.shape[-1]==3
        out=ROOT/'parity'/f'{backend}_{seed}_{tag}'
        np.savez_compressed(out.with_suffix('.npz'),**dict(zip(keys,cams)),**obs['state'])
        write(out.with_suffix('.json'),dict(seed=seed,backend=backend,shoe_id=int(env.shoe_id),limit=int(env.step_lim),
            rgb_max_abs=float(np.abs(diff).max()),rgb_mean_abs=float(np.abs(diff).mean()),state_max_abs=state_error,
            camera_mean=[float(c.mean()) for c in cams],camera_std=[float(c.std()) for c in cams]))
    finally:
        ev.safe_close_env(env,clear_cache=True)

if __name__=='__main__':
    import sys
    capture(sys.argv[1],int(sys.argv[2]),sys.argv[3])
