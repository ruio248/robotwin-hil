"""Freeze new scene seeds and official seen instructions from the instantiated shoe variant."""
import os
import random
import sys
from pathlib import Path

import numpy as np
from common import AUDIT, BENCH, EVAL, HISTORY, OUT, REPORT, TASK, assets, digest, read, write

def main():
    q, d, spec = assets()
    old = read(HISTORY / 'ASSET_MANIFEST.json')
    known = {
        'd100': list(map(int, old['shoes']['d100_source'])),
        'historical_online': read(BENCH / 'online/online_protocol.json')['scenes'],
        'oracle': list(map(int, old['oracle']['anchors'])),
        'expert': [int(key.split('_')[-1]) for key in old['expert']['records']],
    }
    os.chdir(EVAL)
    sys.path[:0] = list(map(str, (EVAL / 'scripts', EVAL, EVAL / 'XPolicyLab', AUDIT / 'robotwin_hil/overlay/scripts')))
    import eval_fixed100 as ev
    config = dict(task_name=TASK, task_config='demo_clean', policy_name='Pi_05_RobotTwin')
    settings, _ = ev.load_task_args(config)
    settings.update(eval_mode=True, eval_video_log=False, save_data=False, render_freq=0)
    rows = []
    new_setups = 0
    rejected = []
    for seed in range(620000, 621000):
        if len(rows) == 100:
            break
        assert all(seed not in ids for ids in known.values())
        rejection = OUT / 'setup_rejections' / f'{seed}.json'
        if rejection.exists():
            rejected.append(read(rejection))
            continue
        i = len(rows)
        cache = OUT / 'setup' / f'{seed}.json'
        if not cache.exists():
            # SAPIEN retains Vulkan renderer resources across task initializations.
            if new_setups == 6:
                os.execv(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve())])
            new_setups += 1
            env = ev.class_decorator(TASK)
            try:
                env.setup_demo(now_ep_num=i % 10, seed=seed, is_test=True, **settings)
                obs = env.get_obs()
                assert int(env.step_lim) == 600 and obs['observation']
                info = {'info': {'{A}': f'041_shoe/base{env.shoe_id}', '{B}': '007_shoe-box/base0'}}
                random.seed(seed)
                np.random.seed(seed)
                prompt = str(ev.build_instruction(settings, info, 'seen', 100))
                assert prompt and prompt != TASK and '{' not in prompt
                write(cache, dict(scene_seed=seed, shoe_id=int(env.shoe_id), instruction=prompt))
            except ev.UnStableError as exc:
                item = dict(scene_seed=seed, error=str(exc))
                write(rejection, item)
                rejected.append(item)
                continue
            finally:
                ev.safe_close_env(env, clear_cache=True)
        rows.append(read(cache))
    assert len(rows) == 100
    manifest = dict(task=TASK, task_config='demo_clean', instruction_type='seen',
                    expert_check=False, episodes=rows)
    write(REPORT / 'scenes.json', manifest)
    norm = spec['checkpoint'] / 'assets' / spec['asset'] / 'norm_stats.json'
    write(REPORT / 'protocol.json', dict(task=TASK, horizon=10, candidate_count=32,
          model='mc/D100/seed2042/step5000', checkpoint=str(q), q_sha256=digest(q),
          discriminator=str(d), discriminator_sha256=digest(d), gamma=.9,
          reward='sigmoid(frozen failure D at reached query state including terminal)',
          actor=str(spec['checkpoint']), actor_manifest_sha256=digest(spec['checkpoint'] / 'params/manifest.ocdbt'),
          encoder_sha256=digest(spec['encoder']), norm_stats_sha256=digest(norm),
          scene_sha256=digest(REPORT / 'scenes.json'), checked_disjoint_cohorts=known, setup_rejections=rejected,
          scene_rule='first 100 stable setups in increasing order from 620000, no policy or expert filtering, seen instruction generated for actual shoe ID',
          bootstrap=dict(unit='paired scene', seed=42, replicates=10000)))
    print('100 scene and instruction pairs frozen', flush=True)

if __name__ == '__main__':
    main()
