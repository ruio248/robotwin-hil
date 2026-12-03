"""Resolve index alignment separately from elapsed simulation time."""
import numpy as np
from .common import ASSET,D100,REPORT,ROOT,data,save,sha

def run():
    rows=data(REPORT/'EXPERT_SOURCE_ROWS.json')
    frozen=ROOT/'frozen'
    collector=next(frozen.glob('hdd/*collect*/runtime_robotwin/envs/_base_task.py'))
    writer=collector.parent/'utils/pkl2hdf5.py'
    runtime=next(frozen.glob('hdd/*ubuntu*/runtime/eval_runtime/envs/_base_task.py'))
    config=collector.parents[1]/'env_cfg/task_config/demo_clean_four_tasks_20261117.yml'
    for path, terms in [(collector,['1 / 250','control_idx % save_freq','self._take_picture()']),(config,['save_freq: 15']),(writer,['data=values[:-1]','data=values[1:]']),(runtime,['.TOPP(left_path','left_n_step = left_result','self.scene.step()','left_n_step = 50'])]:
        assert all(t in path.read_text() for t in terms),path
    assert len(rows)==70 and sum(r.get('verified_next_row',False) for r in rows.values())==50
    records=[]
    for key,row in data(ASSET)['expert']['records'].items():
        with np.load(row['path']) as z:
            assert not any(k in z for k in ('timestamps','physics_ticks','substep_counts'))
            expert=z['expert_chunks']; policy=z['policy_chunks']
            def movement(chunk):
                arm=np.delete(chunk,[6,13],axis=-1)
                return float(np.mean(np.linalg.norm(arm[...,-1,:]-arm[...,0,:],axis=-1)))
            records.append(dict(episode=key,split=row['split'],expert_displacement=movement(expert),candidate_displacement=movement(policy),
                max_time_proxy=float(1-z['frame_index'].min()/600),min_time_proxy=float(1-z['frame_index'].max()/600)))
    with np.load(next((D100/'data').glob('*_sft.npz'))) as z:
        rollout_fields=z.files
    save(REPORT/'TIME_ALIGNMENT.json',dict(reconstruction_available=False, status='physical_duration_unidentified',
        code={str(p):sha(p) for p in (collector,writer,runtime,config)}, rollouts_fields=rollout_fields,
        verified_train_raw_episodes=50,verified_test_parquet_episodes=20,
        full_expert_H10_windows=sum(r['full_windows'] for r in rows.values()),tail_windows=sum(r['partial_windows'] for r in rows.values()),
        raw_and_cache='RGB and robot state share sample i; the HDF5 action is the next sampled absolute joint/gripper state. Cached index i starts a ten-action window at i. Tail checks are recorded separately.',
        physics='Default simulation dt 1/250 s. Expert collector takes images at primitive boundaries and every 15 physics iterations within a primitive. HDF5 frequency copies save_freq. Rollout absolute qpos targets are TOPP planned with 1/250-s sampling; each target advances a path-dependent number of physics steps and may terminate early.',
        blocker='Per-candidate executed substep clocks are absent for the 32 unexecuted chunks. Nominal parquet timestamps and the policy observation frequency cannot identify a shared physical interval. Dense expert arm plans omit a synchronized joint, gripper and camera clock. Resampling them to 0.2 s would impose an unsupported target duration.',
        gripper='Both representations include left and right gripper aperture in indices 6 and 13. Intermediate values and switches occur in the source. A binary switch or linear command interpolation cannot be inferred from frame boundaries.',
        remaining_time='Expert proxy counts sampled frame indices against the 600-target SFT budget. It mixes units. Original proxy preserved in every arm.',
        observations=records))
    print('Expert row mapping verified; no defensible common clock for aligned training.',flush=True)

if __name__=='__main__':
    run()
