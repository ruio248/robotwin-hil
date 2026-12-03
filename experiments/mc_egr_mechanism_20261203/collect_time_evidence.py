"""Read original expert HDF5, training parquet and 20 held-out frame files on the archive host."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

def read(raw_root, support):
    table = pq.read_table(support/'train_source/data').to_pydict()
    ids = np.asarray(table['episode_index'])
    result = {}
    cached = support.parent/'matched_sft_k32/place_dual_shoes'
    for path in sorted((raw_root/'data').glob('*.hdf5')):
        idx = int(path.stem.split('_')[-1])
        take = ids == idx
        subset = {k:np.asarray(v)[take] for k,v in table.items() if k in ('action','observation.state','timestamp','frame_index')}
        with h5py.File(path) as src:
            keys = ('left_arm_joint_states','left_ee_joint_states','right_arm_joint_states','right_ee_joint_states')
            a,s = [np.concatenate([src[group+'/'+k][:] for k in keys],axis=1) for group in ('action','state')]
            assert np.array_equal(a[:-1],s[1:]) and np.array_equal(a,subset['action']) and np.array_equal(s,subset['observation.state'])
            assert all(len(src['vision/'+cam+'/colors']) == len(s) for cam in src['vision'])
            all_keys=[]; src.visit(all_keys.append)
            meta=dict(raw_header_frequency=int(src['additional_info/frequency'][()]), raw_timestamp_keys=[k for k in all_keys if 'time' in k.lower()], cameras=list(src['vision']), verified_next_row=True)
        result[path.stem] = inspect(subset,cached/'train/episodes'/f'{path.stem}.npz',meta)
    for path in sorted((support/'test20_frames').glob('scene_*/frames.parquet')):
        name='test_seed_'+path.parent.name.split('_')[-1]
        result[name]=inspect(pq.read_table(path).to_pydict(),cached/'test/episodes'/f'{path.parent.name}.npz',{})
    assert len(result)==70
    return result

def inspect(table, cache, meta):
    action=np.asarray(table['action'],dtype=np.float32)
    state=np.asarray(table['observation.state'],dtype=np.float32)
    frames=np.asarray(table['frame_index'])
    assert np.array_equal(frames,np.arange(len(frames)))
    with np.load(cache) as z:
        idx=z['frame_index'].astype(int)
        positions=np.minimum(idx[:,None]+np.arange(10),len(action)-1)
        assert np.array_equal(state[idx],z['state'])
        valid=positions[:,-1]==idx+9
        assert np.array_equal(action[positions[valid]],z['expert_chunks'][valid])
        err=np.abs(action[positions]-z['expert_chunks'])
        return dict(**meta,frames=len(frames),queries=len(idx),full_windows=int(valid.sum()),partial_windows=int((~valid).sum()),max_error_including_tail=float(err.max()),nominal_timestamp_median=float(np.median(np.diff(table['timestamp']))),grip_changes=[int((np.diff(action[:,k])!=0).sum()) for k in (6,13)],grip_intermediate=[int(((action[:,k]>0.001)&(action[:,k]<.999)).sum()) for k in (6,13)])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw', type=Path); p.add_argument('support', type=Path)
    args=p.parse_args()
    print(json.dumps(read(args.raw,args.support)))
