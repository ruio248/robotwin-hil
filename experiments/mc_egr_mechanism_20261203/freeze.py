"""Verify raw artifacts, remap their locations on JG, and freeze training inputs."""
import json
import platform
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .common import ASSET, BASE, CACHE, D100, GRID, OLD, Q_SHA, REPORT, ROOT, SEEDS, SOURCE, STEPS, data, mirror, save, sha
from experiments.active_enhanced_sampling_20261203.geometry_data import load_geometry_rows
from experiments.active_enhanced_sampling_20261203.supervision_data import load_supervision_rows
from experiments.active_enhanced_sampling_20261203.geometry import training_distance_margin
from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ

def verify(path, expected):
    assert sha(path) == expected, f'Content differs: {path}'
    return str(path)

def checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)

def run():
    torch.set_num_threads(4)
    a = data(OLD / 'ASSET_MANIFEST.json')
    c = data(OLD / 'phase3/cache/manifest.json')
    lock = data(OLD / 'phase5/training/mc_egr_2042.json')['source_hashes']
    assert sha(OLD/'ASSET_MANIFEST.json') == c['source_asset_manifest_sha256'] == lock['asset_manifest']
    assert sha(OLD/'phase3/cache/manifest.json') == lock['cache_manifest']
    shoes = a['shoes']
    q = D100/'runs/mc/100/2042/q_5000.pt'
    shoes['selected_mc_q'] = verify(q, Q_SHA)
    assert Q_SHA == shoes['selected_mc_q_sha256']
    d = D100/'models/d.pt'
    shoes['frozen_d'] = verify(d, shoes['frozen_d_sha256'])
    norm = checkpoint(q)['normalization']
    dn = checkpoint(d)['normalization']
    assert all(torch.equal(torch.as_tensor(norm[k]), torch.as_tensor(dn[k])) for k in norm)
    split = data(D100/'split.json')
    train = set(split['train'] + data(D100/'extra_train.json'))
    val = set(split['validation'])
    assert len(train) == 90 and len(val) == 10 and not train & val
    for seed, row in shoes['d100_source'].items():
        row['path'] = verify(D100/'data'/f'{seed}_sft.npz', row['sha256'])
        assert int(seed) in (train if row['split']=='train' else val)
    expert = a['expert']
    expert['manifest'] = verify(mirror(expert['manifest']),expert['manifest_sha256'])
    for key, row in expert['records'].items():
        row['path'] = verify(mirror(row['path']), row['sha256'])
        cached = c['episodes'][key]
        cached['source'] = row['path']
        cached['cache'] = verify(OLD/'phase3/cache'/Path(cached['cache']).name, cached['cache_sha256'])
    oracle = a['oracle']
    oracle['anchor_plan'] = verify(mirror(oracle['anchor_plan']), oracle['anchor_plan_sha256'])
    for row in oracle['anchors'].values():
        row['pool'] = verify(mirror(row['pool']), row['pool_sha256'])
    save(ASSET,a)
    c.update(source_asset_manifest=str(ASSET), source_asset_manifest_sha256=sha(ASSET))
    save(CACHE,c)
    geometry = {}
    rows_by_split = {}
    fixed_batches = {}
    for split_name, count, exp_count in [('train',3861,1117),('validation',409,436)]:
        supervised = load_supervision_rows(ASSET,split_name,device='cuda')
        geom = load_geometry_rows(ASSET,CACHE,split_name)
        assert len(supervised['actions']) == count and len(geom['actions']) == exp_count
        assert len(set(geom['episode_ids'])) == (50 if split_name=='train' else 20)
        geometry[split_name] = geom
        archive = ROOT / f'{split_name}_tensors.npz'
        arrays = {f'mc_{k}':v for k,v in supervised.items()}
        arrays.update({f'geo_{k}':v for k,v in geom.items()})
        tmp = archive.with_suffix('.tmp.npz')
        np.savez(tmp,**arrays)
        tmp.replace(archive)
        rows_by_split[split_name] = dict(mc_chunks=count, expert_observations=exp_count,
            mc_episodes=len(set(supervised['episode_ids'])), expert_episodes=len(set(geom['episode_ids'])),
            mc_target_sha256=__import__('hashlib').sha256(supervised['mc_return'].tobytes()).hexdigest(),
            tensor_file_sha256=sha(archive))
        rng=np.random.default_rng(20261203)
        fixed_batches[split_name]=dict(executed=rng.integers(count,size=256).tolist(),
                                      geometry=rng.integers(exp_count,size=32).tolist())
    recomputed_margin=training_distance_margin([geometry['train']['distances']])
    margin=float(c['delta'])
    # NumPy versions differ in whether quantile interpolation preserves float32.
    assert abs(recomputed_margin-margin) <= np.spacing(np.float32(margin)), (recomputed_margin, margin)
    actor_spec=data(SOURCE/'stage_report/expert_support/offline_q_oracle_benchmark/CONFIG.json')['sft_checkpoint']
    actor=Path('/ssd_data/resample_oracle_server_20261130/checkpoint')
    actor_hashes={row['path']: (sha(actor/row['path']) == row['sha256'] if (actor/row['path']).is_file() else False) for row in actor_spec['files']}
    registry=[]
    for model_kind, seed, paths in (
        [('historical',2042,[q])]
        + [('matched_mc',s,[D100/f'runs/mc/100/{s}/q_{step}.pt' for step in STEPS]) for s in SEEDS]
        + [('historical_negative',s,[mirror(Path(data(OLD/f'phase5/training/mc_egr_{s}.json')['checkpoint']).with_name(f'checkpoint_{step}.pt')) for step in STEPS]) for s in SEEDS]):
        for path in paths:
            ck=checkpoint(path)
            assert ck['step'] in STEPS and ck['seed']==seed
            assert all(np.array_equal(ck['normalization'][k],norm[k]) for k in norm)
            if model_kind=='historical_negative':
                assert ck['kind']=='mc_egr' and ck['lambda_geometry']==.1 and ck['delta']==margin and ck['source_hashes']==lock
                if ck['step']==10000: verify(path,data(OLD/f'phase5/training/mc_egr_{seed}.json')['checkpoint_sha256'])
            else:
                assert ck['method']=='mc' and set(ck['train_ids'])==train and set(ck['validation_ids'])==val
                if ck['step']==10000:
                    reference=next(r for r in data(OLD/'MC_MATCHED_CONTROL_AUDIT.json')['checkpoints'] if r['seed']==seed)
                    verify(path,reference['checkpoint_sha256'])
            registry.append(dict(kind=model_kind,seed=seed,step=ck['step'],path=str(path),sha256=sha(path)))
    # Use the archived loader, including its checks on every continuation and discounted return.
    sys.path.insert(0,str(SOURCE/'stage_report/expert_support/offline_q_oracle_benchmark/scripts'))
    import evaluate_oracle as evaluator
    evaluator.ORACLE = Path(oracle['anchor_plan']).parent
    anchor_files=[]
    for anchor in data(oracle['anchor_plan'])['anchors']:
        item=evaluator.load_anchor(anchor)
        assert item['returns'].shape==item['failures'].shape==(32,8)
        output=ROOT/'oracle'/f"{anchor['scene_seed']}.npz"
        output.parent.mkdir(exist_ok=True)
        np.savez(output, **{k:item[k] for k in ('features','state','time','chunks','returns','failures')})
        anchor_files.append(dict(**anchor,file=str(output),sha256=sha(output)))
    assert Counter(x['split'] for x in anchor_files)=={'development':8,'final':4}
    save(REPORT/'ORACLE_INPUTS.json',anchor_files)
    save(REPORT/'HISTORICAL_CHECKPOINTS.json',registry)
    save(REPORT/'CONFIG_MANIFEST.json',dict(base_commit=BASE, archive_asset_sha=lock['asset_manifest'],
        archive_cache_sha=lock['cache_manifest'], mapped_asset_sha=sha(ASSET),mapped_cache_sha=sha(CACHE),
        phase1_and_2_grid=GRID,seeds=SEEDS,steps=STEPS,primary_step=10000,episode_counts=rows_by_split,
        fixed_diagnostic_batches=fixed_batches,delta=margin,recomputed_margin=recomputed_margin,gamma=.9,horizon=10,stride=10,K=32,
        supervised_batch=256,expert_batch=32,actor_root=str(actor),actor_files_verified=sum(actor_hashes.values()), actor_mismatches=[k for k,v in actor_hashes.items() if not v],
        lr=.0001,weight_decay=.0001,clip_norm=1.,optimizer='AdamW',new_training_interactions=0,
        geometry_sign='positive encourages larger raw failure-return Q farther from expert; negative reverses this sign',
        phase6_lock=next(r for r in registry if r['kind']=='historical_negative' and r['seed']==2042 and r['step']==10000),
        validated_continuations=3072,python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),node=platform.node(),free_bytes_at_start=shutil.disk_usage(ROOT).free))
    print('Phase 0 frozen: 100 D100 episodes, 70 expert episodes, 384 Oracle candidates, 3072 continuations.',flush=True)

if __name__=='__main__':
    run()
