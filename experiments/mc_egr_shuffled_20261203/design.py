"""Frozen protocol, permutation generator, and checks before training."""
import hashlib
import platform
import shutil
import socket
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import rankdata
import torch

from experiments.mc_egr_mechanism_20261203.common import ROOT as ORIGINAL, REPORT as PRIOR, SEEDS, STEPS, SOURCE, data,save,sha
ROOT=Path('/ssd_data/mc_egr_shuffled_20261203')
REPORT=SOURCE/'stage_report/expert_support/2026-12-03-mc-egr-shuffled'
KINDS=('full','preserved')
DIRECTIONS=('negative','positive')
SHUFFLE_SEEDS={1042:202612031,2042:202612032,3042:202612033}
CONTROLS=('historical_5k','matched_mc','negative_0.1','positive_0.1')
METHODS=(*CONTROLS,*(f'{k}_{d}' for k in KINDS for d in DIRECTIONS))
PRIMARY=lambda method:5000 if method=='historical_5k' else 10000
def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def permutations(n,seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    full=np.stack([rng.permutation(33) for _ in range(n)]).astype(np.uint8)
    # A uniform 33-permutation restricted to the non-expert labels is a uniform 32-permutation.
    kept=np.zeros_like(full)
    kept[:,1:]=full[full!=0].reshape(n,32)
    return {'full':full,'preserved':kept}

def permfile(kind,seed):
    return REPORT/'permutations'/f'{kind}_{seed}.npy'

def audit_permutation(d,p,delta):
    assert d.shape==p.shape and np.all(np.sort(p,axis=1)==np.arange(33))
    v=np.take_along_axis(d,p,axis=1)
    assert np.array_equal(np.sort(d,axis=1),np.sort(v,axis=1))
    gaps=lambda x:(x[:,:,None]-x[:,None,:]).reshape(len(x),-1)
    a,b=gaps(d),gaps(v)
    assert np.array_equal(np.sort(a,axis=1),np.sort(b,axis=1))
    valid=(a>delta).sum(1)
    assert np.array_equal(valid,(b>delta).sum(1))
    ranks=[rankdata(x,axis=1) for x in (d,v)]
    x,y=[z-z.mean(axis=1,keepdims=True) for z in ranks]
    denom=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    mask=denom>0
    return dict(observations=len(d),valid_pairs=int(valid.sum()),per_observation_pair_counts_sha256=array_sha(valid),
        positive_gap_multiset_sha256=array_sha(np.sort(np.where(a>0,a,0.),axis=1)),
        shuffled_labels_sha256=array_sha(v),fraction_positions_changed=float(np.mean(p!=np.arange(33))),
        fraction_distance_values_changed=float(np.mean(d!=v)),expert_label_moved=int(np.sum(p[:,0]!=0)),
        expert_assigned_actual_zero=int(np.sum(v[:,0]==0)),mean_original_shuffled_rank_correlation=float(((x*y).sum(1)[mask]/denom[mask]).mean()))

def freeze():
    assert socket.gethostname()=='JG'
    expected={'CONFIG_MANIFEST':'8fcbc6ac7dd0e76d17ec0c2e7b40b36fbe100dbef1acc58f512db0b81a44f78c',
              'CHECKPOINT_MANIFEST':'030ece641696d296d71c79a534f34ef9f88866ceeacc1106046aab077234fb11',
              'ORACLE_INPUTS':'cc99d92f22809c46c968e68c4d05d4825286328199c5b29e1527f9b71764179a'}
    for key,s in expected.items():assert sha(PRIOR/(key+'.json'))==s
    c=data(PRIOR/'CONFIG_MANIFEST.json')
    assert (c['gamma'],c['horizon'],c['stride'],c['K'],c['supervised_batch'],c['expert_batch'],c['primary_step'])==(.9,10,10,32,256,32,10000)
    assert c['seeds']==list(SEEDS) and c['steps']==list(STEPS)
    split_hashes={}; ids={}
    for split,counts in [('train',(90,3861,50,1117)),('validation',(10,409,20,436))]:
        path=ORIGINAL/f'{split}_tensors.npz'
        assert sha(path)==c['episode_counts'][split]['tensor_file_sha256']
        with np.load(path) as z:
            me,mc,ge,go=counts
            assert len(np.unique(z['mc_episode_ids']))==me and len(z['mc_mc_return'])==mc
            assert len(np.unique(z['geo_episode_ids']))==ge and z['geo_actions'].shape==(go,33,10,14)
            assert z['mc_actions'].shape==(mc,10,14)
            assert array_sha(z['mc_mc_return'])==c['episode_counts'][split]['mc_target_sha256']
            assert (z['geo_distances'][:,0]==0).all()
            ids[split]=[set(z[k].tolist()) for k in ('mc_episode_ids','geo_episode_ids')]
            split_hashes[split]={k:array_sha(z[k]) for k in z.files}
            if split=='train': d=z['geo_distances']
    assert all(a.isdisjoint(b) for a,b in zip(ids['train'],ids['validation']))
    controls=[e for e in data(PRIOR/'CHECKPOINT_MANIFEST.json') if e['method'] in CONTROLS]
    assert len(controls)==37
    for row in controls:assert sha(row['path'])==row['sha256']
    labels=data(PRIOR/'ORACLE_INPUTS.json')
    assert Counter(a['split'] for a in labels)=={'development':8,'final':4}
    for a in labels:
        assert sha(a['file'])==a['sha256']
        with np.load(a['file']) as z: assert z['returns'].shape==z['failures'].shape==(32,8) and z['chunks'].shape==(32,10,14)
    perm={}
    for seed in SEEDS:
        for kind,p in permutations(len(d),SHUFFLE_SEEDS[seed]).items():
            path=permfile(kind,seed);path.parent.mkdir(exist_ok=True,parents=True)
            if path.is_file():assert np.array_equal(p,np.load(path))
            else:np.save(path,p)
            diag=audit_permutation(d,p,c['delta'])
            assert diag['fraction_distance_values_changed']>.8
            assert (p[:,0]==0).all() if kind=='preserved' else diag['expert_label_moved']>len(d)*.85
            perm[f'{kind}_{seed}']=dict(file=str(path.relative_to(REPORT)),sha256=sha(path),shuffle_seed=SHUFFLE_SEEDS[seed],directions=list(DIRECTIONS),**diag)
    assert len({r['sha256'] for r in perm.values()})==6
    manifest_path=REPORT/'SHUFFLE_MANIFEST.json'
    previous=data(manifest_path) if manifest_path.exists() else None
    manifest=dict(base='0dda451e75701e69d23410def0fa67a46b0ff6d5',prior_manifests=expected,
        split_array_sha256=split_hashes,permutations=perm,reference_tensor_counts=c['episode_counts'],margin=c['delta'],
        validation_labels='true unpermuted validation distances for every model',lambda_geometry=.1,training_steps=10000,
        training_grid=[dict(labels=k,direction=dr,seed=s,permutation_sha256=perm[f'{k}_{s}']['sha256']) for k in KINDS for dr in DIRECTIONS for s in SEEDS],
        fixed_batch_source_hash=expected['CONFIG_MANIFEST'],protocol_sha256=sha(REPORT/'PROTOCOL.md'),
        rng='independent NumPy PCG64. Same full draw restricted to nonzero labels defines candidate-only shuffle. Identical arrays for both signs; different shuffle seeds across training seeds.',
        cpu=platform.processor(),torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),free_bytes_at_lock=previous['free_bytes_at_lock'] if previous else shutil.disk_usage(ROOT).free)
    if previous is None:
        save(manifest_path,manifest)
    else:
        assert manifest==previous, 'frozen protocol or assets differ from the original lock'
    print('Locked 12 runs, six static permutation arrays, 37 archived checkpoint files and 3072 continuation labels.',flush=True)
