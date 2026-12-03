"""Use the historical per-decision evaluator with the prelocked geometric-risk critic."""
import hashlib
import numpy as np
from settings import CHECKPOINT, EGR_SHA, OLD_OUT, OLD_REPORT, checkpoint_state, read
import evaluate

def load_egr(historical_path):
    ck=checkpoint_state(historical_path)
    model=evaluate.Q(ck['normalization']).cuda().eval()
    model.load_state_dict(ck['model'])
    return model,EGR_SHA

def shared_initial_pool(seed,initial_hash,noise):
    scenes=read(OLD_REPORT/'scenes.json')['episodes']
    index=next(i for i,row in enumerate(scenes) if row['scene_seed']==seed)
    folder=OLD_OUT/'random'/f'batch_{index//10:02d}'
    with np.load(folder/'reached'/f'{seed}.npz') as obs:
        assert str(obs['initial_observation'])==initial_hash
    with np.load(folder/'pools'/f'scene_{seed}_query_000.npz') as pool:
        actions=pool['actions']
        assert actions.shape==(32,10,14) and np.isfinite(actions).all()
        assert str(pool['candidate_sha256'])==hashlib.sha256(actions.tobytes()).hexdigest()
        assert list(noise)==pool['noise_sha256'].tolist()
        return actions

if __name__=='__main__':
    evaluate.main(model_loader=load_egr,initial_pool=shared_initial_pool)
