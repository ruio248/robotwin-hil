"""Expose deterministic flow candidates keyed by (scene, query, candidate)."""
import hashlib
import importlib
import runpy
import sys

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as openpi_model

policy_name, entry = sys.argv[1:3]
sys.argv = [entry, *sys.argv[3:]]
adapter = importlib.import_module(f'XPolicyLab.policy.{policy_name}.model')

def fixed_candidates(self, request):
    seed, decision, first, count = map(int, request[:4])
    policy = self.policy
    shape = (policy._model.action_horizon, policy._model.action_dim)
    noise = np.stack([np.random.Generator(np.random.PCG64([20261127,seed,decision,i])).standard_normal(shape,dtype=np.float32)
                      for i in range(first,first+count)])
    raw = adapter.slice_stacked_obs(self.observation_window,0)
    obs = policy._input_transform(jax.tree.map(lambda x:x,raw))
    batch = jax.tree.map(lambda x:jnp.broadcast_to(jnp.asarray(x),(count,*np.shape(x))),obs)
    actions = policy._sample_actions(jax.random.key(0),openpi_model.Observation.from_dict(batch),
                                    noise=jnp.asarray(noise),**policy._sample_kwargs)
    result=[]
    for a in np.asarray(actions):
        physical=policy._output_transform(dict(state=np.asarray(obs['state']),actions=a))['actions']
        result.append(adapter.unpack_robot_state(physical,self.action_type,self.robot_action_dim_info,source_type='obs'))
    if request[4:] == ["sha256"]:
        return dict(actions=result, noise_shape=list(noise.shape[1:]), noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest())
    return result

def set_native_seed(self, value):
    self.policy._rng=jax.random.key(int(value))
    return int(value)
adapter.Model.set_native_seed=set_native_seed
adapter.Model.get_fixed_candidates=fixed_candidates
runpy.run_path(entry,run_name='__main__')
