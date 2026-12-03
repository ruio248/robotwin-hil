"""Pinned paths and environment for the JG-only Shoes evaluation."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/ssd_data/mc_egr_closed_loop_20261204')
SOURCE = Path(__file__).resolve().parents[2]
REPORT = SOURCE / 'stage_report/expert_support/2026-12-04-mc-egr-closed-loop'
PRIOR = Path('/ssd_data/mc_egr_mechanism_20261203')
ACTOR = Path('/ssd_data/resample_oracle_server_20261130')
SIM_HOME = Path.home() / 'robotwin_hil/conda'
SIM = SIM_HOME / 'bin/python'
ACTOR_PY = Path.home() / 'openpi-rtc-sync/.venv/bin/python'
TORCH_PY = Path.home() / 'train_critic/.venv/bin/python3'
RUNTIME = PRIOR / 'parity/runtime'
ENCODER = PRIOR / 'parity/resnet18-f37072fd.pth'
DISC = Path('/ssd_data/resample_offline_q_20261130/models/d.pt')
EGR_SHA = '5d9ff51e2b50ab00190d28c66b656d32917b77004a8c08f1c0664f8ca0ee145c'
SCENE_SHA = '80969d548148d8aed9e1fbc781d959da33f5612d61a9ab8473c1aae75d826fba'
MODES = ('native', 'random', 'max', 'min', 'top4', 'top8')
SMOKE_SEEDS = (720000, 720001, 720002)
VIDEO_SEEDS = (620000, 620001, 620002)
PORT = 19649

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def sim_env():
    oidn = SIM_HOME / 'lib/python3.10/site-packages/sapien/oidn_library'
    return dict(os.environ, ROBOTWIN_ROOT=str(RUNTIME), PYTHONNOUSERSITE='1',
        PYTHONPATH=':'.join(map(str, [SOURCE, Path.home()/'robotwin_hil/RoboTwin/envs/curobo/src', ACTOR, ACTOR/'XPolicyLab'])),
        PATH=str(SIM_HOME/'bin')+':'+os.environ['PATH'],
        LD_LIBRARY_PATH=f'{oidn}:{SIM_HOME}/lib:/usr/local/cuda-12.8/lib64',
        VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json', CUDA_HOME='/usr/local/cuda-12.8')

def load_sim(denoiser):
    import sys
    import sapien
    # Only this worker sees the JG-local denoiser. Keep the official RT shader, 32 spp,
    # path depth, lighting, cameras and data transforms from the frozen runtime.
    if denoiser != 'oidn':
        original = sapien.render.set_ray_tracing_denoiser
        def local_backend(name):
            assert name == 'oidn'
            return original(denoiser)
        sapien.render.set_ray_tracing_denoiser = local_backend
    os.chdir(RUNTIME)
    sys.path[:0] = list(map(str,[RUNTIME/'scripts', RUNTIME, RUNTIME/'description/utils']))
    import eval_fixed100 as ev
    return ev

def scene_config(ev):
    cfg,_ = ev.load_task_args(dict(task_name='place_dual_shoes',task_config='demo_clean',policy_name='Pi_05_RobotTwin'))
    cfg.update(eval_mode=True,eval_video_log=False,save_data=False,render_freq=0)
    return cfg
