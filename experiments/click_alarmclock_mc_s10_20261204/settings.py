"""Host-specific assets and preregistered click_alarmclock protocol."""
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

TASK = 'click_alarmclock'
JG = socket.gethostname().lower() == 'jg'
ROOT = Path('/ssd_data' if JG else '/hdd') / 'click_alarmclock_mc_s10_20261204'
HERE = Path(__file__).resolve().parent
DEPS = ROOT / 'deps'
sys.path.insert(0, str(DEPS))
STAGE = Path('/var/tmp/ruihao-click-mcq-s10-20261204')
AUDIT = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
RUNTIME = STAGE/'runtime' if JG else Path('/hdd/h10_dagger_lora_5050_68_ubuntu_20261115/runtime/eval_runtime')
ACTOR = Path('/ssd_data/resample_oracle_server_20261130' if JG else '/hdd/robotwin-hil-enhanced-sampling/outputs/robotwin_hil_runtime/RoboTwin')
CK = STAGE/'checkpoint' if JG else Path('/hdd/official_nine_task_pi05_sft_5000_20261101/checkpoints/click_alarmclock/4999')
CONFIG = 'pi05_click_alarmclock_official50_h50_state_5000_20261101'
ASSET = 'click_alarmclock_official50_v30_20261101'
SIMHOME = Path.home()/'robotwin_hil/conda' if JG else Path('/hdd/miniconda3/envs/robotwin_hil')
SIM = SIMHOME/'bin/python'
ACTOR_PKG = Path('/hdd/robotwin-hil/RoboTwin/XPolicyLab/policy/Pi_05_RobotTwin/openpi')
ACTOR_PY = Path.home()/'openpi-rtc-sync/.venv/bin/python' if JG else ACTOR_PKG/'.venv/bin/python'
SRC = STAGE/'stage/openpi_src' if JG else AUDIT/'robotwin_hil/compat/XPolicyLab/policy/Pi_05_RobotTwin/openpi/src'
ENC = Path('/ssd_data/mc_egr_mechanism_20261203/parity/resnet18-f37072fd.pth') if JG else Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
BACKEND = 'optix' if JG else 'oidn'
PORT = 19673
MODES = ('native','random','max','min')
START = {'development':730000,'formal':740000}
QFILE = ROOT/'weights/mc/100/2042/q_5000.pt'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    os.replace(tmp, path)

def assets():
    files = [(CK/'params/manifest.ocdbt','cd077fc91faf138452db93627982e1534e5d20ffc50893fa7122538720dae828'),
             (CK/'assets'/ASSET/'norm_stats.json','693767f8dce0d99c15e06e8d3e13778dffc0c00fcbfe73aab3fe4c41474e17b0'),
             (ENC,'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'),
             (DEPS/'train_offline_q.py','37e236684918e0a4ddcff644f390bab6f0453c355bea89bab6cb22c05b0fe5ea'),
             (DEPS/'serve_fixed_noise.py','2cbbdd443562d94a8b75cc762e1d7bfad14817b8c71be1e8942271e1e3282a1f'),
             (DEPS/'encode_matched_pairs_r3m.py','88640c0722a4ce4377ada1dfbb2768a3efca360e5e3025f29746cbf6c563eefa')]
    for path, value in files:
        if sha(path) != value:
            raise ValueError(f'asset mismatch {path}')
    return {str(p):v for p,v in files}

def sim_env():
    paths = [RUNTIME, ACTOR, ACTOR/'XPolicyLab']
    env = dict(os.environ, MUJOCO_GL='egl', CUDA_VISIBLE_DEVICES='0', PYTHONNOUSERSITE='1',
               ROBOTWIN_ROOT=str(RUNTIME), XLA_PYTHON_CLIENT_PREALLOCATE='false')
    if JG:
        paths.insert(0,Path.home()/'robotwin_hil/RoboTwin/envs/curobo/src')
        env.update(PATH=f'{SIMHOME}/bin:'+env['PATH'],
                   LD_LIBRARY_PATH=f'{SIMHOME}/lib/python3.10/site-packages/sapien/oidn_library:{SIMHOME}/lib:/usr/local/cuda-12.8/lib64',
                   VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json', CUDA_HOME='/usr/local/cuda-12.8')
    env['PYTHONPATH'] = os.pathsep.join(map(str,paths))
    return env

def sim():
    if JG:
        import sapien
        original = sapien.render.set_ray_tracing_denoiser
        def denoise(name):
            return original(BACKEND if name=='oidn' else name)
        sapien.render.set_ray_tracing_denoiser = denoise
    os.chdir(RUNTIME)
    sys.path[:0] = list(map(str,[RUNTIME/'scripts', RUNTIME, RUNTIME/'description/utils']))
    import eval_fixed100 as ev
    return ev

def config(ev):
    cfg,_ = ev.load_task_args(dict(task_name=TASK,task_config='demo_clean',policy_name='Pi_05_RobotTwin'))
    cfg.update(eval_mode=True,eval_video_log=False,save_data=False,render_freq=0)
    return cfg
