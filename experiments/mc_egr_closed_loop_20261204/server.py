"""Bind the pinned, fixed-noise JG actor to the experiment's loopback port."""
import socket
from settings import *

def reachable():
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex(('127.0.0.1',PORT))==0

if __name__=='__main__':
    assert not reachable(), 'Experiment port already occupied'
    config=ROOT/'control/policy.yml'
    original=(ACTOR/'control/policy.yml').read_text()
    config.write_text(original.replace('0.0.0.0','127.0.0.1').replace('port: 19332',f'port: {PORT}'))
    env=dict(os.environ,PYTHONPATH=':'.join(map(str,[ACTOR,ACTOR/'XPolicyLab',ACTOR/'openpi_src'])),
        XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='.65',ROBOTWIN_ROOT=str(ACTOR),CUDA_VISIBLE_DEVICES='0')
    os.chdir(ACTOR)
    os.execve(str(ACTOR_PY),[str(ACTOR_PY),'-u',str(ACTOR/'control/serve_fixed_noise.py'),'Pi_05_RobotTwin',
        str(ACTOR/'XPolicyLab/setup_policy_server.py'),'--config_path',str(config)],env)
