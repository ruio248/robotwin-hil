from run_online20 import *
def start_server(task: str, spec: dict, output: Path):
    port = spec['port']
    if port_open(port):
        if task == 'place_empty_cup':
            # The matching SFT server is already running for paired-data resampling.
            return None
        raise RuntimeError(f'Policy port {port} is already in use')
    if task == 'place_empty_cup':
        server_script = REPO / 'outputs/place_empty_cup_3epoch_20261122/control/run_eval_local.py'
        dagger = Path('/hdd/h10_dagger_lora_5050_68_ubuntu_20261115/runtime')
        command = ['/hdd/Openpi-PACE-eval-20261022/.venv/bin/python', '-u', str(server_script),
                   '--root', str(REPO / 'outputs/place_empty_cup_3epoch_20261122'),
                   '--dagger-root', str(dagger), '--task', task, '--mode', 'full',
                   '--port', str(port), '--serve-only', '--checkpoint', str(spec['checkpoint'])]
        env = dict(os.environ)
        env['PYTHONPATH'] = ':'.join([
            '/hdd/Openpi-PACE-eval-20261022/pace/src',
            '/hdd/Openpi-PACE-eval-20261022/packages/openpi-client/src',
            str(dagger / 'server_deps'), str(dagger / 'runtime_openpi/src'),
            str(EVAL), str(EVAL / 'XPolicyLab')])
        env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
        env['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.4'
        cwd = REPO
    else:
        config = output / 'policy.yml'
        config.write_text(
            f'policy_name: Pi_05_RobotTwin\ntask_name: {task}\naction_type: joint\n'
            f'env_cfg_type: aloha_agilex\ntrain_config_name: {spec["config"]}\n'
            f'repo_id: {spec["asset"]}\nmodel_path: {spec["checkpoint"]}\n'
            f'lora: false\nhost: 127.0.0.1\nport: {port}\nprotocol: ws\n')
        command = [str(OPENPI / '.venv/bin/python'), '-u', str(RUNTIME / 'XPolicyLab/setup_policy_server.py'),
                   '--config_path', str(config), '--host', '127.0.0.1', '--port', str(port)]
        env = dict(os.environ)
        env.update(PYTHONPATH=f'{RUNTIME}:{RUNTIME / "XPolicyLab"}:{REPO / "robotwin_hil/compat/XPolicyLab/policy/Pi_05_RobotTwin/openpi/src"}:{OPENPI / "src"}',
                   CUDA_VISIBLE_DEVICES='0', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                   XLA_PYTHON_CLIENT_MEM_FRACTION='0.65', PYTHONUNBUFFERED='1', MUJOCO_GL='egl',
                   ROBOTWIN_ROOT=str(RUNTIME))
        cwd = RUNTIME
    if os.environ.get('SUPPORT_FIXED_FLOW') == '1':
        policy_name = 'Pi_05' if task == 'place_empty_cup' else 'Pi_05_RobotTwin'
        command[2:2] = [str(Path(__file__).with_name('serve_fixed_noise.py')), policy_name]
    with (output / 'server.log').open('w') as stream:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f'Policy server exited {proc.returncode}; see {output / "server.log"}')
        if port_open(port):
            return proc
        time.sleep(1)
    raise TimeoutError(f'Policy server did not bind port {port}')
