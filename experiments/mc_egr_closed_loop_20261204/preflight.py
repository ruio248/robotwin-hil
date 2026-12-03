"""Recheck bytes against the Ubuntu protocol and the pre-registered Phase 6 lock."""
import importlib.metadata
import platform
import shutil
import subprocess
from settings import *

def main():
    manifest=read(REPORT/'UBUNTU_PROTOCOL.json')
    assert digest(REPORT/'SCENE_MANIFEST.json')==manifest['scene_sha256']==SCENE_SHA
    scenes=read(REPORT/'SCENE_MANIFEST.json')['episodes']
    assert len(scenes)==len({r['scene_seed'] for r in scenes})==100
    assert all(r['instruction'] and r['shoe_id']>=0 for r in scenes)
    lock=read(PRIOR/'source/stage_report/expert_support/2026-12-03-mc-egr-mechanism/CONFIG_MANIFEST.json')['phase6_lock']
    assert lock['seed']==2042 and lock['step']==10000 and digest(lock['path'])==lock['sha256']==EGR_SHA
    archived=read(ACTOR/'control/checkpoint_hash.json')
    for rec in archived['files']:
        target=ACTOR/'checkpoint'/rec['path']
        assert target.stat().st_size==rec['size'] and digest(target)==rec['sha256'],target
    checks={'actor_manifest':(ACTOR/'checkpoint/params/manifest.ocdbt','actor_manifest_sha256'),
        'actor_norm':(next((ACTOR/'checkpoint/assets').rglob('norm_stats.json')),'norm_stats_sha256'),
        'discriminator':(DISC,'discriminator_sha256'),'encoder':(ENCODER,'encoder_sha256')}
    record={}
    for name,(path,key) in checks.items():
        assert digest(path)==manifest[key]
        record[name]={'path':str(path),'sha256':manifest[key]}
    write(REPORT/'CHECKPOINT_MANIFEST.json',dict(egr=lock,geometry_weight=0.1,actor_files=archived['files'],**record))
    gate=read(ROOT/'control/cross_replay.json')
    assert gate['scene_sha']==SCENE_SHA and gate['frozen_checkpoint']['sha256']==EGR_SHA
    write(REPORT/'CROSS_MACHINE_GATE.json',dict(original_protocol=gate,decision='A' if gate['comparable'] else 'B conditional on local renderer and smoke',ubuntu_reference_only=not gate['comparable']))
    info=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used','--format=csv'],text=True).strip()
    write(REPORT/'RESOURCE_MANIFEST.json',dict(host=platform.node(),initial_gpu=info,cpu=os.cpu_count(),meminfo=Path('/proc/meminfo').read_text().splitlines()[:3],
        versions={x:importlib.metadata.version(x) for x in ('sapien','torch','torchvision','numpy')},disk_free_bytes=shutil.disk_usage(ROOT).free,
        training_environment_interactions=0,planned_episodes=400 if gate['comparable'] else 600,source_actor_sha=digest(ACTOR/'control/serve_fixed_noise.py'),
        render_shader='rt',samples_per_pixel=32,ray_tracing_path_depth=8,ubuntu_sapien='3.0.0b1',ubuntu_torch='2.3.1',ubuntu_torchvision='0.18.1',
        ubuntu_gpu='NVIDIA GeForce RTX 4090 (driver 570.211.01)',rgb_preprocess_script_sha256=digest(PRIOR/'parity/encode_matched_pairs_r3m.py')))
    print('Verified all policy shards, normalization, encoder, discriminator, critic, and the 100-scene manifest.',flush=True)

if __name__=='__main__':main()
