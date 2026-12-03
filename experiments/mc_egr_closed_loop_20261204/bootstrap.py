"""Prepare an independent gate replay using the unchanged historical gate code and assets."""
import shutil
import subprocess
import sys
from settings import *

def bootstrap():
    for path in ('parity','logs','control'):
        (ROOT/path).mkdir(parents=True,exist_ok=True)
    for name,target in [('frozen',PRIOR/'frozen')]+[(f'parity/{x}',PRIOR/'parity'/x) for x in ('runtime','encode_matched_pairs_r3m.py','resnet18-f37072fd.pth')]:
        link=ROOT/name
        if not link.exists():link.symlink_to(target)
        assert link.resolve()==target.resolve()
    prior_output=SOURCE/'stage_report/expert_support/2026-12-03-mc-egr-mechanism/PHASE6_GATE.json'
    # The archived gate writes into its source tree. Use a private copy for that replay.
    replay=ROOT/'gate_source'
    shutil.copytree(PRIOR/'source',replay,dirs_exist_ok=True)
    with (ROOT/'logs/phase0.log').open('w') as f:
        subprocess.run([TORCH_PY,'-u','-m','experiments.mc_egr_mechanism_20261203.cross_machine'],
            cwd=replay,env=dict(os.environ,SHOES_EGR_ROOT=str(ROOT)),stdout=f,stderr=subprocess.STDOUT,check=True)
    gate=replay/prior_output.relative_to(SOURCE)
    write(ROOT/'control/cross_replay.json',read(gate))
    here=Path(__file__).parent
    for backend in ('oidn','optix','none'):
        def probe(seed,tag,log):
            with log.open('w') as f:
                p=subprocess.run([SIM,'-u',here/'render_check.py',backend,str(seed),tag],env=dict(sim_env(),OIDN_VERBOSE='2'),
                    stdout=f,stderr=subprocess.STDOUT,timeout=180)
            output=ROOT/'parity'/f'{backend}_{seed}_{tag}.json'
            return p.returncode==0 and output.is_file() and '[error]' not in log.read_text(errors='replace').lower()
        if not probe(620000,'check',ROOT/'logs'/f'probe_{backend}.log'):continue
        for seed,tag in ((620000,'repeat'),(620001,'check'),(620002,'check')):
            assert probe(seed,tag,ROOT/'logs'/f'probe_{backend}_{seed}_{tag}.log')
        write(ROOT/'control/backend.json',dict(backend=backend,reason='first operational RT denoiser in predeclared order'))
        return
    raise RuntimeError('All renderer configurations failed')

if __name__=='__main__':bootstrap()
