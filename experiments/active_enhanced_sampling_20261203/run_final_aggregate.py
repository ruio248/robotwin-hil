"""Wait for Phase 7 and build the audited shoes Oracle aggregate."""

import argparse
import json
import time
from pathlib import Path

from .aggregate_oracle import run as aggregate
from .render_tables import run as render_tables
from .render_figures import run as render_figures
from .checkpoint_manifest import run as checkpoint_manifest
from .resource_manifest import run as resource_manifest


def wait_for_phase7(pid):
    while True:
        proc = Path(f'/proc/{pid}')
        if not proc.exists():
            return
        try:
            status = (proc / 'stat').read_text().split()[2]
            command = (proc / 'cmdline').read_bytes()
        except FileNotFoundError:
            return
        if status == 'Z' or b'run_dual_phase7' not in command:
            return
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase7-pid', type=int, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    wait_for_phase7(args.phase7_pid)
    completion = json.loads((args.report / 'phase7/PHASE7_COMPLETE.json').read_text())
    if completion['status'] != 'complete_phase7_dual_head_and_full':
        raise ValueError('Phase 7 completion gate is invalid')
    aggregate(args)
    render_tables(args)
    render_figures(args)
    checkpoint_manifest(args)
    resource_manifest(args)
