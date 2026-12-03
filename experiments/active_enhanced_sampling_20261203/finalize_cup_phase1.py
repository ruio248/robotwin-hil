"""Lock the four-arm paired cup closed-loop result after all audits finish."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .cup_metrics import paired_bootstrap_difference, summarize_success


MODES = ('native', 'random', 'max', 'min')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    phase1 = args.phase1
    summaries = {}
    reward_reports = {}
    for mode in MODES:
        summary_path = phase1 / f'{mode.upper()}_SUMMARY.json'
        reward_path = phase1 / f'{mode.upper()}_REWARD.json'
        summaries[mode] = json.loads(summary_path.read_text())
        reward_reports[mode] = json.loads(reward_path.read_text())
        summary = summaries[mode]
        reward = reward_reports[mode]
        if (summary['status'] != f'complete_{mode}_arm_only'
                or summary['episodes'] != 100 or reward['episodes'] != 100
                or summary['scene_manifest_sha256'] != reward['scene_manifest_sha256']
                or summary['total_queries'] != reward['total_queries']
                or summary['max_replay_query_joint_error'] > 1e-4):
            raise ValueError(f'Cup {mode} summary and reward audits do not align')
        if [row['scene_seed'] for row in summary['scene_results']] != [
                row['scene_seed'] for row in reward['scene_results']]:
            raise ValueError(f'Cup {mode} reward scene order differs from episode summary')
    scene_hashes = {summaries[mode]['scene_manifest_sha256'] for mode in MODES}
    d_hashes = {reward_reports[mode]['discriminator_sha256'] for mode in MODES}
    encoder_hashes = {reward_reports[mode]['encoder_sha256'] for mode in MODES}
    q_hashes = {summaries[mode]['checkpoint_sha256'] for mode in ('max', 'min')}
    if len(scene_hashes) != 1 or len(d_hashes) != 1 or len(encoder_hashes) != 1 or len(q_hashes) != 1:
        raise ValueError('Cup arms do not share the frozen scene, reward, and Q sources')
    cohorts = {mode: summaries[mode]['scene_results'] for mode in MODES}
    comparison = summarize_success(cohorts, seed=42, replicates=10000)
    reward_comparison = {}
    for mode in MODES:
        reward_comparison[mode] = dict(
            mean_cumulative=reward_reports[mode]['mean_episode_cumulative_reward'],
            mean_discounted_cumulative=reward_reports[mode]['mean_episode_discounted_cumulative_reward'],
            mean_per_query=reward_reports[mode]['mean_reward_per_query'],
            mean_cap_fraction=reward_reports[mode]['mean_cap_fraction'])
    def paired_reward(first, second, key):
        a = np.asarray([row[key] for row in reward_reports[first]['scene_results']], dtype=float)
        b = np.asarray([row[key] for row in reward_reports[second]['scene_results']], dtype=float)
        point, low, high = paired_bootstrap_difference(a, b, seed=42, replicates=10000)
        return dict(first=first, second=second, estimate=point, ci95=[low, high])
    reward_comparison['max_minus_random_cumulative'] = paired_reward('max', 'random', 'cumulative_reward')
    reward_comparison['min_minus_random_cumulative'] = paired_reward('min', 'random', 'cumulative_reward')
    reward_comparison['max_minus_min_cumulative'] = paired_reward('max', 'min', 'cumulative_reward')
    training = json.loads((phase1 / 'CUP_MC_TRAINING.json').read_text())
    if training['selected']['checkpoint_sha256'] != next(iter(q_hashes)):
        raise ValueError('Closed-loop cup Q differs from the selected trained checkpoint')
    payload = dict(status='complete_phase1', task='place_empty_cup',
                   episodes_per_arm=100, scene_manifest_sha256=next(iter(scene_hashes)),
                   discriminator_sha256=next(iter(d_hashes)),
                   encoder_sha256=next(iter(encoder_hashes)),
                   selected_cup_mc_q_sha256=next(iter(q_hashes)),
                   success=comparison, rewards=reward_comparison,
                   mean_low_motion_fraction={mode: summaries[mode]['mean_low_motion_fraction']
                                             for mode in MODES},
                   failure_proxy_counts={mode: summaries[mode]['geometric_failure_proxy_counts']
                                         for mode in MODES},
                   candidate_q_spread={mode: summaries[mode]['candidate_q_spread']
                                       for mode in ('max', 'min')},
                   source_sha256={mode: dict(summary=sha256(phase1 / f'{mode.upper()}_SUMMARY.json'),
                                             reward=sha256(phase1 / f'{mode.upper()}_REWARD.json'))
                                  for mode in MODES},
                   limitations=[
                       'The newly trained cup MC Q is a user-authorized exception to the original existing-only Q evaluation rule.',
                       'Its training uses 16 old SFT episodes and four validation episodes; validation MC RMSE is high.',
                       'The frozen cup occupancy D was historically found to saturate and may reflect visual source differences.',
                       'Three smoke seeds overlap the formal cohort but were independently reset and excluded.',
                       'Fresh formal scenes passed setup and observation preflight but not expert-success screening.',
                       'Geometric failure stage/type categories are proxies, not script-expert labels.',
                   ])
    out = phase1 / 'PHASE1_COMPLETE.json'
    temporary = out.with_suffix(out.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(out)
    print(json.dumps(dict(status=payload['status'],
                          success={mode: comparison['success'][mode]['count'] for mode in MODES},
                          failure_selection_gain=comparison['failure_selection_gain_max_vs_random'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase1', type=Path, required=True)
    args = parser.parse_args()
    args.phase1 = args.phase1.resolve()
    run(args)
