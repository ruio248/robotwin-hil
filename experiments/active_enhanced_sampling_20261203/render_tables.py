"""Render the auditable numerical tables after all experiments finish."""

import argparse
import json
from pathlib import Path

import numpy as np


METHODS = (
    ('Historical MC Q S10 (step 5000)', 'historical'),
    ('Matched MC only (step 10000)', 'mc_only_matched'),
    ('Failure Q', 'failure_q'),
    ('Failure Q fixed 10k control', 'failure_q_fixed10k'),
    ('Failure V', 'failure_v'),
    ('EGR only', 'egr_only'),
    ('MC Q + EGR', 'mc_egr'),
    ('Failure Q + EGR', 'failure_egr'),
    ('Dual, MC head', 'dual_no_egr_mc'),
    ('Dual, Failure head', 'dual_no_egr_failure'),
    ('Dual, rank fusion', 'dual_no_egr_fusion'),
    ('Full, MC head', 'full_mc'),
    ('Full, Failure head', 'full_failure'),
    ('Full, rank fusion', 'full_fusion'),
)


def display(value, digits=3):
    if value is None:
        return 'NaN'
    return f'{value:+.{digits}f}'


def cell(aggregate, method, stage, metric):
    if method == 'historical':
        return display(aggregate['historical_mc_q_s10_step5000'][stage]['macro'][metric])
    summary = aggregate['methods'][method][stage]['metrics'][metric]
    return f"{display(summary['mean'])} ± {display(summary['std'])} ({summary['defined_seeds']}/3)"


def table(aggregate, fields):
    columns = ['Method'] + [f'{stage.capitalize()} {label}' for stage in ('development', 'final')
                            for label, _ in fields]
    lines = ['| ' + ' | '.join(columns) + ' |',
             '| ' + ' | '.join(['---'] + ['---:' for _ in columns[1:]]) + ' |']
    for label, key in METHODS:
        values = [cell(aggregate, key, stage, metric)
                  for stage in ('development', 'final') for _, metric in fields]
        lines.append('| ' + ' | '.join([label] + values) + ' |')
    return '\n'.join(lines)


def paired_table(aggregate):
    lines = ['| Comparison | Split | Metric | Common defined seed × anchors | Mean Δ | Positive | Negative |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for name, stages in aggregate['paired_comparisons'].items():
        for stage, metrics in stages.items():
            for metric, row in metrics.items():
                lines.append(f"| {name} | {stage} | {metric} | {row['common_defined_seed_anchors']} | "
                             f"{display(row['mean_difference'])} | {row['positive_count']} | {row['negative_count']} |")
    return '\n'.join(lines)


def quartile_table(aggregate):
    lines = ['| Method | Split | Defined seed × anchors | Q1 low score | Q2 | Q3 | Q4 high score |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for label, key in METHODS:
        for stage in ('development', 'final'):
            if key == 'historical':
                baseline = aggregate['historical_mc_q_s10_quartiles'][stage]
                rates = baseline['low_to_high_mean'] or [None] * 4
                lines.append('| ' + ' | '.join([label, stage, str(baseline['defined_anchors'])]
                                             + [display(value) for value in rates]) + ' |')
                continue
            by_seed = aggregate['methods'][key][stage]['failure_quartiles']
            defined = [row['low_to_high_mean'] for row in by_seed.values()
                       if row['low_to_high_mean'] is not None]
            rates = np.asarray(defined).mean(axis=0).tolist() if defined else [None] * 4
            count = sum(row['defined_anchors'] for row in by_seed.values())
            lines.append('| ' + ' | '.join([label, stage, str(count)]
                                         + [display(value) for value in rates]) + ' |')
    return '\n'.join(lines)


def training_costs(report):
    output = []
    for phase, glob in (('phase2', 'phase2/training/*.json'),
                        ('phase4', 'phase4/training/*.json'),
                        ('phase5', 'phase5/training/*.json'),
                        ('phase6', 'phase6/training/*.json'),
                        ('phase7', 'phase7/training/*.json')):
        files = sorted(report.glob(glob))
        for path in files:
            record = json.loads(path.read_text())
            curve = record.get('curve')
            if not curve or curve[-1]['step'] != 10000:
                raise ValueError(f'Incomplete training curve: {path}')
            seconds = curve[-1]['elapsed_seconds']
            output.append(dict(phase=phase, kind=record['kind'], seed=record['seed'],
                               gpu_hours=seconds / 3600, record=str(path)))
    return output


def run(args):
    report = args.report.resolve()
    aggregate = json.loads((report / 'ORACLE_AGGREGATE.json').read_text())
    phase1 = json.loads((report / 'phase1/PHASE1_COMPLETE.json').read_text())
    if aggregate['status'] != 'complete_oracle_aggregate' or phase1['status'] != 'complete_phase1':
        raise ValueError('Final aggregate or cup Phase 1 is incomplete')
    costs = training_costs(report)
    if len(costs) != 21:
        raise ValueError(f'Expected 21 newly trained model/seed records, got {len(costs)}')
    success = phase1['success']['success']
    lines = [
        '# Active Enhanced Sampling numerical tables', '',
        'All shoes Oracle rows use the same 8 Development and 4 previously viewed Historical Final anchors. '
        'Three-seed cells show mean ± sample standard deviation; the parenthesized count is the number of defined seeds. '
        'NaN denotes an undefined correlation and is never zero-imputed.', '',
        'The frozen Oracle archive contains D-return and binary failure outcomes. Its historical `Q-F` name refers '
        'to the mean binary failure rate; it is the same target as `Fail`, not an independent third target.', '',
        'Failure selection gain (FSG) is failure(argmax raw score) minus mean candidate failure. '
        'Positive FSG means the highest-scoring action fails more often. For MC-return heads, where larger '
        'scores are intended as better, positive FSG is adverse for max-score action selection. For failure '
        'and geometry-risk heads, where larger scores mean riskier, positive FSG indicates high-risk '
        'identification; a safety selector would choose the minimum-risk action. Values across opposite '
        'score orientations must not be called a common success improvement.', '',
        '## Cup closed-loop success', '',
        '| Arm | Success / 100 |', '| --- | ---: |',
        *[f"| {arm} | {success[arm]['count']} / 100 |" for arm in ('native', 'random', 'max', 'min')],
        '', 'Cup paired success differences and reward comparisons are preserved in `phase1/PHASE1_COMPLETE.json`.',
        '', '## Table 1: Oracle correlations', '',
        table(aggregate, (('ρ(Q-D)', 'qd_spearman'), ('ρ(Fail)', 'qf_spearman'))),
        '', '## Table 2: Local candidate selection', '',
        table(aggregate, (('FSG', 'failure_selection_gain'),
                          ('Max−Min', 'max_minus_min_failure'))),
        '', '## Action spread and calibration diagnostics', '',
        table(aggregate, (('score spread', 'learned_q_range'), ('Action R²', 'action_r2'))),
        '', 'Score spread is in each model head’s own units. Action R² compares raw scores to '
        'Oracle D-return and is interpretable only for MC-return heads; its values for failure '
        'logits, geometry risk, and rank fusion are archived numerical diagnostics, not '
        'cross-method performance measures. Use rank-based diagnostics across output scales.',
        '', '## Paired comparisons', '', paired_table(aggregate),
        '', '## Candidate score quartiles versus true failure', '',
        'Each anchor is ranked by the method score and split into four groups of eight candidates. '
        'Cells are mean eight-continuation failure rates, first within anchor and then across defined '
        'anchors and seeds. A constant-score anchor is excluded from this rank diagnostic. '
        'MC return heads score larger as better, while failure and geometry risk heads score larger as riskier.', '',
        quartile_table(aggregate),
        '', '## Training GPU time', '',
        '| Phase | Method | Seed | GPU hours |', '| --- | --- | ---: | ---: |',
        *[f"| {row['phase']} | {row['kind']} | {row['seed']} | {row['gpu_hours']:.3f} |"
          for row in costs], '',
        f"Total measured model training GPU hours: {sum(row['gpu_hours'] for row in costs):.3f}.", '',
        'These are training wall times while the run owned a GPU, not a hardware energy measurement. '
        'Oracle inference and cup closed-loop evaluation costs are reported separately in the full report.', '',
    ]
    output = report / 'TABLES.md'
    temporary = output.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines))
    temporary.replace(output)
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    run(parser.parse_args())
