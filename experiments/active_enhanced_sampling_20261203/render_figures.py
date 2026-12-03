"""Plot frozen cup closed-loop and shoes Oracle results without model selection."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .render_tables import training_costs


def cup_success(phase1, output):
    names = ('native', 'random', 'max', 'min')
    values = [phase1['success']['success'][name]['rate'] for name in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, values, color=('#6b7280', '#93c5fd', '#2563eb', '#f59e0b'))
    ax.set_ylim(0, 1)
    ax.set_ylabel('Success rate on 100 paired cup scenes')
    ax.set_title('Cup MC Q S10 closed-loop evaluation')
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, value + .015,
                f'{value:.0%}', ha='center', va='bottom')
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def oracle_ranking(aggregate, output):
    methods = (('Matched MC', 'mc_only_matched'), ('Failure Q 10k', 'failure_q_fixed10k'),
               ('EGR only', 'egr_only'), ('MC + EGR', 'mc_egr'),
               ('Failure + EGR', 'failure_egr'), ('Dual fusion', 'dual_no_egr_fusion'),
               ('Full fusion', 'full_fusion'))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
    for ax, metric, title in zip(axes,
                                  ('qf_spearman', 'failure_selection_gain'),
                                  ('Failure ordering (Spearman)', 'High-score failure excess')):
        positions = np.arange(len(methods))
        for shift, stage, color in ((-.16, 'development', '#2563eb'),
                                    (.16, 'final', '#f59e0b')):
            means = []
            errors = []
            for _, key in methods:
                summary = aggregate['methods'][key][stage]['metrics'][metric]
                means.append(np.nan if summary['mean'] is None else summary['mean'])
                errors.append(0 if summary['std'] is None else summary['std'])
            ax.bar(positions + shift, means, width=.31, color=color,
                   label='Development' if stage == 'development' else 'Historical Final')
            ax.errorbar(positions + shift, means, yerr=errors, fmt='none',
                        ecolor='#111827', capsize=2, linewidth=.8)
        ax.axhline(0, color='#6b7280', linewidth=.7)
        ax.set_title(title)
        ax.set_xticks(positions, [label for label, _ in methods], rotation=40, ha='right')
        ax.set_ylabel('Three-seed mean ± sample SD')
    axes[0].legend(frameon=False, loc='upper left')
    fig.suptitle('Frozen shoes Oracle: eight Development and four Historical Final anchors')
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def paired_anchor(aggregate, output):
    comparison = aggregate['paired_comparisons']['full_fusion_minus_dual_no_egr_fusion']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, stage in zip(axes, ('development', 'final')):
        rows = comparison[stage]['failure_selection_gain']['anchors']
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['anchor']].append(row['difference'])
        labels = sorted(grouped)
        means = [float(np.mean(grouped[label])) for label in labels]
        ax.bar(np.arange(len(labels)), means,
               color=['#059669' if value >= 0 else '#dc2626' for value in means])
        ax.axhline(0, color='#111827', linewidth=.8)
        ax.set_xticks(np.arange(len(labels)), labels, rotation=55, ha='right')
        ax.set_title(stage.capitalize() + f' ({len(labels)} anchors)')
        ax.set_ylabel('Full − Dual mean failure selection gain')
    fig.suptitle('Phase 7 paired anchor effect, mean across three seeds')
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def training_time(report, output):
    costs = training_costs(report)
    grouped = defaultdict(float)
    for row in costs:
        grouped[row['kind']] += row['gpu_hours']
    labels = sorted(grouped)
    values = [grouped[label] for label in labels]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels, values, color='#4f46e5')
    ax.set_xlabel('Measured training GPU hours, three seeds per method')
    ax.set_title('New model training cost')
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(args):
    report = args.report.resolve()
    phase1 = json.loads((report / 'phase1/PHASE1_COMPLETE.json').read_text())
    aggregate = json.loads((report / 'ORACLE_AGGREGATE.json').read_text())
    if phase1['status'] != 'complete_phase1' or aggregate['status'] != 'complete_oracle_aggregate':
        raise ValueError('Figure sources are incomplete')
    figures = report / 'figures'
    figures.mkdir(exist_ok=True)
    cup_success(phase1, figures / '01_cup_success.png')
    oracle_ranking(aggregate, figures / '02_shoes_oracle_ranking.png')
    paired_anchor(aggregate, figures / '03_full_vs_dual_anchor.png')
    training_time(report, figures / '04_training_gpu_hours.png')
    print(figures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    run(parser.parse_args())
