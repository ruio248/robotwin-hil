"""Assemble a source-linked report from frozen Advantage and Oracle artifacts."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130')
RUNS = ROOT / 'outputs'
VARIANTS = {'same_data_value': RUNS / 'advantage_full_20261201',
            'episode_oof_value': RUNS / 'advantage_oof_full_20261201'}
STAGES = ('development', 'final')


def read(path):
    return json.loads(path.read_text())


def correlation(a, b):
    if np.ptp(a) <= 1e-10 or np.ptp(b) <= 1e-10:
        return None
    return float(spearmanr(a, b).statistic)


def canonical(stage, key):
    evidence = read(BENCH / f'{stage}_evaluation.json')
    model = evidence['models'][key]
    numerator = denominator = 0.0
    correlations, gains = [], []
    for seed, source in evidence['oracle'].items():
        score = np.asarray(model['q_scores'][seed], dtype=float)
        oracle = np.asarray(source['q_d'], dtype=float)
        failure = np.asarray(source['q_f'], dtype=float)
        assert score.shape == oracle.shape == failure.shape == (32,)
        numerator += float(np.square((score-score.mean())-(oracle-oracle.mean())).sum())
        denominator += float(np.square(oracle-oracle.mean()).sum())
        correlations.append(correlation(score, failure))
        gains.append(float(failure[np.argmax(score)]-failure.mean()))
    valid = [value for value in correlations if value is not None]
    return dict(relative_mse=model['summary']['relative_mse'],
                absolute_mse=model['summary']['oracle_mse'],
                action_r2=1-numerator/denominator if denominator > 1e-12 else None,
                spearman=model['summary']['spearman'],
                q_f_spearman=float(np.mean(valid)) if valid else None,
                q_f_valid_anchors=len(valid),
                failure_selection_gain=float(np.mean(gains)))


def selected(variant, stage, method):
    folder = VARIANTS[variant]
    lock = read(folder / 'development_lock.json')['selected'][method]
    key = f"{method}/seed{lock['seed']}/step{lock['step']}"
    evidence = read(folder / f'{stage}_evaluation.json')
    row = evidence['models'][key]['summary']
    curve = read(folder / str(lock['seed']) / f'{method}_curve.json')
    validation = next(item['validation_mc_mse'][0] for item in curve
                      if item['step'] == lock['step'])
    return dict(key=key, **row,
                validation_mc_mse=validation,
                q_f_valid_anchors=sum(x['q_f_spearman'] is not None
                                      for x in evidence['models'][key]['per_anchor']))


def fmt(value):
    return 'undefined' if value is None else f'{value:.4f}'


def copy_evidence(report):
    for name, folder in VARIANTS.items():
        dest = report / 'evidence' / name
        dest.mkdir(parents=True, exist_ok=True)
        for filename in ('JG_TRAINING_COMPLETE.json', 'source_manifest.json',
                         'development_evaluation.json', 'development_lock.json',
                         'final_evaluation.json', 'oracle_development_source_manifest.json',
                         'oracle_final_source_manifest.json'):
            shutil.copy2(folder / filename, dest / filename)
        for seed in (1042, 2042, 3042):
            for filename in ('value_curve.json', 'mc_curve.json', 'td_curve.json'):
                target = dest / str(seed)
                target.mkdir(exist_ok=True)
                shutil.copy2(folder / str(seed) / filename, target / filename)
    code = report / 'scripts'
    code.mkdir(exist_ok=True)
    for name, folder in (('same_data', ROOT / 'experiments/advantage_regression_20261201'),
                         ('episode_oof', ROOT / 'experiments/advantage_oof_20261201')):
        for src in folder.glob('*.py'):
            shutil.copy2(src, code / f'{name}_{src.name}')
        shutil.copy2(folder / 'run_jg.sh', code / f'{name}_run_jg.sh')


def figures(report, rows):
    target = report / 'figures'
    target.mkdir(exist_ok=True)
    labels = [row['label'] for row in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x, [row['final']['action_r2'] for row in rows])
    ax.set_xticks(x, labels, rotation=20, ha='right')
    ax.set_ylabel('Final action R² (within anchor)')
    ax.axhline(0, color='black', linewidth=.8)
    fig.tight_layout()
    fig.savefig(target / 'final_action_r2.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x, [row['final']['failure_selection_gain'] for row in rows])
    ax.set_xticks(x, labels, rotation=20, ha='right')
    ax.set_ylabel('Selected failure probability − Random')
    ax.axhline(0, color='black', linewidth=.8)
    fig.tight_layout()
    fig.savefig(target / 'final_failure_gain.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = args.report
    report.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, variant, method in (
        ('Adv MC, same-data V', 'same_data_value', 'mc'),
        ('Adv TD, same-data V', 'same_data_value', 'td'),
        ('Adv MC, OOF V', 'episode_oof_value', 'mc'),
        ('Adv TD, OOF V', 'episode_oof_value', 'td')):
        rows.append(dict(label=label, variant=variant, method=method,
                         development=selected(variant, 'development', method),
                         final=selected(variant, 'final', method)))
    for label, key in (('Original MC Q', 'mc/D100/seed2042/step5000'),
                       ('Historical SARSA Q', 'historical_sarsa/step3000')):
        rows.append(dict(label=label, variant='reference', method='q', key=key,
                         development=canonical('development', key),
                         final=canonical('final', key)))
    summary = dict(task='place_dual_shoes', training_episodes=90,
                   validation_episodes=10, candidates_per_anchor=32,
                   continuations_per_candidate=8, development_anchors=8,
                   final_anchors=4, rows=rows,
                   disclosure='Retrospective final comparison: four final anchor records were inspected for shapes before Advantage model lock; no trained Advantage model was scored on them until after the development lock. Existing benchmark final results were already available.',
                   caveat='Two of four final anchors have constant empirical failure probability; their Q-F correlations are undefined.')
    (report / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    copy_evidence(report)
    figures(report, rows)
    lines = ['# D100 Advantage Regression: MC, TD and episode held-out value', '',
             'The original SFT policy, failure discriminator, ImageNet ResNet18 features, reward and 3,072 Oracle continuations were frozen. Ubuntu continued its 50-scene online evaluation while JG trained these offline models. No new simulation was run for this comparison.', '',
             'Each seed (1042, 2042, 3042) trained identical action-conditioned MC/TD advantage networks for 10k updates on 90 D100 episodes. The first version trained one V on all 90 episodes for 10k updates. The second trained five V models on 72 episodes each for 10k updates per fold and generated every training label using the model that held its episode out. The first V and the five-model mean, respectively, were used at inference. Thus the OOF version uses five times as many V updates; it is a label-quality diagnostic, not a compute-matched ablation. The fixed validation set has 10 episodes. Model step and seed were locked using only eight development Oracle anchors.', '',
             '| Model | Development relative MSE | Final relative MSE | Final action R² | Final Q-D Spearman | Final Q-F Spearman | Final failure gain |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        d, f = row['development'], row['final']
        lines.append(f"| {row['label']} | {fmt(d['relative_mse'])} | {fmt(f['relative_mse'])} | {fmt(f['action_r2'])} | {fmt(f['spearman'])} | {fmt(f['q_f_spearman'])} | {fmt(f['failure_selection_gain'])} |")
    lines += ['', '## Locked checkpoints and fixed validation', '',
              '| Advantage model | Selected checkpoint | Validation MC MSE |',
              '|---|---|---:|']
    for row in rows[:4]:
        lines.append(f"| {row['label']} | `{row['final']['key']}` | {fmt(row['final']['validation_mc_mse'])} |")
    lines += ['', 'Failure gain is the selected candidate’s empirical failure probability minus the uniform candidate average. Positive values mean more failures. Action R² uses within-anchor centered Oracle Q-D variance; the original and historical Q rows were recomputed with the same definition from their saved candidate scores. Q-F correlations are averaged only across anchors with nonconstant empirical failure probability.', '',
              'The same-data V fits its training returns almost exactly and leaves little action residual. The OOF V increases same-state candidate score range, but the final action R² remains small; its MC version has a positive failure gain on these four anchors without exceeding the original MC Q on final Q-D Spearman. The OOF TD version does not show consistent benefit. Validation return MSE alone would miss this weak action ranking.', '',
              '**Protocol limit:** The final comparison is retrospective. All four final anchor records were inspected for shape diagnostics before Advantage lock; existing benchmark final results were already visible. No trained Advantage model was scored on final until the development-only locks were written. Two final anchors have constant Q-F, so only two contribute to Q-F correlation. No Advantage model has undergone a new online closed-loop evaluation.', '',
              'The 90 training episodes and 10 validation episodes are distinct from the 12 Oracle anchors. All Oracle branches and pools were reused; source hashes, selected checkpoint hashes, full candidate scores, training curves, and selection locks are in `evidence/`. Checkpoints stay on Ubuntu and JG; `JG_TRAINING_COMPLETE.json` lists their SHA-256 values. Scripts are in `scripts/`.', '',
              '![Final action R²](figures/final_action_r2.png)', '',
              '![Final failure selection gain](figures/final_failure_gain.png)', '']
    (report / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'report': str(report), 'models': len(rows), 'figures': 2}))


if __name__ == '__main__':
    main()
