"""Write compact fixed-validation and development-Oracle comparisons from real runs."""
import json
import numpy as np

from dataset import BASE, OUT, digest

SEEDS=(1042,2042,3042)
STEPS=(1000,3000,5000,10000)


def validated_phase_diagnostics():
    path=OUT/'PHASE_DIAGNOSTICS.json'
    phase=json.loads(path.read_text())
    lock=json.loads((OUT/'oracle_selection_lock.json').read_text())
    if (phase['stage']!='development_locked' or
            phase['model_key']!=lock['sliding_model_key'] or
            phase['selection_lock_sha256']!=digest(OUT/'oracle_selection_lock.json') or
            phase['development_evaluation_sha256']!=digest(OUT/'oracle_development_evaluation.json') or
            phase['dataset_sha256']!=digest(OUT/'datasets/d100_stride2.npz') or
            phase['checkpoint_sha256']!=digest(OUT/phase['checkpoint']) or
            phase['count']!=18536 or phase['original_query_count']!=3861 or
            set(phase['phase'])!={'0','2','4','6','8'} or
            sum(row['count'] for row in phase['phase'].values())!=18536):
        raise ValueError('Locked Stride2 phase diagnosis incomplete or changed')
    for row in phase['phase'].values():
        if row['count']<=0 or any(not np.isfinite(row[name]) for name in
                ('mc_mse','mc_rmse','mc_return_mean','reward_mean','reward_std','q_mean','q_std')):
            raise ValueError('Invalid phase metric')
    return phase


def main():
    training=json.loads((OUT/'TRAINING_COMPLETE.json').read_text())
    if training['seeds']!=list(SEEDS): raise ValueError('Incomplete three-seed training')
    phase=validated_phase_diagnostics()
    rows=[]
    for seed in SEEDS:
        baseline_file=BASE/'jg_runs/sarsa/100'/str(seed)/'curve.json'
        sliding_file=OUT/'training/stride2'/str(seed)/'curve.json'
        baseline=json.loads(baseline_file.read_text())
        sliding=json.loads(sliding_file.read_text())
        if [x['step'] for x in baseline]!=list(STEPS) or [x['step'] for x in sliding]!=list(STEPS):
            raise ValueError(f'Checkpoint steps differ for seed {seed}')
        for before,after in zip(baseline,sliding):
            rows.append(dict(seed=seed,step=before['step'],
                stride10_train_original_mc_mse=before['train']['mc_mse'],
                stride2_train_original_mc_mse=after['train_original']['mc_mse'],
                stride2_train_all_mc_mse=after['train_all']['mc_mse'],
                stride10_validation=before['validation'],stride2_validation=after['validation'],
                validation_mc_mse_change=after['validation']['mc_mse']-before['validation']['mc_mse']))
    result=dict(protocol='fixed 10-episode query-stride10 validation',
        train_dataset_sha256=training['dataset_sha256'],rows=rows,
        phase_diagnostics_sha256=digest(OUT/'PHASE_DIAGNOSTICS.json'),
        development_locked_stride2_model=phase['model_key'],
        step10000_mean_change=float(np.mean([row['validation_mc_mse_change'] for row in rows
                                            if row['step']==10000])),
        source_curve_sha256={f'baseline_{seed}':digest(BASE/'jg_runs/sarsa/100'/str(seed)/'curve.json')
                             for seed in SEEDS})
    result['source_curve_sha256'].update({f'stride2_{seed}':digest(OUT/'training/stride2'/str(seed)/'curve.json')
                                         for seed in SEEDS})
    (OUT/'TRAINING_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    oracle_file=OUT/'oracle_development_evaluation.json'
    oracle=json.loads(oracle_file.read_text())
    if oracle['stage']!='development' or len(oracle['anchors'])!=8:
        raise ValueError('Unexpected Oracle split')
    metric_keys=('oracle_mse','relative_mse','spearman','selection_gain',
                 'selection_regret','reliable_pair_accuracy')
    comparisons=[]
    for seed in SEEDS:
        a=oracle['models'][f'stride10/seed{seed}/step10000']['summary']
        b=oracle['models'][f'stride2/seed{seed}/step10000']['summary']
        comparisons.append(dict(seed=seed,stride10={key:a[key] for key in metric_keys},
                                stride2={key:b[key] for key in metric_keys},
                                relative_mse_change=b['relative_mse']-a['relative_mse']))
    result=dict(stage='development',anchor_count=8,oracle_evaluation_sha256=digest(oracle_file),
                baseline_verification_sha256=digest(OUT/'stride10_baseline_verification.json'),
                comparisons=comparisons)
    (OUT/'ORACLE_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Sliding Window Q: development results','',
        'The Stride2 model for phase diagnostics was selected using development Oracle anchors only.',
        'Final Oracle anchors were not used for selection or this report.','',
        '## Fixed validation and development Oracle','',
        '| Seed | Stride10 10k validation MC MSE | Stride2 10k validation MC MSE | Change | Stride10 development relative MSE | Stride2 development relative MSE | Change |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    training_rows=[row for row in rows if row['step']==10000]
    for train_row,oracle_row in zip(training_rows,comparisons):
        lines.append(f"| {train_row['seed']} | {train_row['stride10_validation']['mc_mse']:.6f} | "
            f"{train_row['stride2_validation']['mc_mse']:.6f} | {train_row['validation_mc_mse_change']:.6f} | "
            f"{oracle_row['stride10']['relative_mse']:.6f} | {oracle_row['stride2']['relative_mse']:.6f} | "
            f"{oracle_row['relative_mse_change']:.6f} |")
    lines += ['', '## Development-locked Stride2 Q by query phase','',
        f"Model: `{phase['model_key']}`. These MC errors are measured on the **training** Stride2 windows; they are a distribution diagnostic, not independent validation.",
        'The frozen reward is read from the verified dataset. Action distribution by phase is already in `REWARD_AUDIT.json`.','',
        '| Phase (t mod 10) | Windows | MC RMSE | MC MSE | Mean reward | Reward SD | Mean Q | Q SD | Mean MC return |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,row in phase['phase'].items():
        lines.append(f"| {name} | {row['count']} | {row['mc_rmse']:.6f} | {row['mc_mse']:.6f} | "
            f"{row['reward_mean']:.6f} | {row['reward_std']:.6f} | {row['q_mean']:.6f} | "
            f"{row['q_std']:.6f} | {row['mc_return_mean']:.6f} |")
    lines += ['', f"Original query train MC MSE: {phase['original_query_mc_mse']:.6f}; "
        f"extra window train MC MSE: {phase['extra_window_mc_mse']:.6f}.",
        '', f"Phase source SHA-256: `{digest(OUT/'PHASE_DIAGNOSTICS.json')}`.",
        'The underlying D100 archive lacks original full pose/velocity; replay evidence and its limit are documented in the gate report.']
    (OUT/'DEVELOPMENT_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(validation_step10000_mean_change=
        json.loads((OUT/'TRAINING_RESULTS.json').read_text())['step10000_mean_change'],
        oracle_relative_mse_changes=[row['relative_mse_change'] for row in comparisons]),indent=2))


if __name__=='__main__':main()
