"""Evaluate the development-locked pair on untouched final Oracle anchors."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from dataset import OUT, digest
from lock_development_selection import choose

METRICS=('oracle_mse','relative_mse','state_mean_mse','spearman',
         'selection_gain','selection_regret','reliable_pair_accuracy',
         'selected_failure_rate')
PER_ANCHOR=('mse','relative_mse','spearman','selection_gain','selection_regret',
            'learned_q_range','oracle_q_range')


def validate_locked_selection(development,lock,post,development_sha):
    if development['stage']!='development' or len(development['anchors'])!=8:
        raise ValueError('Development evidence is incomplete')
    if (post['stage']!='development_only' or post['final_anchors_accessed'] is not False or
            lock['selection_basis']!='development_only' or
            lock['development_evaluation_sha256']!=development_sha):
        raise ValueError('Development-only selection lock is invalid')
    expected=(choose(development['models'],'stride10'),
              choose(development['models'],'stride2'))
    selected=(lock['baseline_model_key'],lock['sliding_model_key'])
    if selected!=expected or any(not key.endswith('/step10000') for key in selected):
        raise ValueError('Selection differs from the frozen development rule')
    return selected


def delta(a,b):
    return None if a is None or b is None else float(b-a)


def summarize_final(evaluation,selected,provenance):
    baseline_key,sliding_key=selected
    if evaluation['stage']!='final' or len(evaluation['anchors'])!=4:
        raise ValueError('Final Oracle anchors are incomplete')
    if set(evaluation['models'])!=set(selected):
        raise ValueError('Final evaluation contains an unlocked checkpoint')
    a=evaluation['models'][baseline_key];b=evaluation['models'][sliding_key]
    seeds=[row['scene_seed'] for row in evaluation['anchors']]
    if any(row['split']!='final' for row in evaluation['anchors']):
        raise ValueError('Non-final anchor in final evaluation')
    for model in (a,b):
        if (len(model['per_anchor'])!=4 or set(model['q_scores'])!={str(seed) for seed in seeds} or
                any(len(model['q_scores'][str(seed)])!=32 or
                    not np.isfinite(model['q_scores'][str(seed)]).all() for seed in seeds)):
            raise ValueError('Final candidate coverage is incomplete')
    summary={key:dict(stride10=a['summary'][key],stride2=b['summary'][key],
                      change=delta(a['summary'][key],b['summary'][key])) for key in METRICS}
    anchors=[]
    for before,after in zip(a['per_anchor'],b['per_anchor']):
        if before['scene_seed']!=after['scene_seed'] or before['scene_seed'] not in seeds:
            raise ValueError('Final per-anchor pairing differs')
        anchors.append(dict(scene_seed=before['scene_seed'],query_index=before['query_index'],
            metrics={key:dict(stride10=before[key],stride2=after[key],
                              change=delta(before[key],after[key])) for key in PER_ANCHOR},
            pairwise_accuracy=dict(stride10=before['pairwise']['all_accuracy'],
                stride2=after['pairwise']['all_accuracy'],
                change=delta(before['pairwise']['all_accuracy'],after['pairwise']['all_accuracy']))))
    return dict(stage='final',selection_basis='development_only',
                selected_models=dict(stride10=baseline_key,stride2=sliding_key),
                anchor_count=4,continuations_per_candidate=8,candidates_per_anchor=32,
                summary=summary,per_anchor=anchors,provenance=provenance)


def render_figures(evaluation,selected,summary):
    folder=OUT/'final_figures';folder.mkdir(exist_ok=True)
    a=evaluation['models'][selected[0]];b=evaluation['models'][selected[1]]
    seeds=[str(row['scene_seed']) for row in evaluation['anchors']]
    paths=[]
    for metric,label,filename in [('relative_mse','Relative Oracle Q MSE','relative_mse.png'),
                                  ('spearman','Spearman','spearman.png')]:
        x=np.arange(4);width=.36
        fig,ax=plt.subplots(figsize=(7,4))
        values=lambda model:[np.nan if row[metric] is None else row[metric]
                             for row in model['per_anchor']]
        ax.bar(x-width/2,values(a),width,label='Stride 10')
        ax.bar(x+width/2,values(b),width,label='Stride 2')
        ax.set_xticks(x,seeds);ax.set_xlabel('Final anchor seed');ax.set_ylabel(label)
        ax.legend();ax.grid(axis='y',alpha=.25);fig.tight_layout()
        path=folder/filename;fig.savefig(path,dpi=180);plt.close(fig);paths.append(path)
    # Reuse the frozen final continuation archive; this reads no policy or simulator.
    from evaluate_oracle_sliding import load_anchor
    items=[load_anchor(anchor) for anchor in evaluation['anchors']]
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for col,item in enumerate(items):
        seed=str(item['anchor']['scene_seed']);oracle=item['returns'].mean(1)
        for row,model in enumerate((a,b)):
            axes[row,col].scatter(oracle,model['q_scores'][seed],s=10)
            axes[row,col].set_title(f'{seed} / Stride {10 if row==0 else 2}')
            axes[row,col].set_xlabel('Oracle Q-D');axes[row,col].set_ylabel('Learned Q')
    fig.tight_layout();path=folder/'candidate_scatter.png';fig.savefig(path,dpi=180)
    plt.close(fig);paths.append(path)
    fig,axes=plt.subplots(4,1,figsize=(9,10),sharex=True)
    for ax,item in zip(axes,items):
        seed=str(item['anchor']['scene_seed']);oracle=item['returns'].mean(1)
        order=np.argsort(oracle)
        ax.plot(oracle[order],label='Oracle Q-D')
        ax.plot(np.asarray(a['q_scores'][seed])[order],label='Stride 10')
        ax.plot(np.asarray(b['q_scores'][seed])[order],label='Stride 2')
        ax.set_title(seed);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[-1].set_xlabel('Candidates ordered by Oracle Q-D')
    fig.tight_layout();path=folder/'candidate_ranking.png';fig.savefig(path,dpi=180)
    plt.close(fig);paths.append(path)
    return {path.name:dict(path=str(path),sha256=digest(path)) for path in paths}


def main():
    from evaluate_oracle_sliding import evaluate, model_paths
    post_file=OUT/'POST_BULK_COMPLETE.json'
    development_file=OUT/'oracle_development_evaluation.json'
    lock_file=OUT/'oracle_selection_lock.json'
    post=json.loads(post_file.read_text())
    development=json.loads(development_file.read_text())
    lock=json.loads(lock_file.read_text())
    for name,path in (
        ('dataset_sha256',OUT/'datasets/d100_stride2.npz'),
        ('training_complete_sha256',OUT/'TRAINING_COMPLETE.json'),
        ('training_results_sha256',OUT/'TRAINING_RESULTS.json'),
        ('oracle_results_sha256',OUT/'ORACLE_RESULTS.json'),
        ('phase_diagnostics_sha256',OUT/'PHASE_DIAGNOSTICS.json')):
        if post[name]!=digest(path):
            raise ValueError(f'Post-bulk artifact changed after development lock: {name}')
    selected=validate_locked_selection(development,lock,post,digest(development_file))
    paths=model_paths('final')
    for key in selected:
        if (not paths[key].is_file() or
                digest(paths[key])!=development['models'][key]['checkpoint_sha256']):
            raise ValueError(f'Locked checkpoint hash changed: {key}')
    final=evaluate('final')
    if final['anchor_plan_sha256']!=development['anchor_plan_sha256']:
        raise ValueError('Oracle anchor plan changed between development and final')
    provenance=dict(post_bulk_sha256=digest(post_file),
        development_evaluation_sha256=digest(development_file),
        selection_lock_sha256=digest(lock_file),
        final_evaluation_sha256=digest(OUT/'oracle_final_evaluation.json'),
        anchor_plan_sha256=final['anchor_plan_sha256'],
        final_pool_sha256=final['pool_sha256'])
    summary=summarize_final(final,selected,provenance)
    figures=render_figures(final,selected,summary)
    summary['figures']=figures
    target=OUT/'FINAL_ORACLE_RESULTS.json'
    target.write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Sliding Window Q: final Oracle comparison','',
        'Models were selected using development anchors only. Final anchors were accessed only after the lock.',
        'The original D100 archive lacks full object orientation/velocity; reconstructed intermediate states passed the operational replay gate but cannot be directly compared to unarchived fields.','',
        '| Metric | Stride 10 | Stride 2 | Stride 2 − Stride 10 |','|---|---:|---:|---:|']
    for key,row in summary['summary'].items():
        fmt=lambda x:'n/a' if x is None else f'{x:.6f}'
        lines.append(f"| {key} | {fmt(row['stride10'])} | {fmt(row['stride2'])} | {fmt(row['change'])} |")
    lines += ['',f"Final anchors: {summary['anchor_count']}; candidates per anchor: 32; continuations per candidate: 8.",
              '', '| Final seed | Relative MSE Δ | Spearman Δ | Selection gain Δ |',
              '|---|---:|---:|---:|']
    for row in summary['per_anchor']:
        lines.append(f"| {row['scene_seed']} | {fmt(row['metrics']['relative_mse']['change'])} | "
                     f"{fmt(row['metrics']['spearman']['change'])} | "
                     f"{fmt(row['metrics']['selection_gain']['change'])} |")
    lines += ['', 'The development-locked Stride2 Q phase 0/2/4/6/8 training-window diagnostics '
              'are in `DEVELOPMENT_REPORT.md` and `PHASE_DIAGNOSTICS.json`.',
              'The phase reward and action distribution audit is in `REWARD_AUDIT.json`.',
              '', '![Final relative Oracle MSE](final_figures/relative_mse.png)',
              '![Final Spearman](final_figures/spearman.png)',
              '![Final candidate scores](final_figures/candidate_scatter.png)',
              '![Final candidate ranking](final_figures/candidate_ranking.png)',
              '', 'See `FINAL_ORACLE_RESULTS.json` for every metric and SHA-256 provenance.']
    (OUT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n')
    complete=dict(stage='final',anchor_count=4,selected_models=summary['selected_models'],
        final_results_sha256=digest(target),final_report_sha256=digest(OUT/'FINAL_REPORT.md'),
        figures=figures,selection_basis='development_only')
    (OUT/'FINAL_ORACLE_COMPLETE.json').write_text(json.dumps(complete,indent=2)+'\n')
    print(json.dumps(complete,indent=2))


if __name__=='__main__':main()
