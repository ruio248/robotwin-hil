"""Complete fixed-Oracle diagnostics for the frozen-D Advantage matrix."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from advantage_stride_experiment import A, V, OLD, SRC, SEEDS, STEPS, load_all, oracle, sha

REPORT = Path(__file__).resolve().parents[2] / 'stage_report/expert_support'
sys.path.insert(0, str(REPORT / '2026-12-02-data-filtering-q/code'))
from oracle_metrics import macro, score_anchor
sys.path.insert(0, str(REPORT / 'offline_q_oracle_benchmark/scripts'))
from train_offline_q import Q

BASE = Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130')
FILTER = Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/data_filtering_q_20261201')


def describe(values):
    x = np.asarray(values, dtype=float)
    return dict(count=int(x.size), mean=float(x.mean()), std=float(x.std()),
                variance=float(x.var()), abs_mean=float(np.abs(x).mean()),
                quantiles=np.quantile(x, [0, .05, .25, .5, .75, .95, 1]).tolist())


def value_models(root, norm):
    models = []
    folds = json.loads((root / 'shared_value/folds.json').read_text())
    for fold in range(5):
        path = root / 'shared_value' / f'value_fold{fold}.pt'
        payload = torch.load(path, map_location='cpu', weights_only=False)
        assert sorted(payload['held']) == sorted(folds[fold])
        model = V(norm).eval()
        model.load_state_dict(payload['model'])
        models.append(model)
    assert len(set(sum(folds, []))) == 90
    return models, folds


def prediction(model, feature, state, action, time):
    with torch.no_grad():
        return model(feature, state, action, time).numpy()


def state_value(models, feature, state, time):
    with torch.no_grad():
        return torch.stack([model(feature, state, time) for model in models]).mean(0).numpy()


def oracle_metrics(scores, value, entries, stage):
    rows = []
    for (anchor, feature, state, time, actions, returns, failures), score, v in zip(entries, scores, value):
        qd = returns.mean(1)
        qf = failures.mean(1)
        result = score_anchor(score + v, returns, failures)
        order = np.argsort(score, kind='stable')
        quantiles = []
        distance = np.sqrt(np.mean((actions-actions.mean(0))**2, axis=(1, 2)))
        for indices in np.array_split(order, 4):
            quantiles.append(dict(oracle_qd=float(qd[indices].mean()),
                                  oracle_qf=float(qf[indices].mean()),
                                  action_rms_distance=float(distance[indices].mean())))
        result['bottom4_failure_rate'] = float(qf[order[:4]].mean())
        result['bottom8_failure_rate'] = float(qf[order[:8]].mean())
        result['score_quantiles'] = quantiles
        rows.append(dict(anchor=anchor, metrics=result,
                         candidates=dict(score=np.asarray(score).tolist(),
                                         value=float(v), oracle_qd=qd.tolist(),
                                         oracle_qf=qf.tolist(), returns=returns.tolist(),
                                         failures=failures.tolist())))
    summary = macro([row['metrics'] for row in rows])
    centered_score = np.concatenate([np.asarray(score)-np.mean(score) for score in scores])
    centered_qd = np.concatenate([e[5].mean(1)-e[5].mean() for e in entries])
    summary['action_r2_pooled'] = float(1-np.mean((centered_score-centered_qd)**2)/np.mean(centered_qd**2))
    summary['action_r2_macro'] = summary['action_r2']
    summary['qf_defined_anchors'] = sum(row['metrics']['qf_spearman'] is not None for row in rows)
    summary['quantiles'] = [{key:float(np.mean([row['metrics']['score_quantiles'][i][key] for row in rows]))
                             for key in ('oracle_qd','oracle_qf','action_rms_distance')} for i in range(4)]
    return dict(stage=stage, summary=summary, anchors=rows)


def score_model(model, entries, models):
    scores = []
    values = []
    for _, feature, state, time, actions, _, _ in entries:
        f = torch.from_numpy(np.repeat(feature[None], 32, 0))
        s = torch.from_numpy(np.repeat(state[None], 32, 0))
        t = torch.full((32, 1), time)
        a = torch.from_numpy(actions)
        scores.append(prediction(model, f, s, a, t))
        values.append(float(state_value(models, f[:1], s[:1], t[:1])[0]))
    return scores, values


def validation_metrics(model, valid, values, is_advantage):
    errors = []
    for row in valid:
        f,s,a,t = row['f'][:-1],row['s'][:-1],row['a'],row['t'][:-1]
        pred = prediction(model,f,s,a,t)
        if is_advantage:
            pred = pred + state_value(values,f,s,t)
        errors.append(float(np.mean((pred-row['g'].numpy())**2)))
    count = [len(row['g']) for row in valid]
    return dict(validation_mc_mse=float(np.average(errors,weights=count)),
                validation_episode_balanced_mc_mse=float(np.mean(errors)))


def full(root, stage):
    torch.set_num_threads(4)
    norm, train, valid, stride2 = load_all('cpu')
    models, folds = value_models(root, norm)
    entries = oracle(SRC, stage)
    result = dict(stage=stage, value_folds=folds, models={}, baselines={})
    fold_of = {seed:fold for fold, ids in enumerate(folds) for seed in ids}
    value_error = {'train': [], 'oof': [], 'validation': []}
    fold_errors = {str(i): [] for i in range(5)}
    fold_bias = {str(i): [] for i in range(5)}
    disagreement = []
    oof_residual = []
    oof_success = []
    oof_remaining = []
    oof_predictions = []
    label_data = {'s10': {'mc_return': [], 'mc_advantage': [], 'td_advantage': []}}
    label_meta = {'s10': {'success': [], 'remaining_time': []},
                  's2': {'success': [], 'remaining_time': []}}
    success_by_seed = {row['seed']:row['success'] for row in train}
    for row in train:
        f, s, t = row['f'][:-1], row['s'][:-1], row['t'][:-1]
        target = row['g'].numpy()
        held = models[fold_of[row['seed']]]
        with torch.no_grad():
            pred = held(f,s,t).numpy()
            next_pred = held(row['f'][1:],row['s'][1:],row['t'][1:]).numpy()
        value_error['oof'].extend((pred-target)**2)
        oof_residual.extend(pred-target)
        oof_predictions.extend(pred)
        oof_success.extend([row['success']]*len(target))
        oof_remaining.extend(t.flatten().numpy())
        fold_errors[str(fold_of[row['seed']])].extend((pred-target)**2)
        fold_bias[str(fold_of[row['seed']])].extend(pred-target)
        label_data['s10']['mc_return'].extend(target)
        label_data['s10']['mc_advantage'].extend(target-pred)
        label_data['s10']['td_advantage'].extend(row['r'].numpy()+.9*(1-row['done'].numpy())*next_pred-pred)
        label_meta['s10']['success'].extend([row['success']]*len(target))
        label_meta['s10']['remaining_time'].extend(t.flatten().numpy())
    for row in valid:
        f,s,t = row['f'][:-1],row['s'][:-1],row['t'][:-1]
        pred = state_value(models,f,s,t)
        value_error['validation'].extend((pred-row['g'].numpy())**2)
        with torch.no_grad():
            all_predictions = torch.stack([model(f,s,t) for model in models])
        disagreement.extend(all_predictions.std(0).numpy())
    for fold, model in enumerate(models):
        for row in train:
            if row['seed'] in folds[fold]:
                continue
            f,s,t = row['f'][:-1],row['s'][:-1],row['t'][:-1]
            with torch.no_grad():
                pred = model(f,s,t).numpy()
            value_error['train'].extend((pred-row['g'].numpy())**2)
    labels2 = label_data['s2'] = {'mc_return': [], 'mc_advantage': [], 'td_advantage': []}
    for fold, ids in enumerate(folds):
        matching = [row for row in stride2 if row['seed'] in ids]
        feature = torch.cat([row['f'] for row in matching])
        state = torch.cat([row['s'] for row in matching])
        time = torch.cat([row['t'] for row in matching])
        next_feature = torch.cat([row['next_f'] for row in matching])
        next_state = torch.cat([row['next_s'] for row in matching])
        next_time = torch.cat([row['next_t'] for row in matching])
        with torch.no_grad():
            current = models[fold](feature,state,time).numpy()
            following = models[fold](next_feature,next_state,next_time).numpy()
        reward = np.concatenate([row['r'].numpy() for row in matching])
        mc_return = np.concatenate([row['g'].numpy() for row in matching])
        done = np.concatenate([row['done'].numpy() for row in matching])
        labels2['mc_return'].extend(mc_return)
        labels2['mc_advantage'].extend(mc_return-current)
        labels2['td_advantage'].extend(reward+.9*(1-done)*following-current)
        label_meta['s2']['success'].extend([success_by_seed[row['seed']] for row in matching])
        label_meta['s2']['remaining_time'].extend(time.flatten().numpy())
    result['value'] = dict(oof_mse=float(np.mean(value_error['oof'])),
                           train_mse=float(np.mean(value_error['train'])),
                           validation_mse=float(np.mean(value_error['validation'])),
                           validation_model_disagreement=describe(disagreement),
                           fold_oof_mse={key:float(np.mean(values)) for key,values in fold_errors.items()},
                           fold_oof_bias={key:float(np.mean(values)) for key,values in fold_bias.items()})
    remaining = np.asarray(oof_remaining)
    successful = np.asarray(oof_success,dtype=bool)
    residual = np.asarray(oof_residual)
    result['value']['oof_prediction_distribution'] = describe(oof_predictions)
    result['value']['oof_error_breakdown'] = {
        name:dict(mse=float(np.mean(residual[mask]**2)),bias=float(np.mean(residual[mask])))
        for name,mask in dict(success=successful,failure=~successful,
                              early=remaining>2/3,middle=(remaining<=2/3)&(remaining>1/3),
                              late=remaining<=1/3).items() if mask.any()}
    value_predictions = []
    for _,feature,state,time,_,_,_ in entries:
        f = torch.from_numpy(feature[None])
        s = torch.from_numpy(state[None])
        t = torch.full((1,1),time)
        value_predictions.append(float(state_value(models,f,s,t)[0]))
    state_only = oracle_metrics([np.zeros(32) for _ in entries],value_predictions,entries,stage)
    result['value']['oracle_state_only'] = state_only['summary']
    result['labels'] = {stride:{name:describe(values) for name,values in group.items()}
                        for stride,group in label_data.items()}
    result['label_breakdowns'] = {}
    for stride,group in label_data.items():
        success = np.asarray(label_meta[stride]['success'], dtype=bool)
        remaining = np.asarray(label_meta[stride]['remaining_time'])
        groups = dict(success=success, failure=~success, early=remaining > 2/3,
                      middle=(remaining <= 2/3)&(remaining > 1/3), late=remaining <= 1/3)
        result['label_breakdowns'][stride] = {
            group_name:{label:describe(np.asarray(values)[mask]) for label,values in group.items()}
            for group_name,mask in groups.items() if mask.any()}
    for method in ('mc','td'):
        for stride in ('s10','s2'):
            for seed in SEEDS:
                for step in STEPS if stage == 'development' else (json.loads((root/'selection_lock.json').read_text())['groups'][f'{method}_{stride}']['selected_step'],):
                    path = root/str(seed)/f'{method}_{stride}_{step}.pt'
                    payload = torch.load(path, map_location='cpu', weights_only=False)
                    model = A(norm).eval()
                    model.load_state_dict(payload['model'])
                    scores, values = score_model(model, entries, models)
                    result['models'][f'{method}_{stride}_seed{seed}_step{step}'] = dict(
                        checkpoint_sha256=sha(path),
                        **validation_metrics(model, valid, models, True),
                        **oracle_metrics(scores, values, entries, stage))
    baseline_steps = STEPS if stage == 'development' else (10000,)
    for stride in ('s10', 's2'):
        for seed in SEEDS:
            for step in baseline_steps:
                if stride == 's10':
                    path = BASE / f'jg_runs/mc/100/{seed}/q_{step}.pt'
                else:
                    path = FILTER / f'training/mc/stride2/baseline/{seed}/q_{step}.pt'
                payload = torch.load(path, map_location='cpu', weights_only=False)
                q = Q(payload['normalization']).eval()
                q.load_state_dict(payload['model'])
                q_scores, values = score_model(q, entries, models)
                direct_scores = [score - value for score, value in zip(q_scores, values)]
                same_argmax = all(int(np.argmax(score)) == int(np.argmax(direct))
                                  for score, direct in zip(q_scores, direct_scores))
                same_argmin = all(int(np.argmin(score)) == int(np.argmin(direct))
                                  for score, direct in zip(q_scores, direct_scores))
                same_range = max(abs(float(np.ptp(score)-np.ptp(direct)))
                                 for score, direct in zip(q_scores, direct_scores))
                def softmax(values):
                    centered = values-np.max(values)
                    weights = np.exp(centered)
                    return weights/weights.sum()
                softmax_error = max(float(np.max(np.abs(softmax(score)-softmax(direct))))
                                    for score,direct in zip(q_scores,direct_scores))
                same_order = all(np.array_equal(np.argsort(score,kind='stable'),
                                                np.argsort(direct,kind='stable'))
                                 for score,direct in zip(q_scores,direct_scores))
                result['baselines'][f'mc_{stride}_seed{seed}_step{step}'] = dict(
                    checkpoint_sha256=sha(path),
                    **validation_metrics(q, valid, models, False),
                    direct_subtraction_sanity=dict(same_argmax=same_argmax,
                                                   same_argmin=same_argmin,
                                                   same_order=same_order,
                                                   max_range_error=same_range,
                                                   beta1_softmax_max_error=softmax_error),
                    **oracle_metrics(direct_scores, values, entries, stage))
    (root/f'{stage}_full_metrics.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('development','final'), required=True)
    args = parser.parse_args()
    full(args.root, args.stage)
