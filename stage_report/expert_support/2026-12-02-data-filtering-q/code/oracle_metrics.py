"""Within-anchor fixed-branch Q-D and Q-F scoring."""
import numpy as np
from scipy.stats import spearmanr


def correlation(a, b, kind):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if np.ptp(a) <= 1e-10 or np.ptp(b) <= 1e-10:
        return None
    value = (np.corrcoef(a, b)[0, 1] if kind == 'pearson'
             else spearmanr(a, b).statistic)
    return float(value) if np.isfinite(value) else None


def score_anchor(q, returns, failures):
    q = np.asarray(q, dtype=float)
    returns = np.asarray(returns, dtype=float)
    failures = np.asarray(failures, dtype=float)
    if returns.shape != failures.shape or returns.shape[0] != len(q):
        raise ValueError('Oracle candidate dimensions disagree')
    oracle = returns.mean(1)
    qf = failures.mean(1)
    cq, co = q-q.mean(), oracle-oracle.mean()
    relative_mse = float(np.mean((cq-co)**2))
    oracle_var = float(np.mean(co**2))
    order = np.argsort(-q, kind='stable')
    max_i, min_i = int(np.argmax(q)), int(np.argmin(q))
    reliable_hit = reliable_total = 0.
    for i in range(len(q)):
        for j in range(i+1, len(q)):
            delta = oracle[i]-oracle[j]
            paired = returns[i]-returns[j]
            if len(paired) < 2: continue
            se = float(paired.std(ddof=1)/np.sqrt(len(paired)))
            if abs(delta) > 2*se:
                reliable_total += 1
                pred_delta = q[i]-q[j]
                reliable_hit += (.5 if abs(pred_delta)<=1e-9 else float(pred_delta*delta>0))
    out = dict(oracle_mse=float(np.mean((q-oracle)**2)),
        state_mean_mse=float((q.mean()-oracle.mean())**2),
        relative_mse=relative_mse,
        action_r2=(float(1-relative_mse/oracle_var) if oracle_var>1e-12 else None),
        learned_q_range=float(np.ptp(q)), oracle_q_range=float(np.ptp(oracle)),
        range_ratio=(float(np.ptp(q)/np.ptp(oracle)) if np.ptp(oracle)>1e-10 else None),
        qd_pearson=correlation(q,oracle,'pearson'),
        qd_spearman=correlation(q,oracle,'spearman'),
        qf_pearson=correlation(q,qf,'pearson'),
        qf_spearman=correlation(q,qf,'spearman'),
        oracle_qd_qf_pearson=correlation(oracle,qf,'pearson'),
        oracle_qd_qf_spearman=correlation(oracle,qf,'spearman'),
        reliable_pair_accuracy=(float(reliable_hit/reliable_total) if reliable_total else None),
        reliable_pairs=int(reliable_total),
        random_failure_rate=float(qf.mean()),
        max_failure_rate=float(qf[max_i]),
        min_failure_rate=float(qf[min_i]),
        failure_selection_gain=float(qf[max_i]-qf.mean()),
        max_minus_min_failure=float(qf[max_i]-qf[min_i]),
        oracle_qd_selection_gain=float(oracle.max()-oracle.mean()),
        top4_failure_rate=float(qf[order[:min(4,len(q))]].mean()),
        top8_failure_rate=float(qf[order[:min(8,len(q))]].mean()),
        qd_selection_gain=float(oracle[max_i]-oracle.mean()),
        qd_selection_regret=float(oracle.max()-oracle[max_i]),
        max_index=max_i,min_index=min_i,
        qf_constant=bool(np.ptp(qf)<=1e-10))
    if returns.shape[1] >= 8:
        first, second = returns[:,:4].mean(1), returns[:,4:8].mean(1)
        ff, sf = failures[:,:4].mean(1), failures[:,4:8].mean(1)
        out.update(oracle_qd_halves_spearman=correlation(first,second,'spearman'),
                   oracle_qf_halves_spearman=correlation(ff,sf,'spearman'),
                   first_qd_second_qf_spearman=correlation(first,sf,'spearman'),
                   second_qd_first_qf_spearman=correlation(second,ff,'spearman'),
                   first_half_max_failure=float(ff[max_i]),
                   second_half_max_failure=float(sf[max_i]),
                   first_half_failure_gain=float(ff[max_i]-ff.mean()),
                   second_half_failure_gain=float(sf[max_i]-sf.mean()))
    return out


def macro(rows, keys=None):
    if not rows: raise ValueError('no anchors')
    keys = keys or [k for k,v in rows[0].items() if isinstance(v,(int,float,type(None))) and
                     k not in ('max_index','min_index','reliable_pairs')]
    return {key:(float(np.mean([r[key] for r in rows if r.get(key) is not None]))
                 if any(r.get(key) is not None for r in rows) else None) for key in keys}
