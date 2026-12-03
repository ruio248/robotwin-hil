"""Validate every official trajectory and generate the independent Shoes report."""
from collections import Counter
import sys

import numpy as np
import torch

from common import BASE, D_HASH, HISTORY, MODES, OUT, Q_HASH, REPORT, TASK, assets, digest, read, write
from cup_batches import batches, complete_batch, random_selection_index
from cup_physics_metrics import low_motion_fraction
from experiments.active_enhanced_sampling_20261203.cup_metrics import (
    paired_bootstrap_difference, summarize_success, validate_q_pool, validate_random_pool)
sys.path.insert(0, str(BASE / 'stage_report/expert_support/offline_q_oracle_benchmark/scripts'))
from train_offline_q import mlp

LABEL = dict(native='Native SFT', random='Random-32', max='MC Q S10 Max', min='MC Q S10 Min')

def geometry(pose, opened):
    shoes = pose[:, :2]
    lifted = (shoes[:, :, 2] - shoes[:1, :, 2]).max(axis=0) > .04
    delta = shoes[:, :, :2] - np.array([[0., -.17], [0., -.09]])
    xy = (np.abs(delta) < .05).all(axis=-1)
    z = np.abs(shoes[:, :, 2] - (pose[:, 2:3, 2] + .01)) < .03
    quat = shoes[:, :, 3:].copy()
    quat[quat[:, :, 0] < 0] *= -1
    aligned = (np.abs(quat - np.array([.5, .5, -.5, -.5])) < .07).all(axis=-1)
    placed = xy & z & aligned
    return dict(lift_count=int(lifted.sum()), any_placed=bool(placed.any()),
                both_placed=bool(placed.all(axis=1).any()), terminal_placed=int(placed[-1].sum()),
                both_xy_ever=bool(xy.all(axis=1).any()), terminal_both_xy=bool(xy[-1].all()),
                terminal_both_aligned=bool(aligned[-1].all()), terminal_both_z=bool(z[-1].all()),
                terminal_both_open=bool(opened[-1].all()),
                final_mean_xy_error_m=float(np.linalg.norm(delta[-1], axis=1).mean()))

def failure(g, success):
    if success:
        return '成功'
    if g['lift_count'] < 2:
        return ('两鞋均未抬起', '仅抬起一鞋')[g['lift_count']]
    if not g['both_xy_ever']:
        return '两鞋均抬起，未同时到达目标平面位置'
    if not g['terminal_both_xy']:
        return '曾同时到位，终点有鞋偏离目标平面位置'
    if not g['terminal_both_aligned']:
        return '终点平面位置达标，朝向未达标'
    if not g['terminal_both_z']:
        return '终点平面位置与朝向达标，高度未达标'
    if not g['terminal_both_open']:
        return '终点鞋姿达标，夹爪未全部松开'
    return '终点几何达标，官方未记成功'

def compare(a, b):
    delta, low, high = paired_bootstrap_difference(a, b)
    return dict(estimate=delta, ci95=[low, high])

def audit(batch_indices=range(10), arms=None, diagnostics=False):
    if arms is None:
        arms = {mode: (OUT / mode, mode, Q_HASH) for mode in MODES}
    _, d_path, _ = assets()
    ck = torch.load(d_path, map_location='cpu', weights_only=False)
    disc = mlp(1550).eval()
    disc.load_state_dict(ck['model'])
    norm = ck['normalization']
    torch.set_num_threads(3)
    scenes = read(REPORT / 'scenes.json')['episodes']
    assert digest(REPORT / 'scenes.json') == read(REPORT / 'protocol.json')['scene_sha256']
    keys, pools, noises = {}, {}, {}
    cohorts = {label: [] for label in arms}
    groups = batches(scenes)
    for i in batch_indices:
        group = groups[i]
        for label, (output, mode, checkpoint_sha) in arms.items():
            root = output / f'batch_{i:02d}'
            assert complete_batch(root, group)
            for expected, ep in zip(group, read(root / 'trace/manifest.json')['episodes']):
                seed = int(ep['scene_seed'])
                count, steps = len(ep['queries']), int(ep['rollout_steps'])
                assert count == (steps + 9) // 10 and steps > 0
                assert ep['counted_in_official_result'] and ep['instruction'] == expected['instruction']
                if mode == 'random':
                    validate_random_pool(root, ep)
                elif mode in ('max', 'min'):
                    validate_q_pool(root, ep, mode, checkpoint_sha)
                with np.load(root / 'reached' / f'{seed}.npz') as z:
                    feat, state = z['features'], z['state']
                    assert feat.shape == (count + 1, 1536) and state.shape == (count + 1, 14)
                    assert z['joint'].shape == (steps + 1, 14) and z['pose'].shape == (steps + 1, 3, 7)
                    assert int(z['steps']) == steps and int(z['limit']) == 600
                    assert int(z['shoe_id']) == expected['shoe_id']
                    assert bool(z['success']) == bool(ep['success']) and (ep['success'] or steps == 600)
                    init = str(z['initial_observation'])
                    initial_observation_match = keys.setdefault(seed, init) == init
                    if not diagnostics or label in MODES:
                        assert initial_observation_match
                    motion = low_motion_fraction(z['joint'])
                    gps = geometry(z['pose'], z['grippers_open'])
                spreads = []
                initial_candidate_pool_match = None
                for j, query in enumerate(ep['queries']):
                    assert j == query['query_index'] and query['policy_steps_before_query'] == 10*j
                    assert query['executed_actions'] == min(10, steps - 10*j)
                    if mode != 'native':
                        with np.load(root / 'pools' / f'scene_{seed}_query_{j:03d}.npz') as pool:
                            noise = tuple(pool['noise_sha256'].tolist())
                            assert len(noise) == 8 and noises.setdefault((seed, j), noise) == noise
                            if diagnostics and 'scores' in pool:
                                spreads.append(float(np.ptp(pool['scores'])))
                            if j == 0:
                                pool_hash = str(pool['candidate_sha256'])
                                initial_candidate_pool_match = pools.setdefault(seed, pool_hash) == pool_hash
                                if not diagnostics or label in MODES:
                                    assert initial_candidate_pool_match
                            if mode == 'random':
                                assert int(pool['selected']) == random_selection_index(seed, j)
                with torch.inference_mode():
                    tensor = torch.as_tensor(state[1:], dtype=torch.float32)
                    inputs = torch.cat((torch.from_numpy(feat[1:]), (tensor - norm['state_mean']) / norm['state_scale']), dim=1)
                    rewards = disc(inputs).flatten().sigmoid().numpy().astype(float)
                assert np.isfinite(rewards).all() and len(rewards) == count
                ret = float(rewards @ (.9 ** np.arange(count)))
                cohorts[label].append(dict(scene_seed=seed, success=ep['success'], rollout_steps=steps,
                    queries=count, rewards=rewards.tolist(), discounted_return=ret, geometry=gps,
                    low_motion_fraction=motion, failure=failure(gps, ep['success'])))
                if diagnostics:
                    cohorts[label][-1].update(candidate_q_spreads=spreads,
                                              initial_observation_match=initial_observation_match,
                                              initial_candidate_pool_match=initial_candidate_pool_match)
    assert len(keys) == len(pools) == len(batch_indices) * 10
    return cohorts

def summarize(cohorts):
    s = summarize_success(cohorts)
    vectors = {m: np.asarray([int(r['success']) for r in rows]) for m, rows in cohorts.items()}
    s['min_minus_random'] = compare(vectors['min'], vectors['random'])
    for mode, rows in cohorts.items():
        returns = np.asarray([row['discounted_return'] for row in rows])
        motion = [row['low_motion_fraction'] for row in rows]
        g = [row['geometry'] for row in rows]
        s['success'][mode].update(return_mean=float(returns.mean()),
            return_ci95=compare(returns, np.zeros(len(rows)))['ci95'],
            success_ci95=compare(vectors[mode], np.zeros(len(rows)))['ci95'],
            low_motion_fraction=float(np.mean(motion)),
            total_steps=sum(r['rollout_steps'] for r in rows), total_queries=sum(r['queries'] for r in rows),
            both_lifted=sum(x['lift_count']==2 for x in g), any_placed=sum(x['any_placed'] for x in g),
            both_placed=sum(x['both_placed'] for x in g),
            terminal_mean_xy_error_m=float(np.mean([x['final_mean_xy_error_m'] for x in g])),
            terminal_placed_mean=float(np.mean([x['terminal_placed'] for x in g])),
            failures=dict(Counter(r['failure'] for r in rows if not r['success'])))
    s['discordant'] = dict(min_only=int(((vectors['min']==1)&(vectors['max']==0)).sum()),
                           max_only=int(((vectors['max']==1)&(vectors['min']==0)).sum()))
    return s

def render(s):
    oracle = read(HISTORY / 'MC_Q_ORACLE_BASELINE_METRICS.json')
    assert oracle['checkpoint_sha256'] == Q_HASH
    local = oracle['final']['macro']
    p = s['success']
    lines = ['# Shoes 历史 MC Q S10 完整轨迹闭环测评', '',
        '在 100 个独立场景上，每种策略均完成 100 条轨迹。真实成功以 RoboTwin 的官方双鞋摆放判据计。',
        '', '| 策略 | 成功数 / 100 | 真实成功率（95% CI） | 实际折扣回报（均值与 95% CI） | 平均步数 |',
        '|---|---:|---:|---:|---:|']
    for mode in MODES:
        r = p[mode]
        lo, hi = r['success_ci95']
        lret, hret = r['return_ci95']
        lines.append(f"| {LABEL[mode]} | {r['count']}/100 | {r['rate']:.0%} [{lo:.0%}, {hi:.0%}] | {r['return_mean']:.3f} [{lret:.3f}, {hret:.3f}] | {r['mean_episode_steps']:.1f} |")
    lines.extend(['', '## 配对增益', '', '| 比较 | 百分点 | 配对 95% CI（百分点） |','|---|---:|---:|'])
    for k, title in [('failure_selection_gain_max_vs_random','Max 相对 Random 的失败率增益'),
                     ('min_minus_random','Min 相对 Random 的成功率增益'),
                     ('min_minus_max_success_gap','Min−Max 成功率差')]:
        r = s[k]
        low, high = r['ci95']
        lines.append(f"| {title} | {100*r['estimate']:+.1f} | [{100*low:+.1f}, {100*high:+.1f}] |")
    lines.extend(['', f"同场景中，仅 Min 成功 {s['discordant']['min_only']} 次，仅 Max 成功 {s['discordant']['max_only']} 次。区间沿用 Cup 的 percentile bootstrap，以场景为重采样单位，10,000 次，随机种子 42。",
        '', '## 任务进度、运动与失败模式', '',
        '| 策略 | 两鞋都曾抬起 | 至少一鞋曾就位 | 两鞋曾同时就位 | 终点平均就位鞋数 | 终点平均水平偏差 | 低运动步占比 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for mode in MODES:
        r = p[mode]
        lines.append(f"| {LABEL[mode]} | {r['both_lifted']}/100 | {r['any_placed']}/100 | {r['both_placed']}/100 | {r['terminal_placed_mean']:.2f}/2 | {100*r['terminal_mean_xy_error_m']:.1f} cm | {r['low_motion_fraction']:.1%} |")
    lines.extend(['', '抬起要求鞋相对初始高度增加超过 4 cm。就位要求该鞋同时满足官方水平位置、高度、四元数朝向容差。官方成功还要求两爪均松开。每个物理步记录鞋姿和关节状态，按 Cup 口径计算 12 个手臂关节位移 RMS 小于 1 mrad 的步比例，再对 episode 等权平均。',
                  '', '| 失败轨迹分类（条） | Native | Random | Max | Min |', '|---|---:|---:|---:|---:|'])
    for name in sorted(set().union(*(r['failures'] for r in p.values()))):
        lines.append('| ' + name + ' | ' + ' | '.join(str(p[m]['failures'].get(name,0)) for m in MODES) + ' |')
    lines.extend(['', '每条失败轨迹归入一类。先按抬鞋数量分组。两鞋都抬起时，依次检查平面位置、朝向、高度和松爪。这些是轨迹中观察到的现象。',
                  '', '## 局部 Oracle 与整条轨迹', ''])
    pairs = [('failure_selection_gain_max_vs_random', local['failure_selection_gain'], 'Max 失败选择增益'),
             ('min_minus_random', local['random_failure_rate']-local['min_failure_rate'], 'Min 成功增益'),
             ('min_minus_max_success_gap', local['max_minus_min_failure'], 'Min−Max 成功率差')]
    for k, ref, label in pairs:
        val = s[k]
        lo, hi = val['ci95']
        conclusion = ('闭环数据支持同方向增益' if lo > 0 else '闭环区间全在零以下，方向相反'
                      if hi < 0 else '闭环区间包含零，这批场景不足以确认同方向增益')
        lines.append(f"- {label}在历史 final Oracle 中为 {100*ref:+.2f} 个百分点，在本轮闭环中为 {100*val['estimate']:+.1f} 个百分点。{conclusion}。")
    lines.extend(['', '历史 final Oracle 在 4 个锚点各比较 32 个候选，每个候选有 8 次后续采样，Random 取池平均。本轮 Random 每次均匀抽一个候选，Max 和 Min 沿各自到达的状态持续重选。两组实验的场景和估计对象不同。',
                  '', '## 实验与复核', '',
                  '锁定模型为 mc/D100/seed2042/step5000。使用 Shoes 的 4999 步 H10 SFT actor。从 seed 620000 依次取最先通过初始化和观测检查的 100 个场景，四组共享基于该场景实际鞋款生成的 seen 指令。每条轨迹以官方成功或 600 个物理步为终点。Native 使用原生单样本。Random、Max、Min 每次决策从 H=10 的 32 个候选中选一条。初始观测、三个候选组的首池及共享决策编号的噪声哈希均已核对。状态分叉后各组从自己的实时观测生成动作。',
                  '', 'Q 越高表示预测累计失败倾向越高。实际逐轨迹回报为 G₀ = Σₜ 0.9ᵗ sigmoid(D(sₜ₊₁))，包含末次动作实际到达的终止状态。表中回报为各轨迹 G₀ 的等权平均。每次选中的动作已同官方执行日志核对，Max 和 Min 逐次核对了 32 个 Q 分数的极值。',
                  '', '场景、权重和归一化记录见 [protocol.json](protocol.json) 与 [scenes.json](scenes.json)。统计见 [summary.json](summary.json)，逐场景的实际奖励与轨迹摘要见 [episodes.json](episodes.json)。完整物理步记录、候选池和官方日志位于 Ubuntu 的 ' + str(OUT) + '。'])
    parity = read(REPORT / 'score_parity.json')
    matched = sum(int(a['live_max_agrees']) + int(a['live_min_agrees']) for a in parity['anchors'])
    lines.extend(['', f"历史锚点复核覆盖 {parity['candidates']} 个候选。基于历史批处理特征重算的最大绝对误差为 {parity['archive_max_abs_error']:.2e}。在线单帧编码与归档分数的最大绝对差为 {parity['live_max_abs_error']:.4f}，极值索引吻合 {matched}/24。详见 [score_parity.json](score_parity.json)。"])
    return '\n'.join(lines) + '\n'

if __name__ == '__main__':
    cohorts = audit()
    summary = summarize(cohorts)
    write(REPORT / 'episodes.json', cohorts)
    write(REPORT / 'summary.json', summary)
    (REPORT / 'REPORT.md').write_text(render(summary))
    print('Verified all 400 Shoes trajectories and wrote report.', flush=True)
