# Shoes MC Q 与打乱专家距离的离线消融

[研究结论](研究结论.md) · [四张主表与机制诊断](TABLES.md) · [逐 seed、逐场景和逐一剔除](ANCHORS.md)

## 固定 10k 主结果

| 模型 | Dev ρ(Q,D) | Dev ρ(Q,F) | Dev FSG | Dev Max−Min | Final ρ(Q,D) | Final ρ(Q,F) | Final FSG | Final Max−Min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 历史 MC 5k | 0.088 | 0.005 | 8.105 | 6.250 | 0.284 | 0.052 | 7.617 | 12.500 |
| Matched MC 10k | 0.036 ± 0.139 | -0.003 ± 0.058 | 3.418 ± 1.562 | 2.604 ± 1.804 | 0.288 ± 0.004 | 0.028 ± 0.026 | 6.576 ± 1.804 | 12.500 ± 0.000 |
| 真实 EGR− | 0.002 ± 0.034 | 0.059 ± 0.046 | 14.355 ± 5.634 | 9.375 ± 8.119 | 0.284 ± 0.010 | 0.360 ± 0.012 | 4.492 ± 0.000 | 1.042 ± 7.217 |
| 真实 EGR+ | 0.142 ± 0.003 | -0.026 ± 0.045 | 4.980 ± 1.562 | -1.042 ± 3.253 | -0.016 ± 0.169 | -0.300 ± 0.120 | -5.924 ± 1.804 | -6.250 ± 8.268 |
| 完全打乱 EGR− | 0.114 ± 0.082 | -0.012 ± 0.043 | 8.105 ± 4.134 | 4.167 ± 5.023 | 0.277 ± 0.016 | 0.007 ± 0.061 | 4.492 ± 0.000 | 2.083 ± 6.505 |
| 完全打乱 EGR+ | 0.127 ± 0.011 | -0.028 ± 0.015 | 7.064 ± 4.774 | -2.083 ± 9.155 | 0.261 ± 0.003 | 0.056 ± 0.073 | 4.492 ± 0.000 | 7.292 ± 9.021 |
| 保留专家 EGR− | 0.113 ± 0.066 | -0.001 ± 0.020 | 4.460 ± 6.315 | 0.000 ± 8.119 | 0.267 ± 0.017 | 0.066 ± 0.093 | 3.451 ± 4.774 | 2.083 ± 10.975 |
| 保留专家 EGR+ | 0.158 ± 0.011 | 0.005 ± 0.037 | 6.543 ± 2.706 | 2.604 ± 3.608 | 0.276 ± 0.013 | 0.001 ± 0.041 | 5.534 ± 1.804 | 7.292 ± 9.547 |

## 实验口径

历史 MC 5k 只作单 seed 参照。其余七种方法各有 3 个训练 seed。真实 EGR 与 MC-only 权重直接复用，12 次新训练固定 λ=0.1，每次仅改变训练集专家 observation 内的距离标签。全打乱和保留专家两种方法在每个 seed 内的候选相对次序使用同一随机源耦合，EGR− 和 EGR+ 的标签完全相同。每个新模型的留出几何诊断均取原始真实距离。

12 个 Oracle 场景共享 384 个固定动作、3,072 条历史续跑。各 half 使用相同的 learned-Q 排序。Q-D 是判别器折扣回报，Q-F 是经验失败率。数值越大的原始 Q 表示预计累计失败倾向越高。两个集合各自宏平均，未用 Final 选择模型。

## 图表

![Failure selection gain over random · dots are training seeds](figures/01_fsg.png)

![Within-anchor raw Q ranking](figures/02_correlations.png)

![Top-K failure selection](figures/03_topk.png)

![Paired FSG differences by scene](figures/04_anchor.png)

![Same learned actions in two continuation halves](figures/05_halves.png)

![Rank of the expert action on true holdout geometry](figures/06_expert_rank.png)

![True pairwise geometry on expert holdout states](figures/07_geometry.png)

![MC fitting across checkpoints](figures/08_rmse.png)

![Assigned geometry versus MC gradient](figures/09_gradient.png)

![Within-state Q range normalized by fixed train-return SD](figures/10_spread.png)

## 可复现材料

[运行命令](REPRODUCE.md) · [排列和校验哈希](SHUFFLE_MANIFEST.json) · [checkpoint 清单](CHECKPOINT_MANIFEST.json) · [逐候选原始分数](scores/) · [训练日志](logs/) · [拟合、校准和梯度](FIT_AND_GRADIENTS.json) · [配对差值](PAIRED.json) · [资源统计](RESOURCE_MANIFEST.json)
