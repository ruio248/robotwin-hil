# Oracle Q-F 与失败选择：冻结分支离线分析

本分析仅读取已经完成的 3072 条分支、原候选池和已保存的 Q 评分；没有运行模拟器或训练模型。
锁定模型为 `mc/D100/seed2042/step5000`，历史对照为 `historical_sarsa/step3000`。
每个候选的 Q-D 为 8 次折扣回报的平均，Q-F 为 8 次失败指示变量的平均。

## 指标口径

Random 是对同一 anchor 的 32 个候选均匀抽样，其经验失败概率取 32 个 Q-F 的平均；其他方法选分数最大候选，完全相同时取最小候选索引。
Failure Selection Gain = 被选候选的经验 Q-F − Random 的经验 Q-F。正值表示选到了更高经验失败率的候选。
相关系数在每个 anchor 的 32 个候选间计算；表中取有效 anchor 的等权平均。Q-F 恒定时相关系数记为 undefined，失败概率和增益仍保留。

## Development 与 Final 分别汇总

| Split | Anchors | Q-D vs Q-F Pearson / Spearman | MC Q vs Q-F Pearson / Spearman | SARSA Q vs Q-F Pearson / Spearman | Q-F 恒定 anchor |
| --- | ---: | ---: | ---: | ---: | --- |
| development | 8 | 0.541 / 0.535 (n=7) | 0.028 / 0.005 (n=7) | -0.071 / -0.098 (n=7) | 430008 |
| final | 4 | 0.819 / 0.772 (n=2) | 0.116 / 0.052 (n=2) | -0.175 / -0.156 (n=2) | 430013, 430014 |

## 选择方式的经验失败概率与相对 Random 的增益

| Split | 方法 | 经验失败概率 | Failure Selection Gain |
| --- | --- | ---: | ---: |
| development | Random (uniform expectation) | 0.747 | +0.000 |
| development | Oracle Max-Q-D | 0.906 | +0.159 |
| development | Oracle Max-Q-F | 0.953 | +0.206 |
| development | Learned MC Max-Q | 0.828 | +0.081 |
| development | Historical SARSA Max-Q | 0.797 | +0.050 |
| final | Random (uniform expectation) | 0.768 | +0.000 |
| final | Oracle Max-Q-D | 0.844 | +0.076 |
| final | Oracle Max-Q-F | 0.875 | +0.107 |
| final | Learned MC Max-Q | 0.844 | +0.076 |
| final | Historical SARSA Max-Q | 0.844 | +0.076 |

Final 的固定 MC Max-Q 和历史 SARSA Max-Q 在这 4 个 anchor 上选中的候选，经验失败概率宏平均同为 0.844；MC Q 虽改善了对 Q-D 的离线排序，这里没有显示出相对历史 SARSA 的额外失败选择增益。Final 只有 2 个 Q-F 非恒定 anchor，不能据此推断一般场景的效果。

## 逐 anchor 结果

| Split | Seed | Q-D/Q-F r, ρ | MC/Q-F r, ρ | SARSA/Q-F r, ρ | Random | Oracle-D | Oracle-F | MC | SARSA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| development | 430002 | 0.494, 0.484 | -0.247, -0.204 | -0.322, -0.281 | 0.645 | 0.875 | 1.000 | 0.500 | 0.500 |
| development | 430003 | 0.366, 0.367 | 0.038, 0.047 | -0.247, -0.223 | 0.746 | 0.750 | 1.000 | 0.875 | 0.625 |
| development | 430004 | 0.521, 0.546 | 0.233, 0.231 | -0.217, -0.216 | 0.879 | 1.000 | 1.000 | 1.000 | 1.000 |
| development | 430005 | 0.919, 0.898 | -0.091, -0.074 | 0.276, 0.289 | 0.383 | 0.625 | 0.625 | 0.375 | 0.375 |
| development | 430006 | 0.055, 0.068 | -0.014, 0.029 | -0.061, -0.068 | 0.996 | 1.000 | 1.000 | 1.000 | 1.000 |
| development | 430007 | 0.957, 0.899 | 0.337, 0.129 | 0.223, -0.030 | 0.352 | 1.000 | 1.000 | 0.875 | 0.875 |
| development | 430008 | undefined, undefined | undefined, undefined | undefined, undefined | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| development | 430009 | 0.477, 0.482 | -0.063, -0.123 | -0.147, -0.160 | 0.977 | 1.000 | 1.000 | 1.000 | 1.000 |
| final | 430010 | 0.713, 0.703 | -0.276, -0.316 | -0.229, -0.199 | 0.273 | 0.375 | 0.500 | 0.375 | 0.375 |
| final | 430012 | 0.925, 0.841 | 0.508, 0.420 | -0.120, -0.114 | 0.797 | 1.000 | 1.000 | 1.000 | 1.000 |
| final | 430013 | undefined, undefined | undefined, undefined | undefined, undefined | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| final | 430014 | undefined, undefined | undefined, undefined | undefined, undefined | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## 解释边界

Oracle Max-Q-F 在用于评价的同一批 8 次续跑上挑选经验 Q-F 最大值，存在明显的同数据选择乐观偏差；Oracle Max-Q-D 也用同一批续跑的回报选候选，然后用这些续跑的失败结果评价，属于同数据分析。Max-Q-F 是同数据的经验上界，Max-Q-D 是同数据诊断；它们不是可直接部署方法的无偏闭环效果。
Learned MC Q 与历史 SARSA Q 的候选分数在本次 Q-F 统计前已经固定；Final anchor 没有参与选模，所以 Final 上的固定 Q 选择没有上述逐候选挑最大同数据 Q-F 偏差。Development anchor 曾参与 MC 模型选择，Development 指标仍可能偏乐观。
所有经验失败概率仅有每候选 8 次续跑，分辨率为 0.125；逐 anchor 相关和选择增益会受 Monte Carlo 噪声影响。

![Learned MC Q vs Oracle Q-F](learned_mc_q_vs_oracle_q_f.png)

完整 32 候选评分、逐次回报和失败指示见 `candidate_scores.json`；源文件哈希见 `source_manifest.json`。

复现时需提供原始 3072 条 Oracle 分支及评估文件。将 `ORACLE_BENCHMARK_BASE` 设为原 Benchmark 输出目录，然后运行 `python analyze.py` 和 `python verify.py`；未设置时脚本使用原本相邻的本地输出目录。GitHub 报告只保存候选级汇总与源文件哈希，不包含原始分支文件。
