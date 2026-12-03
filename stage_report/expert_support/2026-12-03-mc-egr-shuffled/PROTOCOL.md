# MC Q + Shuffled EGR：几何监督机制消融实验

## 1. 研究背景

请在 JG 服务器上继续执行 MC Q + EGR 的机制研究。

参考上一轮实验报告：

https://github.com/ruio248/robotwin-hil/blob/0dda451/stage_report/expert_support/2026-12-03-mc-egr-mechanism/研究结论.md

实验目录：

`stage_report/expert_support/2026-12-03-mc-egr-mechanism/`

目前已有结果：

| Method | Dev FSG | Final FSG | Dev ρ(Q-F) | Final ρ(Q-F) |
|---|---:|---:|---:|---:|
| Historical MC Q S10 | +8.11 pp | +7.62 pp | 0.005 | 0.052 |
| Matched MC-only 10k | +3.42 pp | +6.58 pp | -0.003 | 0.028 |
| EGR− λ=0.1 | +14.36 pp | +4.49 pp | 0.059 | 0.360 |
| EGR+ λ=0.1 | +4.98 pp | -5.92 pp | -0.026 | -0.300 |

其中 EGR− 鼓励距离专家越近的动作获得越高的 Q，而 EGR+ 鼓励距离专家越远的动作获得越高的 Q。

由于当前 MC Q 学习的是累计失败倾向奖励，理论直觉上 EGR+ 应该更合理，但实际实验结果恰好相反。

另外，已有实验发现：

- EGR− 没有明显缓解 MC Q 的过拟合；
- EGR+ 的候选 Q spread 更大，但失败排序表现更差；
- 两种 EGR 在留出专家状态上的 Q–distance 相关性都较弱；
- EGR− 的 Top-4 和 Top-8 在 Development 和 Historical Final 上均表现出相对 MC-only 的改善。

因此，本轮需要研究：

**EGR− 的收益究竟来自真实专家几何信息，还是额外正则化、优化路径改变或其他隐式动作偏好？**

---

## 2. 服务器与实验约束

全部新增实验在 JG 上执行。

不要干扰 Ubuntu 当前正在进行的 Shoes MC Q S10 闭环测评。

首先核验上一轮实验代码、数据缓存、checkpoint 和服务器资源，优先复用现有实现。

本轮：

- 不重新训练 Actor；
- 不重新训练判别器；
- 不重新生成 SFT 候选动作；
- 不新增环境 rollout；
- 不新增 Oracle anchor；
- 不修改 Oracle 标签；
- 不进行新的 λ 搜索；
- 不引入 Failure Q 或 Full Model。

所有确定的实验串行执行，不需要逐阶段等待用户确认。

---

## 3. 固定实验资产

| Configuration | Setting |
|---|---|
| Task | place_dual_shoes |
| MC Training Dataset | D100 |
| MC Train / Validation Episodes | 90 / 10 |
| MC Train / Validation Chunks | 3861 / 409 |
| Expert Train / Validation Episodes | 50 / 20 |
| Expert Train Observations | 1117 |
| Expert Validation Observations | 436 |
| Candidate Number | K32 + 1 Expert |
| Action Horizon | H10 |
| Stride | S10 |
| Gamma | 0.9 |
| Geometry Weight | 0.1 |
| Training Steps | 10000 |
| Training Seeds | 1042, 2042, 3042 |

上述配置必须与现有 manifest 核验。

复用三个 matched MC-only、EGR− 和 EGR+ checkpoint。

保持网络结构、初始化协议、optimizer、学习率、batch size、归一化、MC targets 和数据划分不变。

---

## 4. Phase 1：构造 Shuffled EGR 数据

### 4.1 原始专家几何数据

对于每个专家状态：

\[
\mathcal D_{\mathrm{geo}}(s)
=
\{s,A_0,A_1,\ldots,A_{32},
d_0,d_1,\ldots,d_{32}\}
\]

其中：

- \(A_0=A^E\) 为专家动作；
- \(A_1,\ldots,A_{32}\) 为冻结 SFT 生成的候选动作；
- \(d_0=0\)；
- \(d_i\) 为归一化后的专家动作距离。

原始距离：

\[
d_i=\frac{1}{H}
\sum_{h=1}^{H}
\left\|
\frac{a_{i,h}-a_h^E}{\sigma}
\right\|_2^2
\]

原始 EGR 使用真实动作与距离之间的对应关系。

### 4.2 Shuffled EGR：完全打乱

在每个状态内部生成固定随机排列：

\[
p_s\sim\operatorname{Permutation}(33)
\]

构造：

\[
\widetilde d_i=d_{p_s(i)}
\]

保持 observation 和所有 action chunk 完全不变，仅打乱动作与距离标签之间的对应关系。

注意：

- 不打乱不同状态之间的数据；
- 不打乱 D100 MC return；
- 不修改真实动作张量；
- 不改变距离数值分布；
- 不改变同状态候选数量；
- 不改变正距离差分布和有效 pair 数量；
- 使用原来的距离 margin δ；
- 包括专家动作在内的33个距离标签均参与打乱。

该设置用于破坏真实专家几何结构，同时保留 ranking loss 的计算形式和监督规模。

### 4.3 Expert-Preserved Shuffled EGR

增加第二种打乱方式。

保留专家动作的距离标签：

\[
\widetilde d_0=0
\]

仅对32个 SFT 候选动作对应的距离进行随机排列：

\[
\widetilde d_i=d_{p_s(i)},
\quad i=1,\ldots,32
\]

这样：

- 专家动作仍然是距离为零的参考动作；
- 专家与候选动作之间的几何排序方向基本保留；
- SFT 候选动作彼此之间的真实几何排序被破坏。

这一对照用于判断收益究竟来自专家参考动作，还是候选动作之间的细粒度几何结构。

### 4.4 随机性控制

每个专家 observation 的 permutation 在训练开始前生成并冻结。

不要每次 gradient update 重新打乱距离。

使用独立 shuffle RNG，不影响模型初始化和 minibatch sampling RNG。

对于同一个 training seed，EGR+ 和 EGR− 使用完全相同的 permutation。

三个 training seed 使用预先固定的不同 shuffle seed，避免结果完全依赖某一份随机排列。

保存 permutation manifest 及 hash，保证结果可复现。

---

## 5. Phase 2：训练实验分组

| Method | Geometry Direction | Distance Labels | Status |
|---|---|---|---|
| Historical MC Q S10 | None | None | Existing |
| Matched MC-only | None | None | Existing |
| EGR− | Negative | True Distance | Existing |
| EGR+ | Positive | True Distance | Existing |
| Shuffled EGR− | Negative | Full Shuffle | New |
| Shuffled EGR+ | Positive | Full Shuffle | New |
| Expert-Preserved Shuffled EGR− | Negative | Candidate Shuffle | New |
| Expert-Preserved Shuffled EGR+ | Positive | Candidate Shuffle | New |

新增4种配置，每种3个 training seed，共12次训练。

全部使用 λ=0.1。

### EGR−

\[
\mathcal L_{\mathrm{geo}}^{-}
=
\mathbb E_{\widetilde d_i-\widetilde d_j>\delta}
[
\operatorname{softplus}(Q_i-Q_j)
]
\]

### EGR+

\[
\mathcal L_{\mathrm{geo}}^{+}
=
\mathbb E_{\widetilde d_i-\widetilde d_j>\delta}
[
\operatorname{softplus}(Q_j-Q_i)
]
\]

总训练目标：

\[
\mathcal L_Q=
\mathcal L_{\mathrm{MC}}
+0.1\mathcal L_{\mathrm{geo}}
\]

每次 update 保持：

- 256 个实际执行的 D100 transition；
- 32 个专家 observation；
- 每个专家 observation 包含33个动作。

保存1k、3k、5k、10k checkpoint。

主要比较固定10k checkpoint，不根据 Oracle 结果事后选择模型。

如果现有实现无法保证新旧实验的训练协议一致，则补充必要的 matched controls。

---

## 6. Phase 3：数据与实现正确性检查

正式训练前验证：

1. 原始动作张量完全没有变化。
2. MC return 完全没有变化。
3. 打乱前后每个 observation 的距离 multiset 完全一致。
4. 有效 pair 数量完全一致。
5. Expert-Preserved Shuffle 中专家距离始终为0。
6. 完全打乱确实破坏了真实动作与距离之间的对应关系。
7. EGR+ 和 EGR− 使用相同的随机排列。
8. 所有训练配置的数据划分、训练预算和 loss weight 一致。
9. Geometry validation 使用真实留出专家距离进行主要评价。

增加必要单元测试。

不要因为 shuffled geometry training loss 很低，就声称模型学习到了真实专家几何关系。

---

## 7. Phase 4：统一 Oracle Benchmark

复用已有：

- 8 Development anchors；
- 4 Historical Final anchors；
- 每个 anchor 32个固定候选动作；
- 每个动作8次真实 continuation。

### Table 1：主要结果

| Method | Dev ρ(Q-D) | Dev ρ(Q-F) | Dev FSG | Dev Max−Min | Final ρ(Q-D) | Final ρ(Q-F) | Final FSG | Final Max−Min |
|---|---|---|---|---|---|---|---|---|
| Historical MC Q S10 | | | | | | | | |
| Matched MC-only | | | | | | | | |
| EGR− | | | | | | | | |
| EGR+ | | | | | | | | |
| Shuffled EGR− | | | | | | | | |
| Shuffled EGR+ | | | | | | | | |
| Expert-Preserved Shuffled EGR− | | | | | | | | |
| Expert-Preserved Shuffled EGR+ | | | | | | | | |

报告三个 seed 的 mean ± std，以及逐 seed、逐 anchor 结果。

保留原始 Q 分数方向：Q 越高代表预期累计失败倾向越高。

### Table 2：Top-K Selection

分别评价：

- Top-1；
- Top-4；
- Top-8；
- Bottom-1；
- Bottom-4；
- Bottom-8。

定义：

\[
\mathrm{FSG@K}=
\frac1K\sum_{i\in\mathrm{TopK}(Q)}
\widehat Q_F(s,A_i)
-
\frac1N\sum_{i=1}^{N}\widehat Q_F(s,A_i)
\]

重点判断真实 EGR− 的 Top-K 优势是否会在距离打乱后消失。

### Table 3：Continuation Split-Half Stability

复用已有两个独立的4次 continuation 分组。

保持 Learned Q 选择固定，分别评价两个分组的：

- FSG@1；
- FSG@4；
- FSG@8；
- Max−Min；
- Spearman 相关性。

不能根据 continuation group 重新选择 Learned Q checkpoint 或动作。

### Table 4：Paired Improvement

重点比较：

1. EGR− vs. MC-only；
2. Shuffled EGR− vs. MC-only；
3. EGR− vs. Shuffled EGR−；
4. EGR− vs. Expert-Preserved Shuffled EGR−；
5. Expert-Preserved Shuffled EGR− vs. Full Shuffled EGR−。

EGR+ 同样进行对应比较。

报告逐 anchor、逐 training seed 的配对差值，并进行 leave-one-anchor-out 分析，尤其关注历史 anchor 430002 对整体收益的影响。

Historical Final 只有4个场景，其中仅2个具有非恒定失败概率。不得把不同训练 seed 当作新的独立场景。

---

## 8. Phase 5：分析 EGR 的优化机制

### 8.1 MC 拟合与泛化

统计：

- Training RMSE；
- Validation RMSE；
- Validation−Training RMSE；
- Action R²；
- MC return calibration。

判断打乱后的 EGR 是否也能改变 MC Q 的泛化表现。

### 8.2 动作敏感性

统计：

- Candidate Q Std；
- Candidate Q Range；
- Normalized Q Range；
- Action-centered variance；
- Action gradient norm；
- 候选评分四分位与真实失败率关系。

不能将 Q spread 增大直接解释为性能改善。

### 8.3 真实专家几何关系

在留出的20条专家轨迹上，所有模型统一使用真实专家距离，计算：

\[
\rho_{\mathrm{geo}}
=
\operatorname{Spearman}(Q(s,A_i),d_i)
\]

同时统计：

- 专家动作的 Q 排名；
- 真实距离 pairwise ranking accuracy；
- 候选动作之间的排序准确率；
- 专家与候选动作之间的排序准确率。

将最后两项分开报告，用于区分专家参考作用和细粒度几何作用。

### 8.4 梯度分析

使用固定诊断 minibatch，统计：

\[
g_{\mathrm{MC}}=\nabla_\theta\mathcal L_{\mathrm{MC}}
\]

\[
g_{\mathrm{geo}}=\nabla_\theta\mathcal L_{\mathrm{geo}}
\]

以及：

\[
\cos(g_{\mathrm{MC}},g_{\mathrm{geo}})
\]

比较：

- MC gradient norm；
- Geometry gradient norm；
- Weighted geometry gradient norm；
- Gradient cosine similarity；
- 不同训练阶段的变化。

重点判断随机排序约束与真实排序约束是否具有不同的优化行为。

---

## 9. 实验结论判定逻辑

### 情况 A：完全打乱后收益明显消失

如果真实 EGR− 明显优于完全打乱版本，并且改善能够跨 seed、anchor、continuation group 保持，则说明真实几何结构可能提供了有价值的信息。

### 情况 B：打乱后仍然获得相近收益

说明当前实验不能证明真实专家几何关系具有不可替代性。

应考虑一般性正则化、优化路径改变、随机排序约束等解释。

不能直接声称 EGR 通过正确专家先验改善了 Q。

### 情况 C：保留专家参考后收益仍在，但完全打乱后消失

说明专家参考动作可能发挥了重要作用，而候选动作之间的精细距离排序可能不是必要条件。

可以考虑进一步研究更简单的 expert-versus-policy ranking objective。

### 情况 D：只有真实 EGR− 有效，EGR+ 和打乱版本均无效

说明几何方向与真实几何结构的组合可能十分重要。

但这不意味着真实环境中越接近专家的动作一定越容易失败，因为几何监督和实际风险评价发生在不同状态分布上。

### 情况 E：所有方法结果仍然不稳定

说明现有 Oracle 的规模和噪声可能不足以区分机制。

如实报告，不继续无目的增加超参数。

注意：完全随机的 pairwise 排序监督在期望上可能倾向于压缩 Q 差异，而真实 EGR 具有结构化的梯度方向。因此，即使 shuffled controls 无效，也不能据此完全排除一般正则化或优化路径变化的作用。

---

## 10. 闭环实验与资源限制

本轮只新增离线 critic 训练和 Oracle 分析。

不要自动对所有 shuffled 模型进行闭环测评。

上一轮 JG 的跨机器一致性检查因 RGB 渲染差异及 OIDN CUDA 错误未通过。

保留现有 Phase 6 gate，不得为了启动实验而擅自放宽阈值，也不得直接将不可比较的 JG 和 Ubuntu 结果合并。

如有必要，可以检查环境问题，但不要修改 Ubuntu 正在运行的实验。

---

## 11. 最终交付

新建独立目录：

`stage_report/expert_support/2026-12-03-mc-egr-shuffled/`

保存：

- PROTOCOL.md；
- REPORT.md；
- 研究结论.md；
- TABLES.md；
- ANCHORS.md；
- SHUFFLE_MANIFEST.json；
- CHECKPOINT_MANIFEST.json；
- FIT_AND_GRADIENTS.json；
- RESOURCE_MANIFEST.json；
- 原始 Oracle candidate scores；
- 训练日志；
- 可视化图片；
- REPRODUCE.md。

主要图片包括：

1. True EGR vs. Shuffled EGR FSG；
2. Q-D / Q-F correlation；
3. Top-K selection gain；
4. Per-anchor paired improvement；
5. Continuation split-half stability；
6. Expert action rank；
7. True geometry ranking accuracy；
8. Training / Validation RMSE；
9. Gradient cosine similarity；
10. Candidate Q spread。

最终报告必须重点回答：

- 真实专家几何信息是否具有不可替代的作用？
- EGR− 的收益在打乱排序后是否仍然存在？
- 保留专家参考动作是否足够？
- 为什么 EGR− 比 EGR+ 更有效？
- 当前证据支持哪些机制，又不能排除哪些机制？
- 是否值得继续研究更复杂的几何监督？

所有结果提交到独立分支或延续当前实验分支，不自动 merge 到 main，不覆盖历史结果。

请直接开始在 JG 执行上述12次训练及统一评估，而不是只提供实施计划。