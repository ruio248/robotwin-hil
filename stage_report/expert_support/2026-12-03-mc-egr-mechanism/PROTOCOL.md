# MC Q + EGR 改进与机制分析 — JG 实验执行计划

## 1. 研究背景与核心目标

当前 Active Enhanced Sampling 方向已经完成 Phase 1–7 实验，完整报告位于：

https://github.com/ruio248/robotwin-hil/pull/1

重点参考：

`stage_report/expert_support/2026-12-03-active-enhanced-sampling/`

目前最值得关注的方法是 MC Q + EGR，其相对于匹配的 MC Q 10k 基线表现如下：

| Metric | MC Q 10k | MC Q + EGR |
|---|---:|---:|
| Dev FSG | +3.4 pp | +14.4 pp |
| Dev Max−Min | +2.6 pp | +9.4 pp |
| Dev ρ(Q-F) | -0.003 | 0.060 |
| Final ρ(Q-F) | 0.028 | 0.360 |
| Final FSG | +6.6 pp | +4.5 pp |
| Final Max−Min | +12.5 pp | +1.0 pp |
| Dev ρ(Q-D) | 0.036 | 0.002 |
| Final ρ(Q-D) | 0.288 | 0.284 |

这些结果说明 MC Q + EGR 在部分指标上出现明显改善，但尚未建立稳定的泛化优势。

本轮需要进一步研究：

1. EGR 的约束方向对 Q 学习有什么影响？
2. EGR 权重如何影响动作排序能力？
3. 专家动作与 SFT 动作是否存在物理时间尺度不一致？
4. EGR 的改善究竟来自专家风险先验、动作敏感性，还是一般性的正则化效果？
5. Oracle 局部选择改善能否转化为闭环引导能力？

本轮不继续扩展 SARSA、Advantage、Failure Q 或 Full Model 等其他方法。

---

## 2. 服务器安排与执行约束

### Ubuntu

目前正在执行 `place_dual_shoes` 的历史 MC Q S10 闭环实验：

- Native SFT；
- Random-32；
- MC Q S10 Max；
- MC Q S10 Min。

每组100 episodes，共400 episodes。

不要停止、修改、重启或干扰 Ubuntu 上正在运行的任务。

### JG

本轮新增实验全部优先在 JG 上执行。

首先检查：

- GPU 空闲情况；
- CPU、内存和磁盘资源；
- 仓库版本；
- Python 环境；
- D100 数据是否完整；
- 专家 K32 cache 是否完整；
- Oracle Benchmark 是否完整；
- checkpoint 和归一化参数是否一致。

如果 JG 缺少必要数据，从已有实验归档同步必要文件，并检查 SHA-256、数据完整性和路径映射。

不得修改源数据或覆盖已有实验结果。

本轮所有离线实验按阶段自动串行推进，不需要逐阶段等待用户确认。前一阶段结果不理想，也继续完成后续已确定的消融。

---

## 3. Phase 0：冻结资产与实现审计

### 3.1 固定数据及模型

使用 `place_dual_shoes`，不切换到 Cup。

固定以下资产：

| Configuration | Setting |
|---|---|
| Task | place_dual_shoes |
| Rollout Dataset | D100 |
| Training Episodes | 90 |
| Validation Episodes | 10 |
| Training Chunks | 3,861 |
| Validation Chunks | 409 |
| Expert Training Episodes | 50 |
| Expert Validation Episodes | 20 |
| Expert Training Observations | 1,117 |
| Expert Validation Observations | 436 |
| Candidate Number | K32 |
| Action Horizon | H10 |
| Stride | S10 |
| Gamma | 0.9 |
| Training Steps | 10,000 |
| Training Seeds | 1042 / 2042 / 3042 |

上述数量是历史报告记录，必须根据实际 manifest 核验。

保留已有历史 MC Q S10：

`mc/D100/seed2042/step5000`

保留三个 matched MC-only 10k checkpoint，以及当前 MC Q + EGR 的三个 checkpoint。

### 3.2 核验 EGR 符号

重点检查：

- `joint_training.py`
- `geometry.py`
- `geometry_data.py`
- `geometry_training.py`
- `train_supervised_egr.py`
- `build_geometry_cache.py`

当前代码中：

```python
scores = -score_candidate_sets(model, ...)
geometry_loss = reverse_geometry_loss(
    scores, geometry_batch["distances"], delta
)
```

而 Shoes 原始 MC reward 为：

\[
r_D(s')=\operatorname{sigmoid}(D(s'))
\]

D 是失败倾向判别器，因此 MC Q 越大表示预期累计失败倾向越高，而不是传统意义上的任务成功价值越高。

必须统一以下定义：

- Raw MC Q：数值越高，预期累计失败倾向越高；
- Max Q：主动探索高累计失败倾向的动作；
- Min Q：选择低累计失败倾向的动作；
- FSG 为正：选中的动作经验失败率高于 Random。

注意，累计失败倾向不等价于真实任务失败概率，不能混淆 Q-D 和 Q-F。

---

## 4. Phase 1：EGR 正反方向消融

不要直接覆盖当前 MC Q + EGR 实现，而是增加可配置的 geometry direction。

建议使用：

```python
geometry_direction = "positive"  # or "negative"
```

### EGR+：原计划的风险方向

对于：

\[
d_i-d_j>\delta
\]

鼓励：

\[
Q(s,A_i)>Q(s,A_j)
\]

对应 loss：

\[
\mathcal L_{\mathrm{EGR+}}
=
\mathbb E[
\operatorname{softplus}(Q_j-Q_i)
]
\]

即距离专家更远的动作具有更高的风险评分。

### EGR−：当前已经完成实验的版本

鼓励：

\[
Q(s,A_i)<Q(s,A_j)
\]

对应 loss：

\[
\mathcal L_{\mathrm{EGR-}}
=
\mathbb E[
\operatorname{softplus}(Q_i-Q_j)
]
\]

保留当前版本，不能因为方向与原假设相反，就认定其结果无效。

### 实验分组

| Method | Geometry Direction | λ | Status |
|---|---|---:|---|
| Historical MC Q S10 5k | None | 0 | Existing |
| Matched MC Q 10k | None | 0 | Existing |
| MC Q + EGR− | Negative | 0.1 | Existing |
| MC Q + EGR+ | Positive | 0.1 | New |

新增 EGR+ 的三个训练 seed。

保持：

- D100 数据完全一致；
- 原始专家动作缓存完全一致；
- MC target 完全一致；
- 网络结构完全一致；
- optimizer 和 batch size 完全一致；
- 训练步数完全一致；
- 原始 distance margin 完全一致。

每次 update 使用：

- 256 个 D100 实际执行 transition；
- 32 个专家状态；
- 每个专家状态包含1个专家动作和32个 SFT 候选动作。

训练目标：

\[
\mathcal L_Q
=
\mathcal L_{\mathrm{MC}}
+
\lambda_g\mathcal L_{\mathrm{EGR}}
\]

增加单元测试，使用人工构造的两个动作验证 EGR+ 和 EGR− 的 gradient direction 确实相反。

同时检查 EGR− 与历史实现是否保持数值一致。

---

## 5. Phase 2：EGR 权重消融

当前只测试了 λ=0.1，需要研究几何监督强度对 Q 的影响。

执行以下固定网格：

| λ | EGR− | EGR+ |
|---:|---|---|
| 0 | Shared MC Baseline | Shared MC Baseline |
| 0.01 | Train | Train |
| 0.1 | Existing | Phase 1 |
| 0.5 | Train | Train |
| 1.0 | Train | Train |

每个配置训练三个 seed。

Phase 1 和 Phase 2 合计新增7种配置，共21次训练。历史结果满足协议一致性时直接复用，不重复训练。

### 保存 Checkpoint

每个模型保存：

- step 1000；
- step 3000；
- step 5000；
- step 10000。

固定 step10000 作为主要消融结果，其他 checkpoint 用于训练动态分析。

如果额外报告 early-stopping 结果，必须依据预先确定的 validation 指标选择，并与 fixed-step 主结果分开报告。

禁止根据 Historical Final 选择 λ、训练步数或随机种子。

### 记录训练信息

记录：

- MC training MSE；
- MC validation MSE；
- MC training/validation RMSE；
- Geometry training loss；
- Geometry validation loss；
- Geometry ranking accuracy；
- MC gradient norm；
- Geometry gradient norm；
- 加权后的 geometry gradient norm；
- 两项 loss 梯度的 cosine similarity；
- Total gradient norm。

重点分析：

\[
\cos(g_{\mathrm{MC}},g_{\mathrm{EGR}})
=
\frac{
g_{\mathrm{MC}}^\top g_{\mathrm{EGR}}
}{
\|g_{\mathrm{MC}}\|\|g_{\mathrm{EGR}}\|
}
\]

梯度统计优先在共享网络参数上计算，使用固定诊断 minibatch，定期记录即可，不必每个训练 step 都计算。

需要回答：

1. EGR 权重太小时，是否几乎没有影响？
2. EGR 权重增大是否改善同状态动作排序？
3. EGR 是否与 MC 回报监督产生梯度冲突？
4. 是否出现 Q spread 增大但 Oracle 排序恶化？
5. 是否存在稳定有效的 λ 范围，而不是某一个孤立最优点？

---

## 6. Phase 3：专家动作时间尺度审计

此前报告指出：

- 专家数据来源的视频帧率为15 Hz；
- SFT rollout 的物理控制频率为50 Hz；
- 两者均使用 H10 action chunk。

需要核验它们实际代表的物理动作时长是否一致。

不能仅根据视频 fps 就直接认定 expert action 是15 Hz。

首先检查原始数据生成代码：

1. 专家视频帧与机器人状态是否同步？
2. 原始专家 action array 的采样频率是多少？
3. 视频 frame index 和 action index 如何映射？
4. Expert H10 chunk 是未来10个视频帧动作，还是10个底层控制步？
5. SFT 输出动作是绝对关节位置、增量动作还是其他表示？
6. Expert chunk 与 SFT chunk 的 action semantics 是否完全一致？
7. Gripper 动作是否存在离散切换及插值问题？
8. 当前 remaining-time proxy 是否引入额外的域差异？

### 如果不存在实际时间错位

记录证据，说明原数据可以继续使用，不进行无意义的数据重采样。

### 如果确认存在时间错位

从原始专家轨迹重新提取与 SFT H10 具有相同物理时长的 expert action chunk。

优先使用真实高频动作记录。

如果只能插值，必须：

- 根据动作语义选择合理插值方式；
- 避免对离散 gripper command 进行不合理的线性插值；
- 明确记录插值引入的误差；
- 不把插值结果声称为真实高频专家控制记录。

若原始数据不足以可靠重建，明确记录 blocker，不伪造对齐后的专家动作。

如果可以对齐，增加以下实验：

| Method | Geometry Direction | Expert Time Alignment |
|---|---|---|
| EGR− Original | Negative | Original |
| EGR+ Original | Positive | Original |
| EGR− Aligned | Negative | Aligned |
| EGR+ Aligned | Positive | Aligned |

固定 λ=0.1、三个 seed。

尽可能保持相同专家 observation、相同 SFT 候选动作和相同数据划分。

对齐后重新计算专家距离及训练集 margin，并记录其分布变化。

如果需要同时修正 remaining-time input，则应单独记录并尽可能进行独立消融，不能将多个修改混为一个时间对齐收益。

---

## 7. Phase 4：统一 Oracle Benchmark

全部新模型复用已经冻结的 Shoes Oracle Benchmark。

- 8 Development anchors；
- 4 Historical Final anchors；
- 每个 anchor 32个候选动作；
- 每个动作8次真实环境 continuation。

不重新生成候选动作，不修改 Oracle 标签，不增加 Oracle rollout。

### 指标定义

- Oracle Q-D：8次实际 continuation 的判别器折扣回报均值；
- Oracle Q-F：8次实际 continuation 的经验失败概率；
- Random：候选池平均经验失败概率；
- FSG：最大原始风险 Q 对应的经验失败概率减去 Random；
- Max−Min：最大原始风险 Q 和最小原始风险 Q 对应的经验失败概率差值。

### 主结果表

| Method | λ | Direction | Dev ρ(Q-D) | Dev ρ(Q-F) | Dev FSG | Dev Max−Min |
|---|---:|---|---:|---:|---:|---:|
| Historical MC Q S10 | 0 | None | | | | |
| Matched MC Q 10k | 0 | None | | | | |
| EGR− | 0.01 | Negative | | | | |
| EGR− | 0.1 | Negative | | | | |
| EGR− | 0.5 | Negative | | | | |
| EGR− | 1.0 | Negative | | | | |
| EGR+ | 0.01 | Positive | | | | |
| EGR+ | 0.1 | Positive | | | | |
| EGR+ | 0.5 | Positive | | | | |
| EGR+ | 1.0 | Positive | | | | |

Historical Final 使用相同格式单独报告。

报告三个 seed 的 mean ± std，以及逐 anchor 的结果。

所有相关系数先在每个 anchor 内计算，再进行 macro average。

常数标签导致的 undefined Spearman 必须标记为 NaN，不得替换为0。

Historical Final 中只有两个不同的非恒定失败率 anchor，不得将三个训练 seed × 两个 anchor 视为六个独立测试场景。

正式训练配置应在读取新增模型的 Oracle 结果之前锁定。

---

## 8. Phase 5：深入分析 EGR 的作用机制

### 8.1 Action Sensitivity

统计：

- Candidate Q standard deviation；
- Candidate Q Max−Min spread；
- Action-centered Q variance；
- Action R²；
- Q 对动作输入的梯度范数；
- Q 与候选动作差异的关系。

不同模型的 Q spread 同时报告原始值和固定尺度归一化后的值。

不能将 Q spread 增大直接解释为排序质量提高。

### 8.2 Geometry Correlation

在20条留出的专家轨迹上，计算：

\[
\rho_{\mathrm{geo}}
=
\operatorname{Spearman}
\left(
Q(s,A_i),d(A_i,A^E)
\right)
\]

同时报告：

- Expert action 的 Q 排名；
- Pairwise geometry ranking accuracy；
- 不同任务阶段的几何相关性；
- EGR− 和 EGR+ 是否真的学到了各自预期的约束方向。

特别关注 EGR+ 和 EGR− 在 expert states 上的行为，能否泛化到 SFT rollout states。

### 8.3 Top-K Failure Selection

不要只评价 argmax。

额外统计：

- Top-1；
- Top-4；
- Top-8；
- Bottom-1；
- Bottom-4；
- Bottom-8；
- Random。

定义：

\[
\mathrm{FSG@K}
=
\frac{1}{K}
\sum_{i\in\mathrm{TopK}(Q)}
\widehat Q_F(s,A_i)
-
\frac{1}{N}
\sum_{i=1}^{N}\widehat Q_F(s,A_i)
\]

同时报告候选评分四分位与真实失败率的关系。

重点判断：

- 改善是否只集中在一个极端候选动作？
- Top-4 和 Top-8 是否也具有稳定的失败选择增益？
- 评分与失败率是否具有较好的单调性？

### 8.4 Oracle Stability

利用已有8次 continuation 的两个互不重叠的4次续跑分组。

分别统计：

- Oracle Q-D 两组之间的 Spearman；
- Oracle Q-F 两组之间的 Spearman；
- 第一组 Q-D 与第二组 Q-F 的相关性；
- 第二组 Q-D 与第一组 Q-F 的相关性；
- 固定 Learned Q 在两组上的 FSG；
- 固定 Learned Q 在两组上的 Max−Min；
- Top-K selection gain 的跨组稳定性。

Learned Q 的候选选择必须保持固定。

Oracle 参考选择应额外执行第一组选择、第二组评价，以及反向交叉评价，以减少同数据选择造成的乐观偏差。

不新增环境 rollout。

### 8.5 Generalization Gap

分析 EGR 是否缓解原始 MC Q 的过拟合：

\[
\mathrm{Gap}_{\mathrm{RMSE}}
=
\mathrm{RMSE}_{val}
-
\mathrm{RMSE}_{train}
\]

需要区分：

- MC 回报数值拟合改善；
- 同状态动作排序改善；
- 专家几何关系学习；
- 真实失败概率排序改善。

这四项不一定同时发生。

重点回答：为什么当前 EGR− 在几何约束方向与预期相反的情况下，仍然能够在 Development 上获得 +14.4 pp FSG？

不要预设其收益一定来自正则化，也不要预设 EGR+ 一定优于 EGR−。

---

## 9. Phase 6：MC Q + EGR 闭环测评

完成上述离线消融和分析后，如果 JG 资源允许，则补充闭环实验。

优先评价历史已有的 MC Q + EGR−、λ=0.1 版本。

该版本已经出现较明显的 Development FSG 正向信号。

提前固定使用 seed2042 的 step10000 checkpoint，与历史 MC Q 的训练 seed 保持一致。不能从三个 seed 中根据 Oracle Final 结果挑选最佳 checkpoint。

### 实验分组

| Method | Episodes | Server |
|---|---:|---|
| Native SFT | 100 | Ubuntu |
| Random-32 | 100 | Ubuntu |
| Historical MC Q S10 Max | 100 | Ubuntu |
| Historical MC Q S10 Min | 100 | Ubuntu |
| MC Q + EGR− Max | 100 | JG |
| MC Q + EGR− Min | 100 | JG |

JG 新增200个正式评估 episodes。

使用 Ubuntu 当前闭环实验完全相同的：

- 100个场景 seeds；
- Scene manifest；
- SFT Actor；
- Task instructions；
- Observation preprocessing；
- H10；
- K32；
- Candidate sampling protocol；
- Episode length limit；
- Success definition；
- RNG management。

先进行跨服务器一致性检查，确认固定 observation 和随机种子下的 Actor 输出、Q scoring 和环境执行协议不存在足以影响比较的系统性差异。

如果不能保证跨服务器可比性，禁止直接合并 Ubuntu 和 JG 的结果；先解决协议差异或明确报告无法进行可靠配对比较。

不得修改 Ubuntu 正在执行的实验。

### 评价指标

- Success Rate；
- Failure Selection Gain；
- Min−Max Success Rate Gap；
- Paired bootstrap 95% CI；
- 实际累计 discriminator return；
- 平均每 decision discriminator reward；
- Candidate Q Spread；
- Low-motion fraction；
- Episode length；
- Failure modes；
- Task-stage distribution。

重点比较：

1. MC Q + EGR Max 是否比历史 MC Q Max 更容易访问失败状态？
2. MC Q + EGR Min 是否能够改善任务成功率？
3. Oracle 排序改善是否能转化为 trajectory-level 引导改善？
4. 是否仅仅增加了静止、无意义运动或不可恢复失败？

本轮不进行 DAgger retraining。

其他 λ、EGR+ 和时间对齐版本先完成离线评估，不自动对全部模型进行闭环测评。

---

## 10. 最终可视化

至少生成以下图片：

1. EGR direction ablation；
2. FSG versus geometry weight；
3. Spearman correlation versus geometry weight；
4. MC training/validation learning curves；
5. Geometry ranking accuracy；
6. MC/EGR gradient cosine similarity；
7. Top-K failure selection gain；
8. Candidate score quartile versus failure probability；
9. Per-anchor paired improvement heatmap；
10. Oracle split-half stability；
11. Expert action time alignment diagnostics；
12. Closed-loop Success Rate（如果完成 Phase 6）。

所有图片使用真实实验结果，区分 Development 和 Historical Final。

---

## 11. 实验交付

新建独立报告目录，例如：

`stage_report/expert_support/2026-12-03-mc-egr-mechanism/`

保留：

- PROTOCOL.md；
- REPORT.md；
- TABLES.md；
- CONFIG_MANIFEST.json；
- CHECKPOINT_MANIFEST.json；
- RESOURCE_MANIFEST.json；
- 原始训练日志；
- Oracle 原始候选评分；
- 逐 anchor 结果；
- 梯度诊断结果；
- 时间尺度审计；
- 所有图片；
- 可复现命令。

所有实验支持断点续跑。

统计新增训练 GPU hours、数据同步成本、闭环测评成本。

新增 Q 训练环境交互次数必须为0。闭环评估交互单独统计。

不要覆盖之前的 PR、历史报告或 checkpoint。新增代码和结果提交到独立分支，本轮不自动 merge 到 main。

## 12. 最终需要回答的研究问题

1. EGR+ 和 EGR− 哪一种几何约束更有效？
2. EGR 是否存在稳定有效的权重范围？
3. 专家动作时间对齐是否影响 EGR 的监督质量？
4. EGR 的收益究竟来自正确的专家风险先验，还是动作空间正则化？
5. EGR 是否缓解了 MC Q 的过拟合？
6. EGR 是否真正改善了 Q 的动作排序，而不是单纯提高 score spread？
7. FSG 的改善是否能够跨 anchor、跨 seed、跨 continuation group 稳定存在？
8. MC Q + EGR 是否值得作为下一阶段主动增强采样的主要方法？
9. 如果完成闭环测评，离线改善是否转化为真实闭环引导效果？

请直接开始执行，而不是只返回计划。

优先在 JG 完成全部离线实验，Ubuntu 上现有闭环任务保持不变。除非存在数据、实现或资源方面的真实 blocker，否则不需要等待用户逐阶段确认。对于无法执行的阶段，明确说明原因，并继续其他不依赖该阶段的实验。