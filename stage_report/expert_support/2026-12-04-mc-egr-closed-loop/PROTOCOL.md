# MC Q + EGR− Closed-loop Evaluation — JG 实验执行计划

## 1. 研究背景与目标

目前已经完成 MC Q + EGR 的方向消融、权重消融、专家几何监督机制分析以及 Shuffled EGR 实验。

参考提交：

- `0dda451`：MC Q + EGR mechanism study
- `cc148fa`：Shuffled EGR ablation

参考报告：

- `stage_report/expert_support/2026-12-03-mc-egr-mechanism/`
- `stage_report/expert_support/2026-12-03-mc-egr-shuffled/`

当前真实 EGR− λ=0.1 的 Oracle 结果如下：

| Method | Dev FSG@1 | Dev FSG@4 | Dev FSG@8 | Final FSG@1 | Final FSG@4 | Final FSG@8 |
|---|---:|---:|---:|---:|---:|---:|
| Historical MC Q S10 | 8.11 | 1.46 | 1.46 | 7.62 | 3.71 | 1.76 |
| Matched MC-only | 3.42 | 2.25 | 0.94 | 6.58 | 2.41 | 2.02 |
| EGR− λ=0.1 | 14.36 | 6.67 | 3.94 | 4.49 | 4.23 | 4.75 |
| Shuffled EGR− | 8.11 | 2.77 | 1.53 | 4.49 | 3.71 | 2.02 |

目前 EGR− 的 Top-4 和 Top-8 在 Development 和 Historical Final 上均表现出相对 MC baseline 和 Shuffled EGR 的改善。

但所有这些结果都是固定 Oracle anchor 上的局部评价，尚未证明能够转化为实际闭环引导能力。

本轮研究目标：

1. 验证 EGR− 能否沿完整 trajectory 改变策略成功率。
2. 验证局部失败选择增益是否能够转化为闭环增益。
3. 比较 Argmax 与 Top-K 采样的实际效果。
4. 检查主动探索是否产生具有潜在学习价值的任务失败，而不是简单的退化行为。
5. 为后续 DAgger 数据效率实验选择合适的动作采样策略。

本轮冻结所有模型，不再进行 Q 训练。

---

## 2. 服务器安排

### Ubuntu

Ubuntu 正在运行历史 Shoes MC Q S10 的闭环实验。

实验包含：

- Native SFT；
- Random-32；
- Historical MC Q S10 Max；
- Historical MC Q S10 Min。

不要停止、重启、修改或者抢占 Ubuntu 当前运行的任务。

允许只读获取其正式实验配置、scene manifest、checkpoint manifest 和已经保存的结果。

### JG

本轮新增 EGR 闭环实验全部在 JG 上执行。

首先检查：

- GPU、CPU、内存和磁盘资源；
- RoboTwin/SAPIEN 环境；
- SFT Actor checkpoint；
- EGR− checkpoint；
- 冻结判别器；
- 相关数据及依赖完整性；
- 上一轮跨机器一致性检查失败的原因。

不需要等待 Ubuntu 实验完成后再启动 JG 的独立工作。

---

## 3. 固定模型和实验资产

| Configuration | Setting |
|---|---|
| Task | place_dual_shoes |
| Actor | 与 Ubuntu 完全相同的冻结 SFT Actor |
| Critic | MC Q + EGR− |
| Geometry Weight | λ=0.1 |
| Critic Training Seed | 2042 |
| Critic Checkpoint | step10000 |
| Action Horizon | H=10 |
| Candidate Number | N=32 |
| Guidance Frequency | 每个 action chunk |
| Episodes | 每组100 |
| New Training | None |
| Expert Intervention | None |

EGR− checkpoint 优先使用此前 Phase 6 已经锁定的模型：

`seed2042/step10000`

预期 checkpoint SHA-256：

`5d9ff51e2b50ab00190d28c66b656d32917b77004a8c08f1c0664f8ca0ee145c`

必须根据实际 checkpoint manifest 核验。

不得根据 Oracle 结果重新选择训练 seed、训练步数或 λ。

所有测试场景使用 Ubuntu 当前正式闭环实验的同一份 scene manifest，核验场景 seeds、物体配置、任务指令以及 episode length limit。

不得重新筛选容易成功或者容易失败的场景。

---

## 4. Phase 0：跨机器一致性检查

上一轮 JG 的跨机器一致性检查未通过，参考：

`stage_report/expert_support/2026-12-03-mc-egr-mechanism/PHASE6_GATE.json`

历史问题包括：

- JG 渲染器出现 OIDN CUDA 错误；
- 初始 RGB 平均绝对像素差为4.889；
- 最大像素差为97；
- 跨机器 Q 评分最大差异为0.00512；
- 相同冻结特征下 Q scoring 基本一致；
- Actor 候选噪声一致，Actor 输出通过历史容差。

优先排查：

1. SAPIEN 和渲染器版本。
2. OIDN backend 与 CUDA 兼容性。
3. GPU driver、CUDA 和 Vulkan 配置。
4. Camera、lighting、denoiser 和 renderer 配置。
5. RGB preprocessing。
6. Actor inference precision。
7. Feature encoder 的设备与精度配置。
8. Q batch scoring 的一致性。

沿用之前的跨机器 gate，不得为了启动实验擅自放宽阈值。

### 情况 A：跨机器检查通过

直接复用 Ubuntu 的 Native SFT、Random-32 和历史 MC Q S10 结果。

JG 只运行四组 EGR 闭环实验，共400个正式 episodes。

### 情况 B：跨机器检查不通过，但 JG 本地环境有效

如果确认 JG 的仿真、渲染、Actor 和 critic 在本机具有有效、稳定的运行行为，则建立 JG 本地独立对照：

- Native SFT：100 episodes；
- Random-32：100 episodes。

然后运行四组 EGR 闭环实验。

共600个正式 episodes。

所有主要统计比较使用 JG 本地对照，不直接与 Ubuntu 的结果进行跨机器配对。

Ubuntu 结果只能作为独立参考，明确区分服务器环境。

### 情况 C：JG 本地环境存在实质性错误

如果渲染错误、观测异常、动作执行异常或其他问题导致本地评估本身不可靠，应先修复问题。

不能仅通过增加本地 baseline 掩盖无效的仿真环境。

记录 blocker，不伪造结果。

---

## 5. Phase 1：实现统一的 Top-K Candidate Selection

每次策略决策，从冻结 SFT Actor 生成32个候选 action chunk：

\[
A_1,\ldots,A_{32}
\sim\pi_{\mathrm{SFT}}(\cdot|s_t)
\]

使用冻结 EGR− Q 网络进行批量评分：

\[
q_i=Q_\theta(s_t,A_i)
\]

注意：这里原始 Q 越大表示预计累计失败判别器奖励越高。

EGR− 中的负号只描述训练阶段的几何约束方向，推理时不要再次对 Q 取负号。

### G0：EGR− Max

\[
i^*=\arg\max_i q_i
\]

选择 Q 最大的候选动作。

### G1：EGR− Min

\[
i^*=\arg\min_i q_i
\]

选择 Q 最小的候选动作。

### G2：EGR− Top-4

\[
\mathcal I_4=\operatorname{Top4}(q_1,\ldots,q_{32})
\]

\[
i^*\sim\operatorname{Uniform}(\mathcal I_4)
\]

即从 Q 最大的4个候选动作中均匀随机选择一个。

### G3：EGR− Top-8

\[
\mathcal I_8=\operatorname{Top8}(q_1,\ldots,q_{32})
\]

\[
i^*\sim\operatorname{Uniform}(\mathcal I_8)
\]

即从 Q 最大的8个候选动作中均匀随机选择一个。

### 统一执行逻辑

建议复用已有 MC Q closed-loop evaluator，并将 candidate selection 扩展为：

```python
def select_action(scores, mode, selection_rng):
    if mode == "max":
        return argmax(scores)

    if mode == "min":
        return argmin(scores)

    if mode == "top4":
        indices = stable_descending_argsort(scores)[:4]
        return selection_rng.choice(indices)

    if mode == "top8":
        indices = stable_descending_argsort(scores)[:8]
        return selection_rng.choice(indices)

    if mode == "random":
        return selection_rng.choice(len(scores))
```

以上是逻辑示意，根据现有 NumPy/PyTorch 接口实现。

每次仅选择一个 action chunk，执行 H=10，或者在环境终止时提前停止。然后重新获取 observation，生成32个新候选动作，重新评分并选择。

Top-4 和 Top-8 不是连续执行4个或8个 chunk，也不是对多个候选动作求平均。

---

## 6. 实验控制变量

所有组保持：

- 相同 Actor；
- 相同环境配置；
- 相同100个初始场景；
- 相同任务指令；
- 相同 H10；
- 相同 K32 候选动作生成机制；
- 相同采样噪声生成协议；
- 相同 Q 输入预处理；
- 相同终止条件。

随机性要求：

1. Actor sampling RNG 与 Top-K selection RNG 分离。
2. 按 episode seed 和 decision index 管理随机数。
3. Top-K 必须是真正的均匀采样。
4. 排序遇到相同分数时使用固定 tie-breaking 规则。
5. 不同方法在 trajectory 分叉后不要求候选动作完全相同。
6. 不引入额外 Gaussian perturbation。
7. 不引入 Boltzmann temperature。
8. 不使用 Q-gradient guidance。
9. 不进行 adaptive K 或动态引导权重搜索。

---

## 7. Phase 2：Smoke Test

正式运行前，每组先执行3–5个独立 smoke episodes。

检查：

- 候选动作确实存在多样性；
- Q scoring 正常；
- Max/Min 的索引正确；
- Top-4 和 Top-8 采样索引均位于对应集合；
- Top-K 采样概率正确；
- 用于评分的 chunk 与实际执行的 chunk 一致；
- 每执行 H10 后重新推理；
- Episode success flag 正常；
- Observation 和图像不存在异常；
- 不存在 NaN、Inf 或异常动作；
- 所有日志能够正确保存。

Smoke Test 不计入正式结果，也不得根据 smoke 成功率选择方法或调整超参数。

通过之后自动启动正式实验。

---

## 8. Phase 3：正式闭环评估

| Method | Episodes |
|---|---:|
| EGR− Max | 100 |
| EGR− Min | 100 |
| EGR− Top-4 | 100 |
| EGR− Top-8 | 100 |

如果跨机器检查未通过，但本机环境有效，则额外增加：

| Local Baseline | Episodes |
|---|---:|
| JG Native SFT | 100 |
| JG Random-32 | 100 |

优先保证所有实验组使用完全一致的场景和执行协议。

支持以 method + episode seed 为单位断点续跑。

保存每个 episode 的真实执行结果，不只保存平均成功率。

无需等待用户逐阶段确认。

---

## 9. 核心评价指标

### 9.1 Closed-loop Success Rate

主要结果表：

| Method | Success | Failure | Success Rate | 95% CI |
|---|---:|---:|---:|---:|
| Native SFT | | | | |
| Random-32 | | | | |
| Historical MC Q Max | | | | |
| Historical MC Q Min | | | | |
| EGR− Max | | | | |
| EGR− Min | | | | |
| EGR− Top-4 | | | | |
| EGR− Top-8 | | | | |

如果跨机器一致性没有通过，必须拆分 Ubuntu 和 JG 两张表，不得直接合并为同一个公平对照实验。

### 9.2 Closed-loop Failure Selection Gain

定义：

\[
\mathrm{FSG}_{closed}
=
\mathrm{FR}_{method}
-
\mathrm{FR}_{random}
\]

等价于：

\[
\mathrm{FSG}_{closed}
=
\mathrm{SR}_{random}
-
\mathrm{SR}_{method}
\]

重点比较：

- EGR− Max vs. Random；
- EGR− Top-4 vs. Random；
- EGR− Top-8 vs. Random；
- EGR− Min vs. Random；
- EGR− Top-4 vs. EGR− Max；
- EGR− Top-8 vs. EGR− Max。

成功率报告 Wilson 95% CI。

对于同机器、同场景配对实验，使用10,000次 paired bootstrap 计算差值置信区间。

预先将 EGR− Top-8 相对 Random-32 的失败选择增益作为重点验证指标，同时完整报告其他实验结果，避免事后挑选最佳 K。

### 9.3 双向引导能力

\[
\Delta_{\mathrm{direction}}
=
\mathrm{SR}_{min}-\mathrm{SR}_{max}
\]

检查同一个 Q 是否能够通过不同选择方向产生明显不同的闭环行为。

---

## 10. Trajectory-level 分析

### 10.1 真实判别器回报

使用原始冻结判别器与已有 reward 定义。

统计：

- 真实累计折扣判别器奖励；
- 非折扣累计奖励；
- 平均每 decision 奖励；
- 最大判别器奖励；
- Episode length；
- 不同任务阶段的平均奖励。

不要将 predicted Q 的沿 trajectory 累加值当作实际 MC return。

不同 episode length 会影响累计奖励，必须同时报告平均奖励和折扣回报。

### 10.2 每次 Decision 的统计

保存：

- episode seed；
- decision index；
- 当前 observation reference；
- 全部32个候选 Q scores；
- selected index；
- selected Q；
- selected rank；
- Candidate Q mean/std/range；
- 实际执行 action chunk；
- 实际 discriminator reward；
- task stage；
- 真实环境终局结果。

额外记录 Top-K 组中实际选中的排名分布，验证均匀随机采样是否正确。

### 10.3 闭环引导是否发生退化

沿 trajectory progress 分析：

- Candidate Q spread；
- Selected Q；
- 实际判别器奖励；
- 动作变化幅度；
- 低运动帧比例；
- 任务进度；
- 失败阶段。

重点判断 Max 是否由于反复进行极值选择，逐渐进入 critic 无法可靠预测的状态。

---

## 11. 有效长尾状态与失败类型分析

主动增强采样的最终目标并不是单纯降低任务成功率，而是产生具有潜在学习价值的恢复状态。

对于 Shoes 任务，优先复用现有可靠的任务阶段定义和物理诊断指标，分析：

- 接近鞋子；
- 抓取；
- 抬升；
- 搬运；
- 放置；
- 松开夹爪；
- 任务终止。

具体阶段必须以当前任务实际实现为准。

统计失败类型：

- 抓取失败；
- 抬升失败；
- 搬运过程中物体脱落；
- 放置偏差；
- 姿态错误；
- 长时间停滞；
- 无意义动作；
- 可能不可恢复的失败；
- 其他失败。

重点比较：

1. Max 是否产生更多退化行为？
2. Top-4 / Top-8 是否保留更多正常任务进度？
3. Top-K 是否在较少破坏整体行为的情况下增加失败状态访问？
4. 不同方法产生的失败模式是否具有更高多样性？

抽取代表性 paired scenes 保存视频。

本轮不实际调用专家进行恢复，因此只能报告潜在可恢复性及其代理指标，不得声称已经证明可恢复。

---

## 12. Oracle 与闭环结果对应分析

复用已有 Oracle 结果，不新增 Oracle rollout。

| Method | Dev Oracle FSG | Final Oracle FSG | Closed-loop FSG |
|---|---:|---:|---:|
| Historical MC Q Max | 8.11 | 7.62 | |
| EGR− Max | 14.36 | 4.49 | |
| EGR− Top-4 | 6.67 | 4.23 | |
| EGR− Top-8 | 3.94 | 4.75 | |

重点回答：

- Oracle 上 FSG 更大的方法是否在闭环中也更强？
- Top-K 的离线稳定性是否转化为闭环稳定性？
- Argmax 是否出现极值估计误差累积？
- 减弱引导强度是否反而有利于长期状态访问？

注意 Oracle FSG 与 closed-loop FSG 衡量不同策略条件下的失败概率变化，不能直接假设两者具有线性关系。

历史 Oracle 仅包含12个反复使用的 anchor，因此闭环新场景结果才是本轮关键证据。

---

## 13. 可视化要求

生成以下图片：

1. Closed-loop Success Rate。
2. Closed-loop Failure Selection Gain。
3. FSG versus Top-K。
4. Paired success/failure transitions。
5. Actual discriminator return distribution。
6. Q statistics along trajectory。
7. Low-motion fraction。
8. Failure mode distribution。
9. Task-stage distribution。
10. Oracle versus Closed-loop FSG。

所有图表必须使用实际数据，并明确区分不同机器的实验结果。

---

## 14. 实验结果解释

| 实验现象 | 初步解释 |
|---|---|
| Max、Top-4、Top-8 均提高失败率 | Q 具有闭环主动引导能力 |
| Top-K 优于 Max | 可能降低极值估计误差或改善探索分布 |
| Max 失败率最高但退化行为严重 | 过强引导可能不适合数据采集 |
| Top-K 保留任务进度并增加操作失败 | 值得进入专家恢复及 DAgger 实验 |
| Min 提高成功率 | Q 可能具有双向引导能力 |
| 所有方法均无明显效果 | 局部排序收益尚未转化为闭环能力 |

不得单纯根据成功率下降幅度选定最终方法。

如果后续需要证明 EGR 的独立贡献，应补充相同 Top-K 设置下的 matched MC-only 对照。但本轮不自动扩展这些实验，优先完成 EGR 闭环能力验证。

---

## 15. 实验交付

新建独立目录：

`stage_report/expert_support/2026-12-04-mc-egr-closed-loop/`

保存：

- PROTOCOL.md；
- REPORT.md；
- 研究结论.md；
- TABLES.md；
- CROSS_MACHINE_GATE.json；
- SCENE_MANIFEST.json；
- CHECKPOINT_MANIFEST.json；
- RESOURCE_MANIFEST.json；
- episode-level 原始结果；
- decision-level Q statistics；
- paired analysis；
- trajectory analysis；
- 代表性视频；
- 实验图片；
- REPRODUCE.md。

统计实际 GPU hours、评估 episodes、环境交互步数和推理耗时。

新增训练环境交互次数为0，闭环评估成本单独记录。

新增代码和实验报告提交到独立分支或当前实验分支，不自动 merge 到 main。

不覆盖此前所有 MC Q、EGR 和 Shuffled EGR 实验结果。

## 16. 最终研究问题

最终报告必须回答：

1. EGR− 是否具备实际闭环引导能力？
2. EGR− Max 是否比 Random 更容易访问失败状态？
3. Top-4 和 Top-8 是否能提供更稳定的闭环引导？
4. Q 的极值选择是否存在误差累积或行为退化？
5. 哪种引导方式更适合后续 DAgger 数据收集？
6. Oracle 的局部增益是否能够解释闭环结果？
7. 当前证据是否足以进入 DAgger 数据效率验证？

请直接在 JG 开始实施并执行实验，不要只返回实施计划。

Ubuntu 当前 MC Q 实验保持不变。除非存在真实的环境或资源 blocker，否则不需要等待用户逐阶段确认。