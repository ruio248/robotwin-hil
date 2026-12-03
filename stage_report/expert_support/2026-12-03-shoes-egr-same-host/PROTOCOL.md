# Shoes 同机闭环补充实验

原离线研究完成了 21 次训练和 109 个 checkpoint 评分。按后续指定的同机比较口径，正式闭环的六组均来自 Ubuntu 的同一台 RTX 4090。JG 的跨机校准结果保留在[离线研究](../2026-12-03-mc-egr-mechanism/研究结论.md)中。

| 组别 | 来源 | 正式回合 |
|---|---|---:|
| Native SFT、Random-32、历史 MC Q S10 Max、历史 MC Q S10 Min | 复用 Ubuntu 原实验各自的完整轨迹 | 每组 100 |
| 历史 MC Q + EGR− Max、历史 MC Q + EGR− Min | 在同一台 Ubuntu 上接续运行 | 每组 100 |

EGR− 固定为 λ=0.1、seed 2042、step 10000，SHA-256 为 `5d9ff51e2b50ab00190d28c66b656d32917b77004a8c08f1c0664f8ca0ee145c`。历史 MC 对照固定为 `mc/D100/seed2042/step5000`。两者都预测累计失败倾向。每组使用相同的 100 个场景、鞋款和 seen 指令，H=10，候选池 N=32，整条轨迹每次决策均执行所选动作。原生 SFT 组使用原生单样本策略。场景文件 SHA-256 为 `80969d548148d8aed9e1fbc781d959da33f5612d61a9ab8473c1aae75d826fba`。

首个决策验证实时 RGB 与关节状态哈希，再用历史 Random-32 已生成并保存的同一批候选进行配对。同步生成的实时首池用于核对噪声哈希和记录数值差异。之后的候选均由同一 SFT actor 在各组自己到达的观测上实时生成。历史四组与 EGR 两组使用相同的成功判据、600 步上限、奖励定义、RNG、低运动阈值和失败分类。每个批次跨六组校验真实执行的动作、初始观测、噪声和 Q 极值。

历史四组的实际轨迹与报告全部写完后再启动 EGR。最终统计以共享场景为配对单位，10,000 次 bootstrap，固定 seed 42。输出包括成功率、Max 失败选择增益、Min 成功率增益、Min−Max、实际折扣回报、每决策奖励、候选分差、低运动比例、进度与失败类别，以及对历史局部 Oracle 的比较。

在 Ubuntu 的专用工作树执行 `/hdd/miniconda3/envs/robotwin_hil/bin/python -u experiments/shoes_egr_same_host_20261203/pipeline.py`。可用 `--preflight-only` 执行 CPU 权重与归一化校验。完成的批次可续跑，未完成批次保留独立副本。历史四组报告和最终六组报告分别在校验后发布至本独立分支。逐步原始 RGB、候选池与物理状态保留在 Ubuntu，GitHub 保存逐场景统计、配对报告、图和校验记录。
