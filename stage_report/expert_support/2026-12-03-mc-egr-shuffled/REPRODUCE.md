# 复现 Shuffled EGR

运行主机为 JG，上一轮研究基线提交为 `0dda451e75701e69d23410def0fa67a46b0ff6d5`。本轮工作根目录为 `/ssd_data/mc_egr_shuffled_20261203`。历史输入位于 `/ssd_data/mc_egr_mechanism_20261203`，历史 matched MC 与 D100 位于 `/ssd_data/resample_offline_q_20261130`。数据、候选池和标签均来自既有归档。运行环境使用原 JG 的 CUDA Python。

```bash
cd /ssd_data/mc_egr_shuffled_20261203/source
/home/ruihao/train_critic/.venv/bin/python3 -u -m experiments.mc_egr_shuffled_20261203.run
```

初始化使用该分支工作树和上一轮报告内的 CONFIG_MANIFEST、CHECKPOINT_MANIFEST、ORACLE_INPUTS 与固定分数。脚本核对历史 manifest、张量文件、全部 37 个参考 checkpoint 与 12 个 Oracle 输入包的 SHA-256。五个单元测试覆盖原有符号和损失数值、固定排列、标签分布及排序方向。生成的六个 `.npy` 排列文件见 [permutations](permutations/)。

每个训练 seed 对应一个独立的 NumPy PCG64 seed。按原始训练专家张量中的 observation 顺序逐行生成 33 项排列。保留专家版本把原排列中的 0 剔除、保持其余标签的相对次序，并将 0 放回第一个位置。这样得到均匀的候选排列，两个对照的随机性可配对。训练时对距离张量 gather 一次。训练 MC、验证 MC、验证专家几何以及所有动作使用原始张量。六份排列在第一次训练前已写入。manifest 中的数组哈希对连续内存字节计算，文件哈希对整个文件计算。

训练沿用上一轮的 train、loss、optimizer、初始化和采样实现。新脚本只指定训练距离排列和独立输出目录。每 1k、3k、5k、10k 保存权重、优化器、CPU 与 CUDA RNG 状态以及日志。中断后重跑同一命令会从最近保存的步骤继续。四个方法各训练三个 seed，主结果固定在 10k，历史参考保留 seed2042 的 5k。检查点文件位于清单的 JG 路径。

```bash
/home/ruihao/train_critic/.venv/bin/python3 -m experiments.mc_egr_shuffled_20261203.analysis
/home/ruihao/train_critic/.venv/bin/python3 -m experiments.mc_egr_shuffled_20261203.report
```

分析阶段读取有序的 32×8 续跑标签。固定学习到的 Q 候选排序，分半取列 0–3 和 4–7。Bottom-K gain 沿用“被选候选平均失败率减去池平均”的符号。归一化 Q 极差的分母为固定训练 MC 回报标准差。拟合与几何诊断中，原始专家–候选和候选–候选准确率均使用同一个冻结正距离差 margin，分数相同的 pair 得 0.5。校准分箱和所有梯度诊断在各方法间共享相同参照。

[逐候选分数](scores/)按模型、seed、step 分层，含逐 anchor 和逐专家轨迹数据。[固定 Oracle 标签](ORACLE_LABELS.json)保留每种候选的八次折扣回报和失败标记。[配对分析](PAIRED.json)保留每个 seed、每个场景、每个剔除项和两半续跑的差值。缺失相关性在 JSON 中用 null 表示，表内显示 NaN。原始输出驻留 JG；分支追踪程序、所有报告、排列、分数及训练日志。

checkpoint 清单按实验角色列出 85 项，对应 84 份不同 SHA-256 的权重。历史 MC Q S10 与 matched MC-only 的中途保存点在 seed 2042、step 5000 指向同一份权重。主比较使用 matched MC-only 的 10k 权重。
