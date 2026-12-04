# 动作块多样性与 Critic 敏感性诊断

[研究报告](REPORT.md) · [十个问题的答案](研究结论.md) · [数表](TABLES.md) · [数据审计](DATA_AUDIT.md) · [预先固定的统计协议](PROTOCOL.md)

这份离线分析使用三任务已有的 300 条正式轨迹，以及 Shoes 原始的 12 个 Oracle anchor。每条正式轨迹贡献 4 个状态。所有图片都有同名 PNG 与 PDF。[图目录](figures/) · [原始绘图数据](plot_data/) · [机器可读汇总](metrics.json)

## 可复核的数据

- [逐状态](per_state_metrics.csv) 含 1,200 行，列出不同动作子空间的原始及标准化距离、分位数、运动幅度、有效秩与方差贡献。
- [逐 anchor](per_anchor_metrics.csv) 含 12×6×2 行，目标 QD、QF 分开。预测平局、Oracle 平局、可靠对的分母、严格同号和半分准确率均保留。
- [首池审计](first_pool_audit.csv) 含 100 个 Ubuntu Shoes 场景、4 个相对 Random 的对照，保存观察、噪声、字节匹配结果和逐元素误差。
- [逐候选 Oracle 数据](plot_data/oracle_candidates.csv.gz) 保存同池评分、每个候选的 8 个原始失败标记和 8 个折扣回报。[逐状态候选分数](plot_data/state_candidate_scores.csv.gz)、[逐步各维标准差](plot_data/axis_step_std.csv.gz)、[采样结果](plot_data/policies.csv)、[源文件与 checkpoint 哈希](SOURCE_MANIFEST.json) 可独立复核数字。
- closed_pairs.npz 的每个数组维度为状态×496；行序等于 per_state_metrics.csv 内该任务的行序。oracle_pairs.npz 的行序由 seed 数组给出。列序均为 np.triu_indices(32,1)。未定义的相关性在 CSV 留空，在 JSON 为 null。

## 重现

绘图只需要本目录已提交的数据。使用 Python 3、NumPy、SciPy、pandas、PyTorch、Matplotlib，从本目录运行 `python code/figures.py`。数表由 `python code/tables.py` 生成。离线统计支持 CPU。

要从源文件重算，在 Ubuntu 新建独立的临时目录，把 code/extract.py 和 code/audit_more.py 放在一起；运行 `python extract.py data` 及 `python audit_more.py > data/extra_audit.json`。把生成的 data/ 复制到分析机的暂存目录。在分析机运行 `python code/fetch_inputs.py /path/to/cache --ubuntu ubuntu --jg w`（替换成能访问原盘的 SSH 别名），然后运行 `python code/run.py /path/to/cache`、`python code/figures.py`、`python code/tables.py` 和 `python code/verify.py`。所有生成结果写到这份独立报告或指定暂存目录。没有启动环境或训练的入口。原始冻结权重和完整 RGB 轨迹保留在原服务器。

## 上游实验

- [Ubuntu Shoes 六组闭环](https://github.com/ruio248/robotwin-hil/blob/77a0a23b763b5d972d95684bf55b2955776f385a/stage_report/expert_support/2026-12-03-shoes-egr-same-host/REPORT.md) · [历史 MC 四组](https://github.com/ruio248/robotwin-hil/blob/4da1efd9491d331803f9f663d326f73bf525158e/stage_report/expert_support/2026-12-03-shoes-mc-s10-closed-loop/REPORT.md)
- [Cup Phase 1](https://github.com/ruio248/robotwin-hil/blob/bb2b8eb3b9863d3ae185f5ab828b3630211bb340/stage_report/expert_support/2026-12-03-active-enhanced-sampling/REPORT.md) · [Click Alarmclock 闭环](https://github.com/ruio248/robotwin-hil/blob/e68ce82ce9ee5cfdcfc041a629b9fd3ced294714/stage_report/expert_support/2026-12-04-click-alarmclock-mc-s10/REPORT.md)
- [原始 Oracle Benchmark](https://github.com/ruio248/robotwin-hil/blob/0dda451e75701e69d23410def0fa67a46b0ff6d5/stage_report/expert_support/offline_q_oracle_benchmark/README.md) · [EGR mechanism](https://github.com/ruio248/robotwin-hil/blob/0dda451e75701e69d23410def0fa67a46b0ff6d5/stage_report/expert_support/2026-12-03-mc-egr-mechanism/REPORT.md) · [Shuffled EGR](https://github.com/ruio248/robotwin-hil/blob/cc148fa805f8acdddd68358909499dca86422523/stage_report/expert_support/2026-12-03-mc-egr-shuffled/REPORT.md) · [Advantage Learning](https://github.com/ruio248/robotwin-hil/blob/0dda451e75701e69d23410def0fa67a46b0ff6d5/stage_report/expert_support/2026-12-02-advantage-learning/REPORT.md)
- [JG 独立六组闭环](https://github.com/ruio248/robotwin-hil/blob/f536c309e46921beef6d7a203a1006fcce29d275/stage_report/expert_support/2026-12-04-mc-egr-closed-loop/REPORT.md)
