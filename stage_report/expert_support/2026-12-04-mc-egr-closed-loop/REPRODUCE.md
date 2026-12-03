# JG 闭环复现

本次运行基于 `cc148fa`，原 Phase 6 的权重和一致性标准来自 `0dda451`。实验根目录是 JG 的 `/ssd_data/mc_egr_closed_loop_20261204`，下列命令在该目录的 `source` 工作树中运行。历史仿真资产和模型路径在 `settings.py` 及 [权重清单](CHECKPOINT_MANIFEST.json) 内。启动前从 Ubuntu 只读复制正式场景文件和协议原件。所有方法共用这 100 组 seed、鞋款、指令及 600 步上限。[正式场景](SCENE_MANIFEST.json) · [Ubuntu 协议](UBUNTU_PROTOCOL.json)

## 环境复核与运行

```bash
cd /ssd_data/mc_egr_closed_loop_20261204/source/experiments/mc_egr_closed_loop_20261204
python3 bootstrap.py
/home/ruihao/robotwin_hil/conda/bin/python preflight.py
nohup python3 -u server.py > /ssd_data/mc_egr_closed_loop_20261204/logs/actor_service.log 2>&1 < /dev/null &
/home/ruihao/robotwin_hil/conda/bin/python -u run.py
```

`bootstrap.py` 在实验自己的目录中重跑历史 gate。两台机器固定输入的噪声协议、Actor 和 Q 容差均沿用原阈值。JG 原 OIDN CUDA 抛出 unsupported device / invalid handle，随后用 OptiX 复核三路相机，并在独立进程复测同种子初始渲染。每台机器的每一种策略使用该机同一套渲染。JG 的正式对照为本机 Native 和 Random；Ubuntu 的记录单列。JG 原始执行先在新实验根下的临时源码副本中运行了相同的历史 gate，以后的复现会将这个副本放在 `gate_source` 中。[gate 记录](CROSS_MACHINE_GATE.json)

在本分支根目录执行以下命令可刷新历史参照。命令在 Ubuntu 上只读已有的官方轨迹和结果，在本地生成快照。

```bash
ssh -o ClearAllForwardings=yes ubuntu /hdd/miniconda3/envs/robotwin_hil/bin/python - < experiments/mc_egr_closed_loop_20261204/ubuntu_reference.py > stage_report/expert_support/2026-12-04-mc-egr-closed-loop/UBUNTU_REFERENCE.json
```

每组先评估 720000、720001、720002 三个独立 smoke 场景，再以三场景为一批，交错运行六个正式方法。每个 (方法，场景 seed) 具有独立的完成记录，写入 `episode.json` 前先原子保存完整 `trajectory.npz`。进程退出后重启相同的 driver 即可复核已提交的轨迹并继续。代码使用官方物理步控制、图像变换、Policy API、终止条件及 actor 更新频率。Native 沿用原单样本、每个 episode 的原生随机种子；其单个候选的 Q 仅供诊断。其余五组每个决策重新生成 N=32 个 H10 动作，并在真实到达的状态重复推理。

## 动作、评分与奖励

32 个候选分成 8 次、每次 4 个，沿用固定噪声服务器及其 `[20261127, scene, decision, candidate]` 的 PCG64 输入。选择器使用独立的 `[20261203, scene, decision]` 随机源，与历史 Random-32 一致。Top-4 和 Top-8 在按原始 Q 稳定降序排列的前 K 项内均匀选择一个。Max、Min 平分时选择最小原索引。动作执行时逐步核对返回的绝对关节指令与被评分 chunk 对应行完全相同，每一步更新策略观测。提前成功时只执行实际前缀。

观测由头部和两只腕部相机的 uint8 RGB、14 维实测关节状态及剩余时间构成。单决策 Q 输入沿用相机独立编码。实际奖励沿用历史轨迹的同一聚合方法，对包括终局在内的真实到达图像按相机分批重编码，取 sigmoid(D(s 下一决策))。折扣因子为 0.9。逐决策档案保留各候选的 Q、选中索引与降序名次、完整选中 chunk、实际执行前缀、物理步、图像哈希和实际回报。选中 Q 减后续实际折扣回报是所执行策略下的预测残差。该量还受后续策略、截断时刻和单次续跑波动影响。

## 物理分析与统计

每一步保存两鞋和底盒世界位姿、14 维关节状态、两爪开合、鞋与手指的真实接触、腕部位置。抬升阈值为 4 cm。平面位置、高度、四元数和松爪条件来自 Shoes 官方成功判据。搬运代理要求已抬升并水平移动 5 cm。低运动沿用 Cup 的 12 关节位移 RMS <1 mrad。连续至少 50 步低运动标记长停滞；连续至少 50 步中，手臂 RMS >5 mrad、两鞋位移均 <1 mm 且与夹爪无接触，标记持续空动作代理。鞋低于初始支撑高度 10 cm 标记潜在严重失败。每条轨迹只计入一个主要失败类型，停滞、动作与潜在可恢复性标记可重叠。全程没有专家恢复干预。

主要指标预先固定为 Top-8 相对 Random-32 的失败率差。成功率区间使用 Wilson 法。差值以配对场景为重采样单位，固定 seed 42、10,000 次百分位 bootstrap。每条轨迹均匀划分五个进度区间，每个区间先求轨迹内均值，再对轨迹等权。正式视频预先锁定前三个场景 seed 620000、620001、620002，逐方法导出三相机并排的决策帧，5 fps 对应 50 Hz 下的 H10 周期。完整原始图像和物理步记录保存于 `/ssd_data/mc_egr_closed_loop_20261204/formal/<method>/<seed>/trajectory.npz`。

```bash
cd /ssd_data/mc_egr_closed_loop_20261204/source/experiments/mc_egr_closed_loop_20261204
/home/ruihao/robotwin_hil/conda/bin/python report.py
```

正式报告生成前会逐条核验模型选取、执行前缀、折扣回报、同机初始观测和各策略共享的噪声哈希。正式轨迹与调试、smoke 分开计数。
