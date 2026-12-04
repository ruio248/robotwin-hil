# 数据审计
在提取统计量前核对了 Ubuntu 与 JG 的原始文件、评估器及选模记录。三项均有正式 Max 的逐候选原始动作与 32 个分值，可比较同一状态下的动作。使用绝对双臂位置目标，顺序为左 6 轴、左夹爪、右 6 轴、右夹爪。关节用 rad，夹爪用机器人归一化开合命令；未做米制换算。直接使用归档反变换后的执行坐标，距离的尺度来自对应任务冻结 critic 的训练期 action_scale。归一化中心在两动作作差时抵消。
|任务|Actor → 执行|原始数据及选择验证|状态与标签|
|---|---|---|---|
|Shoes|H10 → 至多 10|Ubuntu 历史 MC 及 EGR 各批次 pools；单查询 (32,10,14)，含候选序、噪声摘要、pick、Max/Min scores；独立 trace 记录选定前缀，reached 含 1536 维视觉特征、14 维关节状态及几何时间序列。Random 存动作和 pick，历史实现未写 Q。|同一 seed 后续决策随执行分化。严格跨 critic 比较用单份张量交叉评分。Oracle 是另一批 12 个 anchor，各有 32×8 分支。|
|Cup|H10 → 至多 10|phase1/formal 的 Max/Min pools、被选动作、pick、scores 及图像观测均存在；独立 trace 的 absolute_joint_chunk 可复核；使用已验证 replay 几何。|用初始杯子 x 与专家脚本确定工作臂，标为脚本指定臂。没有对应本批 K32 的 8 次风险标签。Cup 旧 MC 采用不同的判别器奖励。|
|Clock|H50 → 至多前 10|正式 trajectory.npz 的 pools 每决策 (32,10,14)，scores、actions、state、features、geometry 与 JSON pick 齐全。保存器对每个 H50 响应先切 [:10] 再落盘。|H11–50 和全 H50 不可用；scene.arm 确定任务臂，闭环每个种子只执行一条所选分支。|
三者均逐文件验证选中候选与记录动作；终止时最后一个 action chunk 可以只执行一部分。JG EGR 六组是另一台机器的独立闭环归档，本分析不把它与 Ubuntu 逐状态配对。数据量及 EGR 首池逐元素比较见下方生成的实测审计、SOURCE_MANIFEST.json 和 first_pool_audit.csv。

## 原盘核对结果

|任务与原盘|Random 池|历史/任务 MC Max 池|MC Min 池|额外 EGR− Max / Min 池|
|---|---:|---:|---:|---:|
|Ubuntu Shoes|4,535|4,757|4,581|4,479 / 4,695|
|Ubuntu Cup|2,549|2,650|2,444|—|
|Ubuntu Clock|932|951|1,005|—|

每臂 100 个独立重置的正式场景，表内是查询池数。Native 是普通单次动作采样。闭环分析从每任务 MC Max 选定 400 个真实状态。读取文件的 SHA256、冻结模型及各维度归一化尺度均记录在 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。归档的绝对命令用于评分和追踪，模拟器在发送夹爪命令时将其裁到 [0,1]，单位不等同于物理开口宽度。Shoes 是双臂任务。Cup 的工作臂来自专家规则（初始杯子 x>0 取右）；Clock 来自该场景的 arm 记录。

**Shoes 首池。** 历史 MC Max、Min 对 Random 的 100 个首池观测、候选和噪声逐一匹配。EGR− Max、Min 相对历史 Random 都是观测 100/100、噪声 100/100、候选字节 0/100。按 seed、索引、H、维度对齐后，两组的关节 MAE 均为 0.180 mrad、RMSE 0.295 mrad、最大绝对差 3.084 mrad；夹爪分别为 0.000285、0.000397、0.001953 命令单位。所有坐标作为无物理含义的数值校验时，MAE 0.000195、RMSE 0.000312、最大绝对差 0.003084。数值差本身无法确定软件层面的成因。[逐场景](first_pool_audit.csv)

**Cup 和 Clock 首池。** Cup 三种 K32 策略首观测匹配 100/100。Max、Min 分别对 Random 的噪声匹配 100/100，float32 候选数值完全相等均为 0/100，关节 RMSE 分别为 0.174 和 0.177 mrad。Clock 的三种 K32 策略首观测与首池同时匹配 100/100。此后 state/seed/index 的共同编号不能证明处于相同状态。[Cup 数值审计](plot_data/cup_first_numeric.csv) · [首状态记录](plot_data/first_obs_pools.csv)

**特征与评分一致性。** 历史 Shoes 在线单帧编码，reached 文件在轨迹结束后以多帧批量编码同一批图像。使用存档特征重算 MC 后，相比正式原始分数的最大绝对差为 0.01055，中位绝对差为 0.00153，池内平均排名相关为 0.99994，最高分索引匹配 399/400。原始动作选择始终用正式落盘分数核实；六模型交叉评分共享同一份归档特征和候选。所有 12 个 Oracle × 6 个模型另用历史逐候选分数做独立复核，最大绝对差小于 0.000011。Oracle 指标使用复核过的原存档分数。

**阶段与 unavailable 项。** Shoes 用两鞋相对初始高度 4 cm 和原存档的目标 XY 容差 5 cm；Cup 用升高 3 cm 和距杯垫中心 5 cm。用截至当时的几何记录判定已抬起，靠近目标本身不证明正确放置或朝向。缺少可靠的逐决策抓取、实际按压力或按钮行程标签。Clock 用真实记录的钟体/按钮区域接触，button_contact 是空间代理，precontact 是当前无接触且此前未触及按钮，可能包括先前碰过钟体的状态。统计同时保留进度四分位。Cup、Clock 的同状态多分支 QF/QD 未在本批归档中发现；单条实际轨迹的最终失败不作为其余 31 个候选的标签。已检查 JG 正式轨迹中的 states、reached_features、chunks、scores、executed 和 contact；它们来自独立 EGR 测评，仅作为来源审计，不与 Ubuntu 拼为动作对。Clock H11–50、物体空间末端动作距离、确切的抓取/按压阶段及跨任务统一的有效动作阈值均 unavailable。
