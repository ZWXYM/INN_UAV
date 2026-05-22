# 面向异步多传感器飞行日志的液体神经网络无人机故障检测

本文档是一份与当前项目代码和结果表对齐的论文内容草案。它的作用不是直接替代最终论文，而是先确定论文主线、章节结构、方法叙事、实验结论边界和后续需要补齐的证据。当前可用数值主要来自 `results/cache/pre_SEAD_V1_RUN1.pkl` 及其导出的表格，因此应按 `PRE single split` 结果使用；正式投稿前建议用完整 5 折结果替换。

## 1. 论文定位

建议将论文定位为一篇以 LNN/CfC 为核心的无人机多传感器故障检测论文。它的核心卖点不是简单地把 LNN 当作又一个时序分类器，而是突出 LNN 能够直接处理多速率、异步到达的传感器事件流。传统 LSTM、GRU、Transformer 等基线通常需要先把 IMU、GPS、气压、姿态和控制量等传感器重采样到统一 25 Hz 时间轴，再在同步窗口上训练模型；这种处理会引入插值、掩码或时间嵌入设计，也可能削弱原始事件间隔中携带的状态变化信息。本文的 LNN-Raw 方案保留真实事件间隔 `Delta t`，并将最新状态、观测掩码、特征年龄和传感器身份一起输入 CfC 单元，使模型在连续时间隐状态中学习故障前后的动力学变化。

建议英文题目：

Asynchronous Liquid Neural Networks for UAV Fault Detection from Multi-Rate Flight Logs

建议中文题目：

面向多速率飞行日志的异步液体神经网络无人机故障检测方法

## 2. 摘要草案

无人机飞行日志通常由多种采样频率不同的传感器组成，例如 IMU、GPS、气压计、姿态角和执行器控制量。现有深度故障检测方法往往先将这些传感器同步到统一时间轴，再使用 LSTM、GRU 或 Transformer 进行序列建模；然而，同步插值会改变原始事件流的时间结构，并可能在传感器低频、缺包或时间戳扰动条件下引入额外偏差。为此，本文提出一种基于液体神经网络的异步无人机故障检测框架。该框架以 Closed-form Continuous-time Neural Network 作为连续时间主干，直接接收按真实时间排序的传感器事件，并显式编码事件间隔、观测掩码、特征新鲜度和传感器身份。实验在 UAV-SEAD 和 ALFA 飞行日志场景下，将所提 LNN-Raw 与 LSTM+Interpolation、GRU-D、GRU+Interpolation、Transformer、Time2Vec-Transformer 和 EKF 参考基线进行比较。当前 UAV-SEAD 单划分结果显示，LNN-Raw 在 F1 上接近最强同步 LSTM 基线，并明显优于 LNN-Uniform Delta t、GRU-D、GRU+Interpolation 和 Transformer；同时，其告警延迟相较 LSTM+Interpolation、Transformer 和 Time2Vec-Transformer 显著降低。进一步的时间戳抖动和 GPS 丢包实验表明，真实 Delta t 对 LNN 的鲁棒性和检测性能具有关键作用。上述结果说明，异步连续时间建模是无人机飞行故障检测中值得进一步发展的方向。

## 3. 引言主线

引言可以按三段展开。第一段讲应用背景：无人机自主飞行依赖状态估计和控制闭环，传感器异常、执行器异常或状态估计偏差会影响飞行安全，因此需要能在飞行过程中尽早给出故障告警的时序检测模型。第二段讲问题本质：真实飞行日志不是规则采样的单一时间序列，而是由多个传感器以不同频率异步产生的事件流。把所有传感器强行同步到固定采样网格虽然便于使用常规深度模型，但会引入插值依赖，并把真实事件间隔从一等公民降级为预处理副产物。第三段引出方法：LNN/CfC 天然适合连续时间状态更新，因此本文把无人机多传感器日志建模为异步事件序列，让模型在每个事件到达时根据真实 Delta t 更新隐状态，从而在不依赖统一重采样假设的情况下完成故障检测。

可以明确提出四个研究问题。第一，LNN-Raw 是否能够在不进行同步插值的情况下达到与强同步基线相近的检测性能。第二，真实事件间隔 Delta t 对检测性能的贡献有多大。第三，在时间戳抖动和 GPS 丢包等扰动下，异步建模是否更稳定。第四，LNN 的事件级在线更新是否能带来更适合部署的告警特性。

## 4. 主要贡献

本文的第一项贡献是提出一个面向无人机异步多传感器日志的 LNN-Raw 故障检测框架。该框架直接使用事件流输入，并在 CfC 单元中使用真实 Delta t 更新连续时间隐状态，避免把多速率传感器预先压平成固定频率序列。

第二项贡献是设计了与同步基线对齐的实验协议。LNN-Raw 和 LNN-Uniform Delta t 对比真实时间间隔的作用；LSTM+Interp、GRU+Interp、Transformer 和 Time2Vec-T 表示常见同步深度模型；GRU-D 作为显式缺失/插值掩码建模的强基线；EKF 可作为物理状态估计参考。

第三项贡献是提供面向飞行日志特点的鲁棒性评估。除了主检测指标外，实验加入时间戳抖动、GPS 丢包和故障类型乘以时间戳抖动交叉分析，使结论不只停留在单一 F1 数值，而是解释模型在多速率、低频传感器和扰动条件下的行为差异。

第四项贡献是给出工程可复现实验链路。项目将训练、推理缓存、论文图表生成和 Web Demo 拆分为独立模块，评估阶段保存 pkl，绘图阶段从 pkl 统一导出论文图和 Excel 表格，便于后续复现实验和替换正式 5 折结果。

## 5. 方法内容

### 5.1 数据表示

每条飞行日志被表示为两种互相对照的数据形式。同步形式将所有传感器插值到 25 Hz 时间轴，形成 `T x 22` 的规则序列，并记录插值掩码，供 LSTM、GRU、GRU-D 和 Transformer 类模型使用。异步形式保留原始事件顺序，每个事件包含时间戳、传感器 ID、事件间隔 Delta t、标签和 22 维槽位化特征。22 维特征由 IMU、GPS local、GPS global、气压/空速、roll、pitch 和 RC/control 等传感器槽位组成。

LNN-Raw 的实际输入在 22 维最新状态基础上扩展为更适合异步建模的表示：22 维 latest state 描述当前可见的全传感器状态，22 维 observed mask 表示哪些特征在当前事件中被观测到，22 维 age-since-update 表示各特征距上次更新的归一化时间，7 维 sensor one-hot 表示事件来源。因此当前配置下 LNN 输入维度为 73。这个设计的含义是，模型不只看到“当前值是多少”，还看到“这个值是否刚刚更新、已经过期多久、来自哪个传感器”。

### 5.2 LNN-Raw 主干

LNN-Raw 使用 CfC 作为连续时间递归单元。对窗口内第 t 个异步事件，模型接收增强后的事件特征和真实 Delta t，并据此更新隐状态。由于 CfC 的时间门控显式依赖时间间隔，模型可以区分两个数值相同但到达节奏不同的事件上下文。对于 UAV 日志而言，这一点很关键，因为 IMU 高频变化、GPS 低频更新和控制量变化的相对时序本身可能携带故障征兆。

本文还设置 LNN-Uniform Delta t 消融组。该组输入特征与 LNN-Raw 相同，但把窗口内真实 Delta t 替换为均匀时间间隔。若 LNN-Raw 显著优于该组，就能说明收益并非仅来自 CfC 参数量或输入增强，而来自真实异步时间结构。

### 5.3 训练目标与模型选择

故障帧在飞行日志中通常少于正常帧，因此训练采用 Focal Loss 以降低多数类简单样本对梯度的支配。模型选择不只看 F1，还使用 `Composite = F1 - lambda x FAR` 的综合评分，并设置最小召回率与 FAR 上限来拒绝“几乎全判正常”的退化解。LNN 组还支持阈值扫描，以缓解概率校准偏保守导致的固定 0.5 阈值损失。

### 5.4 基线模型

同步基线包括 LSTM+Interp、GRU+Interp 和 Transformer，它们均在 25 Hz 插值序列上运行。GRU-D 使用插值/缺失掩码和时间衰减机制，是面向不规则多变量时间序列的强相关基线。Time2Vec-T 在 Transformer 中加入可学习时间表示，用于检验“显式时间嵌入是否足以替代连续时间状态更新”。此外，EKF 可作为传统状态估计参考，但由于输入维度和建模目标不同，建议在论文中把它写作 reference baseline，而不是直接作为深度模型等价对照。

## 6. 实验设计

主实验建议以 UAV-SEAD 为主要结果集，以 ALFA 作为补充或迁移验证集。UAV-SEAD 数据量更大，适合展示模型比较和鲁棒性分析；ALFA 包含真实固定翼故障场景，适合展示方法对控制面和发动机故障日志的适用性。

评价指标应包括 Precision、Recall、F1、AUC、FAR 和 Detection Latency。F1 反映故障检测平衡能力，FAR 控制误报风险，Detection Latency 体现告警及时性。由于安全场景中低误报和早告警同样重要，论文中不宜只按 F1 排名，应强调 F1、FAR 和延迟之间的权衡。

建议实验组如下：

| 组别 | 名称 | 输入形式 | 作用 |
|---|---|---|---|
| A | LNN-Raw | 异步事件流 + 真实 Delta t | 主方法 |
| C | LNN-Uniform Delta t | 异步事件流 + 均匀 Delta t | 消融真实时间间隔 |
| B | LSTM+Interp | 25 Hz 同步插值序列 | 强同步 RNN 基线 |
| D | GRU-D | 同步序列 + 插值掩码/时间衰减 | 不规则缺失建模基线 |
| E | GRU+Interp | 25 Hz 同步插值序列 | 标准 GRU 基线 |
| G | Transformer | 25 Hz 同步插值序列 | 注意力基线 |
| H | Time2Vec-T | 同步序列 + 时间嵌入 | 时间感知 Transformer |
| F | EKF | 低维状态估计输入 | 传统参考基线 |

## 7. 当前结果可写结论

当前 `PRE single split` 的 UAV-SEAD 主结果如下。LNN-Raw 获得 F1=0.3473、Precision=0.6976、Recall=0.2312、FAR=0.9971%、AUC=0.8580，检测延迟约 9.38 s。LSTM+Interp 的 F1=0.3573，略高于 LNN-Raw 0.0100，但其检测延迟约 108.75 s，是 LNN-Raw 的 11.59 倍。Time2Vec-T 的 F1=0.3436，与 LNN-Raw 接近，并具有更高 AUC=0.9058 和更低 FAR=0.3093%，但检测延迟约 121.21 s。Transformer 的 FAR 最低之一，但 Recall=0.1548，F1=0.2593，说明其在固定阈值下偏保守。

与 LNN-Uniform Delta t 的对比是本文最重要的消融证据之一。LNN-Uniform Delta t 的 F1=0.2921，比 LNN-Raw 低 0.0552，Recall 也从 0.2312 降至 0.1840。这说明在相同 CfC 主干和相同输入增强下，真实事件间隔对故障检测具有明确贡献。这个结果应作为方法章节和实验章节之间的关键闭环：论文不是泛泛说 LNN 有连续时间能力，而是通过消融证明真实 Delta t 在 UAV 故障检测中有用。

与 GRU-D、GRU+Interp 和 Transformer 相比，LNN-Raw 分别高出 0.0723、0.0522 和 0.0880 F1。Bootstrap CI 表中，LNN-Raw 相对 GRU-D、GRU+Interp 和 Transformer 的区间不重叠，可作为“在当前单划分预测池化统计下更优”的证据；相对 LSTM+Interp、LNN-Uniform Delta t 和 Time2Vec-T 的区间存在重叠，因此正式论文中应避免写成显著优于这些模型，只能写成性能接近或趋势更优。

阈值敏感性结果还显示，若使用最优阈值而不是固定 0.5，LNN-Raw 的 F1 可从 0.3473 提升到 0.4676，增益为 0.1203，对应 FAR=4.3544%。这一点可作为后续版本的重要改进方向：在安全约束允许 FAR 小于 5% 的条件下，阈值校准能显著提高召回和 F1。由于所有模型在阈值校准后都会提升，最终论文应把该实验写成“部署阈值选择分析”，不要只用它单方面强化 LNN。

## 8. 鲁棒性实验叙事

时间戳抖动实验表明，LNN-Raw 在 0 到 200 ms 抖动范围内 F1 从 0.3473 变为 0.3519，绝对变化为 +0.0046；LSTM+Interp 从 0.3570 降至 0.3451，绝对变化为 -0.0119；GRU-D 从 0.2717 降至 0.2173，绝对变化为 -0.0544。这个结果可以写成：LNN-Raw 对时间戳扰动保持稳定，而 GRU-D 对轻微抖动特别敏感，说明显式缺失衰减机制并不一定能在带重建误差的飞行日志中保持稳定。

GPS 丢包实验显示，LNN-Raw 在 80% GPS dropout 下 F1 从 0.3473 降至 0.3307，下降 0.0166；LNN-Uniform Delta t 从 0.2921 降至 0.2654，下降 0.0267；Time2Vec-T 从 0.3436 降至 0.3052，下降 0.0384。LSTM+Interp 在该实验中变化很小，但这可能与同步插值对缺包的遮蔽效应有关。论文中可以把这部分写为：GPS 丢包实验不仅比较模型鲁棒性，也揭示同步插值可能把传感器缺失从模型输入中部分平滑掉，因此解释时要区分“真实感知缺包”和“预处理遮蔽缺包”。

## 9. 图表安排

建议主文图表如下。Figure 1 展示异步多传感器日志与同步插值时间轴之间的差异，突出 IMU、GPS 和姿态/气压传感器的采样频率不一致。Figure 2 展示模型总体 ROC 或 F1-CI 对比。Figure 3 展示典型飞行序列中的故障时间线、预测概率和告警延迟。Figure 4 展示 LNN-Raw 与 LNN-Uniform Delta t、LSTM+Interp、GRU-D 的核心消融。Figure 5 展示训练收敛曲线。Figure 6 展示时间戳抖动鲁棒性。Figure 7 展示 GPS 丢包鲁棒性。Figure 8 展示故障类型乘以时间戳抖动热力图。

建议主表包括 Main Results、Ablation Study、Robustness Degradation、Threshold Sensitivity 和 Runtime/Deployment Assumptions。Runtime 表中需要谨慎表述：当前公平测速结果支持 LNN 具有事件级在线更新能力和亚毫秒级事件更新潜力，但不能简单宣称 LNN 的原始 forward runtime 一定快于所有批处理基线，因为融合 LSTM/Transformer 的窗口前向在 GPU 上可能非常快。更稳妥的表述是：LNN 的优势在于流式异步更新和较早告警，而非所有计算形态下的绝对最短 forward 时间。

## 10. 相关工作组织

相关工作可以分为三类。第一类是 UAV 故障检测数据集与方法，重点介绍 ALFA 和 UAV-SEAD，并说明当前研究越来越关注真实飞行日志而不只是仿真数据。第二类是不规则多变量时间序列建模，包括 GRU-D、插值/掩码机制和 Time2Vec 等时间表示方法。第三类是连续时间神经网络与液体神经网络，包括 Liquid Time-constant Networks 和 CfC，强调它们显式建模连续时间动态，因此适合多速率传感器事件流。

建议引用但需在正式稿中补齐 BibTeX：

- Hasani et al., Liquid Time-constant Networks, AAAI 2021. https://arxiv.org/abs/2006.04439
- Hasani et al., Closed-form Continuous-time Neural Networks, Nature Machine Intelligence 2022. https://www.nature.com/articles/s42256-022-00556-7
- Che et al., Recurrent Neural Networks for Multivariate Time Series with Missing Values, Scientific Reports 2018. https://www.nature.com/articles/s41598-018-24271-9
- Kazemi et al., Time2Vec: Learning a Vector Representation of Time, arXiv 2019. https://arxiv.org/abs/1907.05321
- Keipour et al., ALFA: A Dataset for UAV Fault and Anomaly Detection, IJRR 2021. https://www.ri.cmu.edu/publications/alfa-a-dataset-for-uav-fault-and-anomaly-detection/
- Kabaoglu and Sariel, UAV-SEAD: State Estimation Anomaly Dataset for UAVs, arXiv 2026. https://arxiv.org/abs/2602.13900

## 11. 当前论文最稳妥的结论

基于当前项目结果，最稳妥的论文结论是：LNN-Raw 在无需同步插值的情况下，可以达到接近最强同步 LSTM 和 Time2Vec-Transformer 的检测性能，并在真实 Delta t 消融、时间戳抖动鲁棒性和告警延迟方面展现出清晰优势。真实 Delta t 是该方法的关键因素，因为 LNN-Uniform Delta t 在相同主干下明显退化。与此同时，当前结果仍是单划分 PRE 评估，且最强同步 LSTM 在固定阈值 F1 上略高于 LNN-Raw，因此最终论文不应宣称 LNN 全面支配所有基线，而应把贡献聚焦在异步建模、真实时间间隔有效性、鲁棒性和流式告警能力上。

## 12. 下一步需要补齐

投稿前建议优先补齐完整 5 折 UAV-SEAD 结果，并将所有主表中的 `F1_Std` 和 CI 更新为 5 折口径。其次应决定主文使用固定阈值还是安全约束下的校准阈值；如果使用校准阈值，需要所有模型统一按验证集选择阈值，并报告 FAR 约束。第三，应补充 ALFA 结果或把 ALFA 作为外部验证，展示方法在固定翼故障日志上的泛化。第四，建议在方法图中明确 LNN-Raw 的 73 维输入构成和 CfC 更新流程，这会让审稿人更容易看出本文与普通 RNN/Transformer 的差异。
