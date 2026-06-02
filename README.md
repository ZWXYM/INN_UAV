# LNN-UAV：面向多速率飞行日志的异步液体神经网络无人机故障检测

> **Asynchronous Liquid Neural Networks for UAV Fault Detection from Multi-Rate Flight Logs**

本项目实现并评估了以液体神经网络（Liquid Neural Network / CfC）为核心的无人机故障检测系统，与多种同步基线模型进行系统对比实验，支持两个公开飞行数据集（ALFA、UAV-SEAD），并附有交互式 Web Demo 和推理速度基准测试工具。

---

## 目录

1. [研究背景与动机](#1-研究背景与动机)
2. [方法概述](#2-方法概述)
3. [实验组划分](#3-实验组划分)
4. [数据集](#4-数据集)
5. [特征设计](#5-特征设计)
6. [项目目录结构](#6-项目目录结构)
7. [脚本分工与调用层级](#7-脚本分工与调用层级)
8. [环境安装](#8-环境安装)
9. [数据准备](#9-数据准备)
10. [配置文件说明](#10-配置文件说明)
11. [推荐工作流](#11-推荐工作流)
12. [评估与指标](#12-评估与指标)
13. [输出格式与路径](#13-输出格式与路径)
14. [Web Demo](#14-web-demo)
15. [推理速度基准](#15-推理速度基准)
16. [pkl 缓存结构](#16-pkl-缓存结构)
17. [模型保存格式](#17-模型保存格式)
18. [常见问题](#18-常见问题)
19. [旧命令替代关系](#19-旧命令替代关系)

---

## 1. 研究背景与动机

无人机飞行日志由 IMU、GPS（全局/本地）、空速、姿态和执行器输出等多源传感器共同构成，各传感器**采样频率和到达时刻各不相同**（异步多速率特性）：

| 传感器 | 典型频率 |
|--------|---------|
| IMU（角速度 + 线加速度） | 50–100 Hz |
| GPS 全局位置 | ~4 Hz |
| GPS 本地位置/速度 | 中频 |
| 空速 | 20–25 Hz |
| 姿态（Roll/Pitch） | 20–25 Hz |
| 执行器输出（RC Out） | 中频 |

常规做法是将日志**插值到统一 25 Hz 网格**，再输入 LSTM、GRU 等同步序列模型。这种流程虽然方便，但存在以下隐患：

- 插值生成的填充值与真实观测混合，可能**改变故障边界附近的时序形态**；
- 丢失了事件到达节奏（Δt）、观测新鲜度（age since last update）等信息；
- 低频传感器（如 GPS，约 4 Hz）在 25 Hz 网格上大量重复填充，弱化了真实缺失过程。

**液体神经网络（Liquid NN / CfC）** 能够根据真实时间间隔 Δt 更新连续时间隐状态，天然适合多速率传感器流。本项目以实证方式回答：**真实 Δt 是否对故障检测有贡献？异步事件流表示能否减少对插值的依赖？**

---

## 2. 方法概述

### LNN-Raw（A 组）

核心方法。将飞行日志表示为**原始异步事件流**，每个事件包含：

- `Δt`：距上一个事件的真实时间间隔（秒）
- `sensor_id`：传感器类型 one-hot（7 维）
- `features`：当前传感器观测值（稀疏填充至 22 维槽位）
- `observed_mask`：标记哪些槽位有真实观测（22 维）
- `age_since_update`：各维度距上次观测的归一化经过时间（22 维）

模型使用 **CfC（Closed-form Continuous-time RNN）**，输入特征维度为 22 + 22 + 22 + 7 = **73 维**，隐藏单元 128，总参数约 92K。CfC 利用真实 Δt 做连续时间状态更新，逐事件递推。

### LNN-UniformΔt（C 组）

消融实验。与 A 组共享完整的输入增强和模型结构，唯一区别是将真实 Δt **替换为窗口内均匀步长**。通过 A vs C 对比，隔离真实时间间隔的独立贡献。

### 同步基线（B/D/E/H 组）

同步基线将飞行日志插值至 25 Hz 固定网格（步长 40ms，窗口 200 步 = 8 秒），再输入各种循环/注意力模型：

- **B 组 LSTM+Interp**：标准 LSTM，隐藏 128，参数 ~77.6K
- **D 组 GRU-D**：缺失感知 GRU，附加插值 mask 和时间衰减信息
- **E 组 GRU+Interp**：标准 GRU，隐藏 128，参数 ~57.7K
- **H 组 Time2Vec-Transformer**：显式时间编码 + Transformer，d=64，heads=4，参数 ~68K

### EKF（F 组）

扩展卡尔曼滤波传统基线，使用 Mahalanobis 距离做残差检测，用 Numba JIT 加速。

---

## 3. 实验组划分

| 组别 | 方法 | 输入形式 | 角色 |
|------|------|----------|------|
| **A** | LNN-Raw | 异步事件流 + 真实 Δt + 输入增强 | **主方法** |
| **C** | LNN-UniformΔt | 异步事件流 + 均匀 Δt + 输入增强 | 真实 Δt 消融 |
| **B** | LSTM + Interpolation | 25 Hz 同步插值序列 | 常规同步循环基线 |
| **D** | GRU-D | 25 Hz 同步序列 + 缺失/时间衰减掩码 | 缺失感知同步基线 |
| **E** | GRU + Interpolation | 25 Hz 同步插值序列 | 标准门控循环基线 |
| **H** | Time2Vec-Transformer | 25 Hz 同步序列 + 显式时间编码 | 时间编码同步基线 |
| **F** | EKF | 同步状态估计残差 | 传统参考基线 |

所有参数量均在同一数量级（60–92K），满足论文"参数量对齐（parameter-matched）"要求。

---

## 4. 数据集

### ALFA（阶段一，外部验证）

- 无人机飞行测试日志，包含多种注入故障
- 格式：ULog（`.ulg`），已预处理为 `.pkl` 序列
- 放置路径：`data/alfa/processed/`
- 序列数量相对较少（训练约 36 条/折），对正则化要求更高

### UAV-SEAD（阶段二，主实验）

- 约 1001 条飞行序列，数据量约为 ALFA 的 22 倍
- 格式：CSV 列式存储，内存效率高（~10 MB/条 vs ALFA ~35 MB/条）
- 通过脚本从 Hugging Face 下载：

```bash
python src/download_uav_sead.py
```

- 若需鉴权，请先设置环境变量：

```bash
# Windows
set HF_TOKEN=your_token_here
# Linux / macOS
export HF_TOKEN=your_token_here
```

---

## 5. 特征设计

### 传感器与特征维度

| 传感器 ID | 名称 | 维度 | 槽位范围 | 内容 |
|-----------|------|------|----------|------|
| 0 | IMU | 6 | 0–5 | 角速度 xyz + 线加速度 xyz |
| 1 | GPS 全局 | 3 | 19–21 | 纬度、经度、高度 |
| 2 | GPS 本地 | 6 | 6–11 | 位置 xyz + 速度 xyz |
| 3 | 空速 | 1 | 12 | airspeed |
| 4 | Roll | 1 | 13 | 横滚角 |
| 5 | Pitch | 1 | 14 | 俯仰角 |
| 6 | RC Out | 4 | 15–18 | 执行器通道 0–3 |

**总基础特征维度：22**

### A/C 组 LNN 完整输入构成

```
22  latest_state（累积最新传感器状态，替代稀疏事件值）
+22  observed_mask（当前事件真实更新了哪些槽位，二值掩码）
+22  age_since_update（各维度距上次真实观测的归一化经过时间，[0,1]）
+ 7  sensor_one_hot（当前事件来自哪个传感器，7 类 one-hot）
─────────────────────────────────────────────────────
= 73  实际输入维度（input_dim）
```

`latest_state` 利用 **lookback 预热**（默认回溯 150 个事件，约 1.5 秒）填充窗口头部，避免 GPS 等低频传感器因尚未出现而产生全零冷启动。

---

## 6. 项目目录结构

```text
INN_UAV/
├── src/                          # 全部源码
│   ├── config_paths.py           # 路径管理（PROJECT_ROOT、data/models/results 路径）
│   ├── data_loader.py            # 数据加载、解析、归一化、FlightSequence 容器
│   ├── metrics.py                # 统一指标计算（F1、AUC、FAR、延迟、Bootstrap CI）
│   ├── train_lnn.py              # LNN（A/C 组）训练脚本
│   ├── train_baselines.py        # 基线（B/D/E/H 组）训练脚本
│   ├── ekf_estimate.py           # EKF（F 组）估计脚本
│   ├── pre_train_lnn.py          # LNN 快速单折 PRE 训练（包装 train_lnn.py）
│   ├── pre_train_baselines.py    # 基线快速单折 PRE 训练
│   ├── pre_ekf_estimate.py       # EKF PRE 估计
│   ├── run_alfa.py               # ALFA 一键正式 5 折训练（LNN + Baseline + EKF）
│   ├── run_sead.py               # SEAD 一键正式 5 折训练
│   ├── pre_run_alfa.py           # ALFA 一键 PRE 快速训练
│   ├── pre_run_sead.py           # SEAD 一键 PRE 快速训练
│   ├── evaluate.py               # 正式 5 折评估 → 保存 pkl（不生成图）
│   ├── pre_evaluate.py           # PRE 快速评估 → 保存 pkl（不生成图）
│   ├── plot_from_pkl.py          # 从 pkl 生成所有论文图和 Excel 表格
│   ├── demo_web.py               # Streamlit 交互式 Web Demo
│   ├── benchmark_inference.py    # 推理速度与部署形态基准测试
│   ├── check_env.py              # 环境依赖检查
│   ├── inspect_csv.py            # UAV-SEAD CSV 格式诊断
│   ├── inspect_uav_sead.py       # UAV-SEAD 序列内容检查
│   ├── download_uav_sead.py      # 从 Hugging Face 下载 UAV-SEAD
│   ├── pkl_editor.py             # pkl 缓存手动编辑工具
│   └── ...
├── config_alfa.yaml              # ALFA 数据集配置
├── config_sead.yaml              # UAV-SEAD 数据集配置
├── requirements.txt              # Python 依赖
├── data/
│   ├── alfa/processed/           # ALFA 预处理序列（.pkl）
│   └── uav_sead/raw/             # UAV-SEAD 原始数据（下载后放此处）
├── models/
│   ├── lnn/best/                 # ALFA LNN 最优模型检查点（.pth）
│   ├── lnn_sead/best/            # SEAD LNN 最优模型
│   ├── baselines/best/           # ALFA 基线最优模型
│   ├── baselines_sead/best/      # SEAD 基线最优模型
│   ├── ekf/                      # ALFA EKF 参数
│   └── ekf_sead/                 # SEAD EKF 参数
├── cache/                        # 数据缓存（序列 pkl）
└── results/
    ├── cache/                    # 评估结果缓存（.pkl）
    ├── figures/                  # 论文图（PDF/PNG）
    ├── tables/                   # 汇总表格（.xlsx）
    └── logs/                     # 训练日志（Excel + TensorBoard）
```

---

## 7. 脚本分工与调用层级

| 层级 | 脚本 | 职责 | 典型输出 |
|------|------|------|---------|
| **数据与工具** | `data_loader.py`, `metrics.py`, `config_paths.py` | 数据解析、缓存、归一化、指标计算、路径管理 | `cache/`、内存对象 |
| **环境诊断** | `check_env.py`, `inspect_csv.py`, `inspect_uav_sead.py`, `download_uav_sead.py` | 环境检查、数据格式诊断、SEAD 下载 | 终端输出 |
| **正式训练** | `train_lnn.py`, `train_baselines.py`, `ekf_estimate.py` | 5 折交叉验证训练：A/C、B/D/E/H、F 组 | `models/lnn*/`, `models/baselines*/`, `models/ekf*/` |
| **PRE 训练** | `pre_train_lnn.py`, `pre_train_baselines.py`, `pre_ekf_estimate.py` | 单一划分快速原型训练 | `models/pre_*/` |
| **一键入口** | `run_alfa.py`, `run_sead.py`, `pre_run_alfa.py`, `pre_run_sead.py` | 按数据集串联所有训练脚本 | 模型文件 |
| **评估缓存** | `evaluate.py`, `pre_evaluate.py` | 只做推理、指标计算、保存 pkl | `results/cache/*.pkl` |
| **绘图制表** | `plot_from_pkl.py` | 从 pkl 生成论文图和 Excel 表格 | `results/figures/`, `.xlsx` |
| **Web Demo** | `demo_web.py` | 交互式序列选择、推理可视化、导出 | 浏览器界面 |
| **推理速度** | `benchmark_inference.py` | 推理延迟与部署形态基准测试 | `results/tables/*.xlsx` |

**职责边界原则**：

1. `evaluate.py` / `pre_evaluate.py` **只保存 pkl**，不生成 Excel、PNG、PDF。
2. `plot_from_pkl.py` **统一负责**所有图像和表格导出。
3. 以 pkl 为中间层，评估与可视化完全解耦，支持随时从缓存重新绘图。

---

## 8. 环境安装

**Python 版本**：建议 3.9 或更高。

```bash
# 创建虚拟环境
python -m venv .venv

# 激活（Windows PowerShell）
.\.venv\Scripts\Activate.ps1

# 激活（Linux / macOS）
source .venv/bin/activate

# 升级 pip
pip install -U pip

# 安装核心依赖
pip install torch ncps pandas numpy scikit-learn scipy matplotlib tensorboard openpyxl tqdm pyyaml filterpy numba streamlit plotly pyulog huggingface_hub
```

**关键依赖版本说明**：

| 包 | 最低版本 | 说明 |
|----|---------|------|
| `torch` | ≥ 2.0.0 | 支持 `torch.compile`（可选加速基线） |
| `ncps` | ≥ 0.0.7 | **必须 ≥ 0.0.7**，支持 `timespans` 参数 |
| `scipy` | ≥ 1.9.0 | Wilcoxon 检验 / Friedman 检验 |
| `filterpy` | ≥ 1.4.5 | EKF 实现（F 组） |
| `numba` | ≥ 0.57.0 | EKF Mahalanobis 距离 JIT 加速（可选，缺失时回退 numpy） |

**验证安装**：

```bash
python src/check_env.py
```

---

## 9. 数据准备

### ALFA 数据集

将预处理后的序列 pkl 文件放入：

```text
data/alfa/processed/
```

### UAV-SEAD 数据集

使用脚本从 Hugging Face 自动下载：

```bash
python src/download_uav_sead.py
```

下载后数据将位于：

```text
data/uav_sead/raw/
```

下载前建议检查数据格式：

```bash
# 查看 CSV 结构
python src/inspect_csv.py

# 查看序列内容
python src/inspect_uav_sead.py
```

---

## 10. 配置文件说明

项目使用两份配置文件，分别对应两个数据集：

### `config_alfa.yaml`

针对 ALFA 数据量小（约 36 条训练序列）的特点做了针对性调优：

```yaml
# 关键配置摘录
epochs: 400
batch_size: 256
num_workers: 8

# LNN 专用（A/C 组）
lnn_units: 128             # CfC 隐藏单元数
lnn_dropout: 0.15          # 较强正则（数据少，防止过拟合）
focal_alpha_lnn: 0.5       # 正类（故障）平衡权重
lr_scheduler_lnn: cosine_warmrestart  # 周期重启，每 50 epoch 一次
lnn_window_sec: 8.0        # 时间窗口长度（秒）
lnn_time_stride_sec: 0.5   # 窗口滑步（较小，增加训练样本数）
lnn_max_events_per_window: 300

# 基线专用（B/D/E/H 组）
baseline_lstm_hidden: 128  # LSTM ~77.6K，与 LNN 92K 量级对齐
baseline_transformer_d_model: 64
```

### `config_sead.yaml`

针对 SEAD 数据量大（约 1001 条）做了调整：

```yaml
epochs: 50                 # 数据量充足，收敛更快
batch_size: 1024
num_workers: 5

lnn_dropout: 0.05          # 数据充足，轻度正则即可
lr_scheduler_lnn: cosine   # 稳定收敛，不需要 warm restart
lnn_time_stride_sec: 1.0   # 步长放大，避免产生过多重复窗口
window_stride: 50          # 同步基线滑步 2 秒
```

### 通用配置项

| 参数 | 说明 |
|------|------|
| `focal_alpha` / `focal_alpha_lnn` | Focal Loss 正类权重，缓解类别不平衡 |
| `focal_gamma` | Focal Loss 聚焦指数（默认 2.0） |
| `composite_far_weight` | 综合评分 FAR 惩罚系数（composite = F1 − w×FAR） |
| `min_recall_threshold` | 低于此 Recall 视为退化解，不保存 best 模型 |
| `max_far_threshold` | FAR 硬门槛（None=关闭） |
| `enable_threshold_sweep` | 是否在验证集上扫描最优阈值（仅 A/C 组） |
| `jitter_levels_ms` | 合成时间戳抖动强度列表（鲁棒性实验） |
| `gps_dropout_rates` | GPS 丢包率列表（鲁棒性实验） |
| `lnn_gps_aug_dropout_rate` | 训练时 GPS 丢包增强（0.0=关闭） |

**Windows 多进程说明**：若遇到 `OSError` 或 DataLoader 崩溃，请将 `num_workers` 设为 `0`：

```yaml
num_workers: 0
```

---

## 11. 推荐工作流

所有命令均在**项目根目录**执行。

### 11.1 PRE 快速流程（单一划分，适合原型验证）

**步骤 1：训练 PRE 模型**

```bash
# ALFA PRE 训练（LNN + 基线 + EKF，断点续训）
python src/pre_run_alfa.py --resume

# SEAD PRE 训练（子采样 40%，加快速度）
python src/pre_run_sead.py --resume --subsample_ratio 0.4
```

**步骤 2：评估并生成 pkl**

```bash
# 完整评估（主实验 + 鲁棒性实验）
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --save_results results/cache/pre_sead_eval.pkl

# 快速只评估主实验（最多 50 条序列）
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --main_only --max_test_seqs 50 \
  --save_results results/cache/pre_sead_quick.pkl
```

**步骤 3：从 pkl 生成图表**

```bash
# 生成所有图和表格
python src/plot_from_pkl.py --pkl results/cache/pre_sead_eval.pkl \
  --fig all --outdir results/figures/pre_sead_eval

# 只导出表格（不生成图）
python src/plot_from_pkl.py --pkl results/cache/pre_sead_eval.pkl \
  --tables_only --outdir results/figures/pre_sead_tables
```

---

### 11.2 正式 5 折实验

**步骤 1：训练正式模型（5 折交叉验证）**

```bash
# ALFA 5 折全量训练
python src/run_alfa.py --resume

# SEAD 5 折训练（子采样）
python src/run_sead.py --resume --subsample_ratio 0.4
```

**步骤 2：评估全部 5 折**

```bash
# 完整评估所有折
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --save_results results/cache/sead_5fold_eval.pkl

# 只评估第 0 折（快速检查）
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --fold 0 --main_only \
  --save_results results/cache/sead_fold0_main.pkl
```

**步骤 3：生成论文图表**

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig all --outdir results/figures/sead_5fold_eval
```

---

### 11.3 单独训练某组模型

LNN（A/C 组）：

```bash
# 只训练 A 组，第 0 折
python src/train_lnn.py --group A --fold 0 --dataset uav_sead --config config_sead.yaml

# A + C 全部 5 折，断点续训
python src/train_lnn.py --dataset uav_sead --resume
```

基线（B/D/E/H 组）：

```bash
# 只训练 B 组（LSTM）
python src/train_baselines.py --group B --dataset uav_sead

# 训练 H 组（Time2Vec-Transformer），子采样 40%
python src/train_baselines.py --group H --dataset uav_sead --subsample_ratio 0.4
```

EKF（F 组）：

```bash
python src/ekf_estimate.py --dataset uav_sead --fold 0
```

---

### 11.4 监控训练过程

训练期间可用 TensorBoard 查看 Loss、F1、FAR、Recall、AUC、Composite Score：

```bash
tensorboard --logdir results/logs --port 6006
# 浏览器访问：http://localhost:6006
```

或在启动训练时加 `--launch_tb` 自动后台启动：

```bash
python src/train_lnn.py --launch_tb --dataset uav_sead
```

---

## 12. 评估与指标

### 12.1 核心指标

| 指标 | 说明 |
|------|------|
| **F1** | 精确率与召回率的调和均值，主要性能指标 |
| **Precision** | 检测精确率（TP / (TP+FP)） |
| **Recall** | 故障召回率（TP / (TP+FN)） |
| **AUC** | ROC 曲线下面积 |
| **FAR（False Alarm Rate）** | 误报率（%），部署关键指标 |
| **Detection Latency（ms）** | 从真实故障起始到首次告警的时延 |

### 12.2 综合评分（Composite Score）

训练与模型选择使用综合评分而非单一 F1：

```
composite = F1 − far_weight × (FAR / 100)
```

退化解检测规则：
- `recall < min_recall_threshold`（默认 0.15）：返回 -1.0，拒绝保存
- `FAR > max_far_threshold`（若配置）：返回 -1.0，拒绝保存

### 12.3 统计方法

- **主实验（A/B/C/D/E/H/F 对比）**：Bootstrap 95% 置信区间（n=10000），在全量预测概率上重采样
- **鲁棒性实验（抖动/丢包）**：双因素 Friedman 检验（方法 × 干扰水平）

### 12.4 阈值扫描（A/C 组）

CfC 模型概率校准常比 LSTM/GRU 更保守，使用固定 0.5 阈值可能欠公平。配置 `enable_threshold_sweep: true` 后，训练和评估时均在验证集上扫描 `[threshold_sweep_min, threshold_sweep_max]` 区间内的多个阈值，选择 composite 最优者。

### 12.5 鲁棒性实验

- **时间戳抖动**：在合成序列上添加 0/2/5/10/20/50/100/200 ms 的时间戳噪声
- **GPS 丢包**：随机屏蔽 0%/20%/50%/80% 的 GPS 包
- **故障类型 × 抖动**：分析不同故障类型对时间扰动的敏感性差异

---

## 13. 输出格式与路径

| 类型 | 路径 | 格式 |
|------|------|------|
| 最优模型检查点 | `models/lnn*/best/*.pth` | PyTorch state dict + 元数据 |
| 训练检查点 | `models/*/checkpoints/*.pth` | 每 10% epoch 保存一次 |
| 模型配置 | `models/*/best/*_config.json` | JSON 元数据 |
| 训练日志 | `results/logs/lnn_training_log_*.xlsx` | 每折每 epoch 的指标记录 |
| 归一化参数 | `cache/norm_params_*.pkl` | 均值与标准差 |
| 评估缓存 | `results/cache/*.pkl` | 完整实验结果（见 pkl 结构） |
| 论文图 | `results/figures/<run>/*.pdf`, `*.png` | SCI 期刊规范样式 |
| 汇总表格 | `results/figures/<run>/*.xlsx` | 主结果 + 鲁棒性分析 |
| 推理基准 | `results/tables/*.xlsx` | 推理耗时与部署形态对比 |

---

## 14. Web Demo

交互式 Demo，通过浏览器可视化任意序列的推理结果：

```bash
streamlit run src/demo_web.py
```

功能：

- 扫描正式模型目录和 PRE 模型目录，自动列出所有可用模型
- 支持选择数据集、序列、主模型、对比模型
- 显示完整时间线（故障概率曲线 + 真实标签）
- 滑窗动画展示（逐步推理过程）
- 导出 demo Excel、PNG/PDF 时间线图、监控快照
- 支持导出 GIF / MP4 动画与 ZIP 打包下载

---

## 15. 推理速度基准

用于测试各模型实际推理耗时，对比两种视角：

- **Native project-shape runtime**：按项目实际输入维度测速（反映真实部署成本）
- **Matched-dimension runtime**：令基线使用与 LNN 相同的维度（公平对比裸算子成本）

```bash
# 测试 SEAD PRE 模型的推理速度
python src/benchmark_inference.py \
  --model_dir models/pre_lnn_sead/best \
  --config config_sead.yaml \
  --outdir results/tables \
  --window_size 200 \
  --n_repeats 1000 \
  --device cpu \
  --sections all \
  --num_threads 1
```

**注意**：故障检测延迟应以 `evaluate.py` 的 `detection_latency_ms` 为准，不能用 forward 时间替代（forward 不包含同步等待、插值、窗口积累等端到端开销）。

---

## 16. pkl 缓存结构

`evaluate.py` / `pre_evaluate.py` 保存的 pkl 使用以下结构（schema_version=2）：

```python
{
    'schema_version': 2,
    'all_results': {
        'A': [{'f1', 'precision', 'recall', 'far_pct', 'latency_ms',
                'auc', 'params_k', 'probs', 'labels',
                'fault_f1': {fault_type: [f1_values]}}],
        'B': [...],   # LSTM
        'C': [...],   # LNN-UniformΔt
        'D': [...],   # GRU-D
        'E': [...],   # GRU
        'H': [...],   # Time2Vec-T
        'F': [...],   # EKF
    },
    'synthetic': {
        'jitter': {sigma_ms: {group: {'f1', 'far', 'latency_ms', 'probs', 'labels'}}},
        'dropout': {rate: {group: {same keys}}}
    },
    'fault_jitter': {
        fault_type: {group: {sigma_ms: f1_value}}
    },
    # 向后兼容旧版 plot 程序
    'syn':        ...,   # synthetic 别名
    'ft_jitter':  ...,   # fault_jitter 别名
    'metadata':   {...},
    'saved_at':   '...'
}
```

`plot_from_pkl.py` 同时兼容新旧两种字段名（`synthetic/syn`、`fault_jitter/ft_jitter`）。

---

## 17. 模型保存格式

每个最优检查点（`.pth`）包含：

```python
{
    'epoch':                int,          # 最优 epoch 编号
    'model_state_dict':     dict,         # 未编译模型的 state_dict
    'optimizer_state_dict': dict,
    'val_metrics':          dict,         # 保存时的验证指标
    'composite_score':      float,
    'best_threshold':       float,        # 最优分类阈值
    'norm_params':          {             # 训练集归一化参数
        'mean': np.ndarray,              # shape (22,)
        'std':  np.ndarray
    },
    'model_config':         dict,         # 模型超参与数据集配置
}
```

模型配置 JSON（`*_config.json`）用于 `evaluate.py` 自动加载正确的模型结构，无需手动指定输入维度。

---

## 18. 常见问题

### Q: `evaluate.py` 不再生成图，正常吗？

正常。当前设计 evaluate 只保存 pkl。请用 `plot_from_pkl.py` 生成图和表：

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl --fig all
```

### Q: 只想快速确认模型是否训练正常怎么办？

使用 PRE + 主实验子采样：

```bash
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --main_only --max_test_seqs 50 \
  --save_results results/cache/debug.pkl
```

### Q: Bootstrap CI 生成太慢怎么办？

绘图时降低重采样次数或禁用：

```bash
# 禁用 CI（bootstrap_n=0）
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig f1_ci --bootstrap_n 0
```

### Q: Windows 下 DataLoader 报 OSError / pickle 崩溃怎么办？

将配置文件中的 `num_workers` 降至 0：

```yaml
# config_sead.yaml 或 config_alfa.yaml
num_workers: 0
```

### Q: 只生成某几张图怎么办？

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig latency f1_ci jitter dropout summary \
  --outdir results/figures/selected
```

### Q: 多 GPU 怎么利用？

配置 `multi_gpu_folds: true` 后（默认开启），在多 GPU 机器上会自动将各折分配到不同 GPU 并行训练。单 GPU 机器仍串行执行。

### Q: 中断训练后如何续训？

所有训练脚本均支持 `--resume` 参数，自动跳过已有最优模型的折：

```bash
python src/run_sead.py --resume --subsample_ratio 0.4
```

### Q: 只训练 A 组消融实验怎么办？

```bash
python src/train_lnn.py --group A --dataset uav_sead --config config_sead.yaml
```

### Q: EKF 需要单独安装什么？

```bash
pip install filterpy numba
```

numba 为可选，缺失时自动回退到纯 numpy（速度稍慢）。

### Q: ncps 版本不对会怎样？

ncps < 0.0.7 的 `CfC` 不支持 `timespans` 参数，会导致 LNN forward 出错。请确认：

```bash
pip show ncps
# 确保 Version >= 0.0.7
```

---

## 19. 旧命令替代关系

| 旧命令 | 新命令 |
|--------|--------|
| `python src/evaluate.py --fig 6` | `python src/plot_from_pkl.py --pkl <cache.pkl> --fig jitter` |
| `python src/evaluate.py --load_results xxx.pkl` 后画图 | `python src/plot_from_pkl.py --pkl xxx.pkl --fig all` |
| `python src/pre_evaluate.py --fig 8` | `python src/plot_from_pkl.py --pkl <cache.pkl> --fig fault_jitter` |
| evaluate 直接输出 Excel | `python src/plot_from_pkl.py --pkl <cache.pkl> --tables_only` |
| 旧 `demo.py` / `pre_demo.py` / `demo_excel.py` | `streamlit run src/demo_web.py` |

---

*本项目对应论文：《面向多速率飞行日志的异步液体神经网络无人机故障检测方法》（Asynchronous Liquid Neural Networks for UAV Fault Detection from Multi-Rate Flight Logs）*
