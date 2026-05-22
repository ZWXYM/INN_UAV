# LNN-UAV Fault Detection / 液体神经网络无人机故障检测

本项目用于比较异步液体神经网络（LNN/CfC）与同步插值基线模型在无人机飞行故障检测任务中的表现。当前版本已经按职责重新整理为四层：训练、评估缓存、绘图制表、交互式 Demo。

## 1. 当前脚本分工

| 层级 | 脚本 | 职责 | 输出 |
|---|---|---|---|
| 数据与工具 | `data_loader.py`, `metrics.py`, `config_paths.py` | 数据解析、缓存、归一化、指标计算、路径管理 | `cache/`, 内存对象 |
| 环境/诊断 | `check_env.py`, `inspect_csv.py`, `inspect_uav_sead.py`, `download_uav_sead.py` | 环境检查、数据格式诊断、SEAD 下载 | 终端诊断信息 |
| 训练 | `train_lnn.py`, `train_baselines.py`, `ekf_estimate.py` | 5 折正式训练：A/C、B/D/E/G/H、F | `models/lnn*`, `models/baselines*`, `models/ekf*` |
| PRE 训练 | `pre_train_lnn.py`, `pre_train_baselines.py`, `pre_ekf_estimate.py` | 单一划分快速训练 | `models/pre_*` |
| 一键训练入口 | `run_alfa.py`, `run_sead.py`, `pre_run_alfa.py`, `pre_run_sead.py` | 按数据集和模式串联训练脚本 | 模型文件 |
| **评估缓存** | **`evaluate.py`, `pre_evaluate.py`** | **只做推理、指标计算、保存 pkl** | **`results/cache/*.pkl`** |
| **绘图制表** | **`plot_from_pkl.py`** | **从 pkl 生成论文图、Excel 表格** | **`results/figures/...`、`.xlsx`** |
| Web Demo | `demo_web.py` | 选择序列和模型进行可视化推理，导出 demo Excel/图像/动画 | 浏览器界面、下载包 |
| 推理速度 | `benchmark_inference.py` | 推理耗时与部署形态基准测试 | `results/tables/*.xlsx` |

## 2. 功能整合结果

原先 `evaluate.py` / `pre_evaluate.py` 同时承担三件事：模型推理、Excel 写表、论文图绘制；而 `plot_from_pkl.py` 也在从 pkl/Excel 生成表格和图像，因此存在明显重复。

当前调整后的原则是：

1. `evaluate.py`：正式 5 折模型评估，只生成 pkl，不生成 Excel、PNG、PDF。
2. `pre_evaluate.py`：单一划分 PRE 模型评估，只生成 pkl，不生成 Excel、PNG、PDF。
3. `plot_from_pkl.py`：统一负责所有图像和表格导出，支持 `--tables_only`，兼容新版 `synthetic/fault_jitter` 字段和旧版 `syn/ft_jitter` 字段。
4. `demo_web.py`：已经整合旧 demo / pre demo / demo_excel 功能，保留为交互式展示入口。

> 注意：为避免破坏旧代码中可能存在的 import，`evaluate.py` 内部仍保留部分历史 helper 函数定义，但主入口不再调用它们。实际工作流以 pkl 为边界。

## 3. 安装环境

建议 Python 3.9 或更高版本，优先使用独立虚拟环境。

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -U pip
pip install torch ncps pandas numpy scikit-learn scipy matplotlib tensorboard openpyxl tqdm pyyaml filterpy numba streamlit plotly pyulog huggingface_hub
```

检查环境：

```bash
python src/check_env.py
```

## 4. 数据目录

项目默认目录结构如下：

```text
project_root/
├─ src/
├─ config_alfa.yaml
├─ config_sead.yaml
├─ data/
│  ├─ alfa/processed/
│  └─ uav_sead/raw/
├─ cache/
├─ models/
└─ results/
   ├─ cache/
   ├─ figures/
   ├─ tables/
   └─ logs/
```

ALFA 数据集请放在：

```text
data/alfa/processed/
```

UAV-SEAD 可用脚本下载：

```bash
python src/download_uav_sead.py
```

如果 Hugging Face 需要鉴权，请先设置 `HF_TOKEN` 环境变量。

## 5. 推荐工作流

### 5.1 快速 PRE 实验

ALFA：

```bash
python src/pre_run_alfa.py --resume
```

UAV-SEAD：

```bash
python src/pre_run_sead.py --resume --subsample_ratio 0.4
```

评估 PRE 模型并保存 pkl：

```bash
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --save_results results/cache/pre_sead_eval.pkl
```

快速只跑主实验，不跑合成鲁棒性：

```bash
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --main_only --max_test_seqs 50 \
  --save_results results/cache/pre_sead_main_quick.pkl
```

从 pkl 生成图和表：

```bash
python src/plot_from_pkl.py --pkl results/cache/pre_sead_eval.pkl \
  --fig all --outdir results/figures/pre_sead_eval
```

只导出表格：

```bash
python src/plot_from_pkl.py --pkl results/cache/pre_sead_eval.pkl \
  --tables_only --outdir results/figures/pre_sead_tables
```

### 5.2 正式 5 折实验

ALFA：

```bash
python src/run_alfa.py --resume
```

UAV-SEAD：

```bash
python src/run_sead.py --resume --subsample_ratio 0.4
```

评估正式模型并保存 pkl：

```bash
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --save_results results/cache/sead_5fold_eval.pkl
```

只评估第 0 折快速检查：

```bash
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --fold 0 --main_only \
  --save_results results/cache/sead_fold0_main.pkl
```

生成论文图表：

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig all --outdir results/figures/sead_5fold_eval
```

## 6. pkl 缓存结构

新版 `evaluate.py` / `pre_evaluate.py` 保存的 pkl 使用以下字段：

```python
{
    'schema_version': 2,
    'all_results': {...},       # 主实验 A/B/C/D/E/F/G/H 结果
    'synthetic': {...},         # jitter / dropout 结果
    'fault_jitter': {...},      # fault_type × jitter 结果
    'syn': {...},               # 旧字段别名，兼容旧版 plot 程序
    'ft_jitter': {...},         # 旧字段别名，兼容旧版 plot 程序
    'metadata': {...},
    'saved_at': '...'
}
```

`plot_from_pkl.py` 同时兼容旧缓存：`syn` / `ft_jitter`。

## 7. Web Demo

启动交互式 Demo：

```bash
streamlit run src/demo_web.py
```

Web Demo 会扫描正式模型和 PRE 模型目录，支持选择数据集、序列、模型、对比模型，并导出 demo Excel、时间线图、监控快照、GIF/MP4 与 ZIP 包。

## 8. 旧命令替代关系

| 旧命令 | 新命令 |
|---|---|
| `python src/evaluate.py --fig 6` | `python src/plot_from_pkl.py --pkl <cache.pkl> --fig jitter` |
| `python src/evaluate.py --load_results xxx.pkl` 后画图 | `python src/plot_from_pkl.py --pkl xxx.pkl --fig all` |
| `python src/pre_evaluate.py --fig 8` | `python src/plot_from_pkl.py --pkl <cache.pkl> --fig fault_jitter` |
| evaluate 直接输出 Excel | `plot_from_pkl.py --pkl <cache.pkl> --tables_only` |

## 9. 输出目录

- 模型：`models/`
- 训练日志：`results/logs/`
- 评估缓存：`results/cache/*.pkl`
- 论文图：`results/figures/<run_name>/*.pdf` 与 `*.png`
- 表格：`results/figures/<run_name>/*.xlsx` 或 `results/tables/`

## 10. 常见问题

### evaluate.py 不再生成图，是否正常？

正常。当前设计中 evaluate 只保存 pkl。请用 `plot_from_pkl.py` 生成图和表。

### 只想快速确认模型是否正常怎么办？

使用 PRE + 验证集采样：

```bash
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --main_only --max_test_seqs 50 \
  --save_results results/cache/debug.pkl
```

### Bootstrap 生成 CI 太慢怎么办？

绘图时降低重采样次数，甚至禁用：

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig f1_ci --bootstrap_n 0
```

### Windows 多进程 DataLoader 报错怎么办？

把配置文件中的 `num_workers` 降到 0 或 2，例如修改 `config_sead.yaml`：

```yaml
num_workers: 0
```
