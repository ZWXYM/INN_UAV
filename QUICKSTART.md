# QUICKSTART / 快速开始

标准流程：**安装 → 准备数据 → 训练 → 生成 pkl → 从 pkl 出图表**。所有命令在项目根目录执行。

---

## 1. 安装依赖

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate            # Linux / macOS

pip install -U pip
pip install torch ncps pandas numpy scikit-learn scipy matplotlib tensorboard \
            openpyxl tqdm pyyaml filterpy numba streamlit plotly pyulog huggingface_hub
```

验证安装：

```bash
python src/check_env.py
```

> **ncps 必须 ≥ 0.0.7**，否则 LNN forward 会报错。
> Windows 若遇 DataLoader 崩溃，请在配置文件中设 `num_workers: 0`。

---

## 2. 准备数据

**ALFA** — 手动放入：

```text
data/alfa/processed/
```

**UAV-SEAD** — 脚本下载（需 Hugging Face 网络访问）：

```bash
python src/download_uav_sead.py
```

---

## 3. PRE 快速流程（推荐先跑这个）

> 单一划分，跑完约 1–2 小时（GPU）。验证模型是否正常训练。

### 3a. 训练

```bash
# SEAD PRE（子采样 40%，加快速度）
python src/pre_run_sead.py --resume --subsample_ratio 0.4

# ALFA PRE
python src/pre_run_alfa.py --resume
```

### 3b. 评估 → 保存 pkl

```bash
# 完整评估（主实验 + 鲁棒性）
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --save_results results/cache/pre_sead_eval.pkl

# 极速确认：只跑主实验，最多 50 条序列
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --main_only --max_test_seqs 50 \
  --save_results results/cache/pre_sead_quick.pkl
```

### 3c. 从 pkl 出图表

```bash
# 全部图 + 表格
python src/plot_from_pkl.py --pkl results/cache/pre_sead_eval.pkl \
  --fig all --outdir results/figures/pre_sead_eval

# 只要表格
python src/plot_from_pkl.py --pkl results/cache/pre_sead_eval.pkl \
  --tables_only --outdir results/figures/pre_sead_tables
```

---

## 4. 正式 5 折流程

### 4a. 训练

```bash
python src/run_sead.py --resume --subsample_ratio 0.4
# 或 ALFA：python src/run_alfa.py --resume
```

### 4b. 评估 → 保存 pkl

```bash
# 全部 5 折完整评估
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --save_results results/cache/sead_5fold_eval.pkl

# 只评估第 0 折（快速检查）
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --fold 0 --main_only \
  --save_results results/cache/sead_fold0_main.pkl
```

### 4c. 出图表

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig all --outdir results/figures/sead_5fold_eval
```

---

## 5. 常用变体

只跑鲁棒性实验：

```bash
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --synthetic --save_results results/cache/sead_synthetic.pkl
```

只生成指定图：

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig latency f1_ci jitter dropout summary \
  --outdir results/figures/selected
```

Bootstrap CI 太慢时禁用：

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig f1_ci --bootstrap_n 0
```

单独训练某组模型（示例：只训练 A 组第 0 折）：

```bash
python src/train_lnn.py --group A --fold 0 --dataset uav_sead --config config_sead.yaml
```

推理速度基准：

```bash
python src/benchmark_inference.py \
  --model_dir models/pre_lnn_sead/best \
  --config config_sead.yaml \
  --outdir results/tables --device cpu --sections all
```

---

## 6. Web Demo

```bash
streamlit run src/demo_web.py
```

浏览器打开 `http://localhost:8501`，选择数据集、序列和模型，实时推理并可导出 Excel / PNG / GIF。

---

## 7. TensorBoard

训练过程中实时监控（新开终端）：

```bash
tensorboard --logdir results/logs --port 6006
# 浏览器：http://localhost:6006
```

---

## 8. 核心原则

> `evaluate.py` / `pre_evaluate.py` **只生成 pkl**，不输出图表。
> 所有图和表格统一用：
>
> ```bash
> python src/plot_from_pkl.py --pkl <你的缓存.pkl> --fig all
> ```

详细文档见 [README.md](README.md)。
