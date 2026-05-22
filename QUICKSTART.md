# QUICKSTART / 快速开始

下面按“训练 → 生成 pkl → 从 pkl 出图表”的新流程执行。所有命令默认在项目根目录运行。

## 1. 安装依赖

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate     # Linux / macOS

pip install -U pip
pip install torch ncps pandas numpy scikit-learn scipy matplotlib tensorboard openpyxl tqdm pyyaml filterpy numba streamlit plotly pyulog huggingface_hub
```

检查：

```bash
python src/check_env.py
```

## 2. 准备数据

ALFA 放到：

```text
data/alfa/processed/
```

UAV-SEAD 下载：

```bash
python src/download_uav_sead.py
```

## 3. 跑一个最快的 PRE 流程

训练 PRE SEAD：

```bash
python src/pre_run_sead.py --resume --subsample_ratio 0.4
```

只做主实验快速评估并保存 pkl：

```bash
python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
  --main_only --max_test_seqs 50 \
  --save_results results/cache/pre_sead_quick.pkl
```

从 pkl 只导出表格：

```bash
python src/plot_from_pkl.py --pkl results/cache/pre_sead_quick.pkl \
  --tables_only --outdir results/figures/pre_sead_quick
```

从 pkl 导出全部图和表：

```bash
python src/plot_from_pkl.py --pkl results/cache/pre_sead_quick.pkl \
  --fig all --outdir results/figures/pre_sead_quick
```

## 4. 正式 5 折流程

训练：

```bash
python src/run_sead.py --resume --subsample_ratio 0.4
```

评估并保存 pkl：

```bash
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --save_results results/cache/sead_5fold_eval.pkl
```

出图表：

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig all --outdir results/figures/sead_5fold_eval
```

## 5. 常用变体

只评估第 0 折：

```bash
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --fold 0 --main_only \
  --save_results results/cache/sead_fold0_main.pkl
```

只跑鲁棒性实验：

```bash
python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
  --synthetic --save_results results/cache/sead_synthetic.pkl
```

只生成某几张图：

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig latency f1_ci jitter dropout summary \
  --outdir results/figures/sead_selected
```

Bootstrap 太慢时禁用 CI 重采样：

```bash
python src/plot_from_pkl.py --pkl results/cache/sead_5fold_eval.pkl \
  --fig f1_ci --bootstrap_n 0
```

## 6. Web Demo

```bash
streamlit run src/demo_web.py
```

## 7. 重要变化

`evaluate.py` 和 `pre_evaluate.py` 现在只生成 pkl，不再负责 Excel、PNG、PDF。所有表格和图像统一用：

```bash
python src/plot_from_pkl.py --pkl <你的缓存.pkl> --fig all
```
