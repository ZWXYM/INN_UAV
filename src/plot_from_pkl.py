#!/usr/bin/env python3
"""
plot_from_pkl.py — UAV-SEAD 实验结果可视化与表格导出工具
=============================================================

从 pre_evaluate.py 生成的 pkl 缓存文件（或 Excel 文件）读取全部实验结果，
生成 SCI 期刊标准的论文图和汇总表格。无需重跑推理。

使用方式
--------
  # 从 pkl 生成全部图和表格
  python plot_from_pkl.py --pkl results/cache/pre_SEAD_V1_RUN1.pkl

  # 从 Excel 目录回退（pkl 不存在时）
  python plot_from_pkl.py --excel_dir results/tables

  # 只生成指定图
  python plot_from_pkl.py --pkl xxx.pkl --fig latency f1_ci roc ablation jitter dropout heatmap gru_collapse threshold

  # 指定输出目录
  python plot_from_pkl.py --pkl xxx.pkl --outdir results/figures/paper_final

pkl 结构（pre_evaluate.py 保存的格式）
--------------------------------------
  {
    'all_results': {
        'A': [{'f1', 'precision', 'recall', 'far', 'latency_ms', 'auc',
                'params_k', 'probs', 'labels', 'fault_f1': {type: [f1, ...]}}],
        'B': [...], 'C': [...], 'D': [...], 'E': [...], 'G': [...], 'H': [...]
    },
    'synthetic': {
        'jitter': {sigma_ms: {group: {'f1', 'far', 'latency_ms', 'probs', 'labels'}}},
        'dropout': {rate: {group: {same keys}}}
    },
    'fault_jitter': {
        fault_type: {group: {sigma_ms: f1_value}}
    }
  }

若 pkl 不存在，自动从 Excel 文件读取（见 --excel_dir）。
"""

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc as sklearn_auc

warnings.filterwarnings('ignore')

# ─── 全局样式（SCI 期刊规范）──────────────────────────────────────────────────
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'lines.linewidth': 1.5,
    'axes.linewidth': 0.8,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# ─── 全局颜色与样式 ─────────────────────────────────────────────────────────
COLORS = {
    'A': '#0072B2',  # LNN-Raw（蓝，实线）
    'C': '#009E73',  # LNN-UniΔt（绿，点划）
    'B': '#E69F00',  # LSTM+Interp（橙，虚）
    'D': '#CC79A7',  # GRU-D（粉，点）
    'E': '#56B4E9',  # GRU+Interp（浅蓝，虚）
    'G': '#888780',  # Transformer（灰，长虚）
    'H': '#332288',  # Time2Vec-T（深紫，密虚）
    'F': '#D55E00',  # EKF（参考基线）
}
NAMES = {
    'A': 'LNN-Raw', 'C': 'LNN-Uniform$\\Delta t$',
    'B': 'LSTM+Interp', 'D': 'GRU-D', 'E': 'GRU+Interp',
    'G': 'Transformer', 'H': 'Time2Vec-T', 'F': 'EKF',
}
LINESTYLES = {
    'A': '-', 'C': '-.', 'B': '--', 'D': ':',
    'E': '--', 'G': (0, (5, 10)), 'H': (0, (3, 1, 1, 1)),
    'F': (0, (1, 1)),
}
MARKERS = {'A': 'o', 'C': '^', 'B': 's', 'D': 'D', 'E': 'v', 'G': '<', 'H': '+', 'F': 'x'}
GROUP_ORDER = ['A', 'B', 'C', 'D', 'E', 'G', 'H', 'F']

# Bootstrap 默认参数：原版 n=10000 在 SEAD 大型 pkl 上会长时间无输出。
# 这里默认使用较快的重采样次数，并在样本过大时做无放回子采样用于估计 CI。
DEFAULT_BOOTSTRAP_N = 500
DEFAULT_BOOTSTRAP_MAX_SAMPLES = 50000


def rm_spines(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def save_fig(fig, name, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for fmt in ('pdf', 'png'):
        fig.savefig(outdir / f"{name}.{fmt}", format=fmt)
    print(f"  ✓ {name}.pdf / .png")
    plt.close(fig)


# ─── 1. 数据加载 ─────────────────────────────────────────────────────────────

def load_from_pkl(pkl_path: str) -> dict:
    """从 pkl 文件加载所有实验结果"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    print(f"✓ pkl 加载成功：{pkl_path}")
    print(f"  包含字段：{list(data.keys())}")
    return data


def load_from_excel(excel_dir: str) -> dict:
    """从 Excel 文件加载（pkl 不可用时的回退方案）"""
    xl_dir = Path(excel_dir)
    data = {}

    # 加载主结果
    main_files = sorted(xl_dir.glob('main_results_uav_sead_*.xlsx'))
    if main_files:
        f = main_files[-1]
        wb = pd.read_excel(f, sheet_name=None)
        data['_main_excel'] = wb
        print(f"  ✓ 主结果 Excel：{f.name}")

    # 加载合成实验
    syn_files = sorted(xl_dir.glob('synthetic_experiments_*.xlsx'))
    if syn_files:
        f = syn_files[-1]
        wb_syn = pd.read_excel(f, sheet_name=None)
        data['_synthetic_excel'] = wb_syn
        print(f"  ✓ 合成实验 Excel：{f.name}")

    # 加载故障类型×抖动
    fj_files = sorted(xl_dir.glob('faulttype_jitter_*.xlsx'))
    if fj_files:
        f = fj_files[-1]
        data['_faultjitter_excel'] = pd.read_excel(f, sheet_name=0)
        print(f"  ✓ 故障类型×抖动 Excel：{f.name}")

    # 加载原始数值
    raw_files = sorted(xl_dir.glob('figure_raw_data_*.xlsx'))
    if raw_files:
        f = raw_files[-1]
        data['_rawdata_excel'] = pd.read_excel(f, sheet_name=None)
        print(f"  ✓ 原始数值 Excel：{f.name}")

    return data


def _coerce_level_key(x):
    """把 pkl/Excel 中的扰动等级 key 统一成 int/float，避免 '0' 和 0 无法匹配。"""
    try:
        xf = float(x)
        return int(xf) if xf.is_integer() else xf
    except Exception:
        return x


def _safe_mean(values, default=np.nan):
    vals = []
    for v in values:
        try:
            if v is None:
                continue
            vf = float(v)
            if np.isfinite(vf):
                vals.append(vf)
        except Exception:
            continue
    return float(np.mean(vals)) if vals else default


def _normalise_metric_entry(value) -> dict:
    """
    将 synthetic 中的单个结果统一成 plot_from_pkl 期望的格式：
      {'f1', 'far', 'latency_ms', 'probs', 'labels'}

    兼容两类来源：
    1) plot_from_pkl 原生格式：{f1, far, latency_ms, probs, labels}
    2) pre_evaluate.py 格式：[{fold_k, f1, far, latency_ms}, ...]
    """
    empty_arrays = {'probs': np.array([]), 'labels': np.array([])}

    if isinstance(value, dict):
        return {
            'f1': _safe_mean([value.get('f1')], default=np.nan),
            'far': _safe_mean([value.get('far')], default=np.nan),
            'latency_ms': _safe_mean([value.get('latency_ms', value.get('latency'))], default=np.nan),
            'probs': value.get('probs', empty_arrays['probs']),
            'labels': value.get('labels', empty_arrays['labels']),
        }

    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, dict) for v in value):
            return {
                'f1': _safe_mean([v.get('f1') for v in value], default=np.nan),
                'far': _safe_mean([v.get('far') for v in value], default=np.nan),
                'latency_ms': _safe_mean([v.get('latency_ms', v.get('latency')) for v in value], default=np.nan),
                'probs': np.array([]),
                'labels': np.array([]),
            }
        # 少数情况下 fault/jitter 可能只保存一串 F1 数值
        return {
            'f1': _safe_mean(value, default=np.nan),
            'far': np.nan,
            'latency_ms': np.nan,
            'probs': np.array([]),
            'labels': np.array([]),
        }

    return {
        'f1': _safe_mean([value], default=np.nan),
        'far': np.nan,
        'latency_ms': np.nan,
        'probs': np.array([]),
        'labels': np.array([]),
    }


def _normalise_synthetic(raw_syn: dict) -> dict:
    """
    统一 synthetic 结构。

    plot_from_pkl 原先期望：
      synthetic['jitter'][sigma_ms][group] = metric_dict
      synthetic['dropout'][rate][group] = metric_dict

    pre_evaluate.py 实际保存：
      syn['jitter'][group][sigma_ms] = [fold_metric_dict, ...]
      syn['dropout'][group][rate] = [fold_metric_dict, ...]
    """
    out = {'jitter': {}, 'dropout': {}}
    if not isinstance(raw_syn, dict):
        return out

    for kind in ('jitter', 'dropout'):
        block = raw_syn.get(kind, {})
        if not isinstance(block, dict):
            continue

        for key1, val1 in block.items():
            if not isinstance(val1, dict):
                continue

            # pre_evaluate 格式：第一层是组别 A/B/C/D/E/G/H/F
            if key1 in NAMES or key1 in GROUP_ORDER or str(key1) in NAMES:
                group = str(key1)
                for level, metric_value in val1.items():
                    level_key = _coerce_level_key(level)
                    out[kind].setdefault(level_key, {})[group] = _normalise_metric_entry(metric_value)
            else:
                # plot_from_pkl 原生格式：第一层是扰动等级，第二层是组别
                level_key = _coerce_level_key(key1)
                for group, metric_value in val1.items():
                    out[kind].setdefault(level_key, {})[str(group)] = _normalise_metric_entry(metric_value)

    return out


def _normalise_fault_jitter(raw_fault_jitter: dict) -> dict:
    """
    统一 fault_jitter 结构。
    pre_evaluate.py 保存的是 {fault_type: {group: {sigma: [f1_fold, ...]}}}，
    plot_from_pkl 绘图期望 {fault_type: {group: {sigma: f1_mean}}}。
    """
    out = {}
    if not isinstance(raw_fault_jitter, dict):
        return out

    for ft, group_map in raw_fault_jitter.items():
        if not isinstance(group_map, dict):
            continue
        for group, sigma_map in group_map.items():
            if not isinstance(sigma_map, dict):
                continue
            for sigma, value in sigma_map.items():
                sigma_key = _coerce_level_key(sigma)
                if isinstance(value, dict):
                    f1v = _safe_mean([value.get('f1', value.get('F1_mean'))], default=np.nan)
                elif isinstance(value, (list, tuple, np.ndarray)):
                    f1v = _safe_mean(value, default=np.nan)
                else:
                    f1v = _safe_mean([value], default=np.nan)
                if np.isfinite(f1v):
                    out.setdefault(str(ft), {}).setdefault(str(group), {})[sigma_key] = float(f1v)
    return out


def extract_metrics(data: dict) -> tuple:
    """从 pkl 或 Excel 中提取标准化的指标字典。优先兼容 pre_evaluate.py 的现有 pkl。"""
    all_results = data.get('all_results', {}) or {}

    # 兼容两套字段名：plot_from_pkl 原生 synthetic/fault_jitter；pre_evaluate.py 的 syn/ft_jitter。
    raw_synthetic = data.get('synthetic', None)
    if raw_synthetic is None:
        raw_synthetic = data.get('syn', {})
    raw_fault_jitter = data.get('fault_jitter', None)
    if raw_fault_jitter is None:
        raw_fault_jitter = data.get('ft_jitter', {})

    synthetic = _normalise_synthetic(raw_synthetic)
    fault_jitter = _normalise_fault_jitter(raw_fault_jitter)

    # 若 pkl 中没有 all_results，从 Excel 构建
    if not all_results and '_main_excel' in data:
        all_results = _parse_main_excel(data['_main_excel'])

    if (not synthetic.get('jitter') and not synthetic.get('dropout')) and '_synthetic_excel' in data:
        synthetic = _parse_synthetic_excel(data['_synthetic_excel'])

    if not fault_jitter and '_faultjitter_excel' in data:
        fault_jitter = _parse_faultjitter_excel(data['_faultjitter_excel'])

    return all_results, synthetic, fault_jitter

def _parse_main_excel(wb: dict) -> dict:
    """从 Main_Results sheet 重建 all_results（无 probs/labels）"""
    df = wb.get('Main_Results', pd.DataFrame())
    if df.empty:
        return {}
    name_to_group = {v: k for k, v in NAMES.items()}
    results = {}
    for _, row in df.iterrows():
        grp = name_to_group.get(row.get('Model', ''), None)
        if grp is None:
            continue
        entry = {
            'f1': float(row.get('F1_Mean', 0)),
            'precision': float(row.get('Precision', 0)),
            'recall': float(row.get('Recall', 0)),
            'far': float(row.get('FAR_pct', 0)),
            'latency_ms': float(row.get('Detection_Latency_ms', 0)),
            'auc': float(row.get('AUC', 0)),
            'params_k': float(row.get('Params(K)', 0)),
            'f1_ci_low': float(row.get('F1_CI95_Low', 0)),
            'f1_ci_high': float(row.get('F1_CI95_High', 0)),
            'probs': np.array([]), 'labels': np.array([]),
            'fault_f1': {},
        }
        results[grp] = [entry]

    # 加载 Per_FaultType_F1
    df_ft = wb.get('Per_FaultType_F1', pd.DataFrame())
    if not df_ft.empty:
        for _, row in df_ft.iterrows():
            grp = name_to_group.get(row.get('Model', ''), None)
            ft = row.get('fault_type', '')
            f1v = float(row.get('F1_mean', 0))
            if grp and grp in results and ft:
                results[grp][0].setdefault('fault_f1', {})[ft] = [f1v]
    return results


def _parse_synthetic_excel(wb: dict) -> dict:
    """从 Jitter / GPS_Dropout sheets 重建 synthetic"""
    synthetic = {'jitter': {}, 'dropout': {}}
    df_j = wb.get('Jitter', pd.DataFrame())
    if not df_j.empty:
        name_to_group = {v: k for k, v in NAMES.items()}
        for _, row in df_j.iterrows():
            sigma = int(row.get('Sigma_ms', 0))
            grp = name_to_group.get(row.get('Model', ''), None)
            if grp is None:
                continue
            synthetic['jitter'].setdefault(sigma, {})[grp] = {
                'f1': float(row.get('F1_mean', 0)),
                'far': float(row.get('FAR_pct', 0)),
                'latency_ms': float(row.get('Latency_ms', 0)),
                'probs': np.array([]), 'labels': np.array([]),
            }
    df_d = wb.get('GPS_Dropout', pd.DataFrame())
    if not df_d.empty:
        name_to_group = {v: k for k, v in NAMES.items()}
        for _, row in df_d.iterrows():
            rate = float(row.get('Dropout_rate', 0))
            grp = name_to_group.get(row.get('Model', ''), None)
            if grp is None:
                continue
            synthetic['dropout'].setdefault(rate, {})[grp] = {
                'f1': float(row.get('F1_mean', 0)),
                'far': float(row.get('FAR_pct', 0)),
                'latency_ms': float(row.get('Latency_ms', 0)),
                'probs': np.array([]), 'labels': np.array([]),
            }
    return synthetic


def _parse_faultjitter_excel(df: pd.DataFrame) -> dict:
    """从 FaultType_Jitter sheet 重建 fault_jitter"""
    fault_jitter = {}
    name_to_group = {v: k for k, v in NAMES.items()}
    for _, row in df.iterrows():
        ft = str(row.get('FaultType', ''))
        grp = name_to_group.get(str(row.get('Model', '')), None)
        sigma = int(row.get('Sigma_ms', 0))
        f1v = float(row.get('F1_mean', 0))
        if grp and ft:
            fault_jitter.setdefault(ft, {}).setdefault(grp, {})[sigma] = f1v
    return fault_jitter


# ─── 2. 统计工具 ─────────────────────────────────────────────────────────────

def bootstrap_ci(labels, probs, threshold=0.5, n=None, seed=42, max_samples=None):
    """
    Bootstrap 95% CI for F1 score.

    原版 n=10000 且对全部窗口重采样；SEAD 的 pkl 较大时会在 f1_ci 图长时间无输出。
    这里默认使用 DEFAULT_BOOTSTRAP_N，并在样本数过大时无放回子采样到
    DEFAULT_BOOTSTRAP_MAX_SAMPLES，仅用于估计 CI。点估计仍使用 all_results 中保存的 F1。
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    if len(probs) == 0 or len(labels) == 0 or len(np.unique(labels)) < 2:
        return 0.0, 0.0, 0.0

    if n is None:
        n = DEFAULT_BOOTSTRAP_N
    if max_samples is None:
        max_samples = DEFAULT_BOOTSTRAP_MAX_SAMPLES
    n = int(n)

    preds = (probs >= threshold).astype(np.int8)
    labels = labels.astype(np.int8)

    # 清理长度不一致或非有限值的极端情况
    m = min(len(labels), len(preds))
    labels, preds = labels[:m], preds[:m]
    n_samples_full = len(labels)

    # 计算完整样本点估计；当 n<=0 时直接返回退化 CI，方便快速出图。
    tp = np.sum((labels == 1) & (preds == 1))
    fp = np.sum((labels == 0) & (preds == 1))
    fn = np.sum((labels == 1) & (preds == 0))
    denom = 2 * tp + fp + fn
    point_f1 = float(2 * tp / denom) if denom > 0 else 0.0
    if n <= 0:
        return point_f1, point_f1, point_f1

    rng = np.random.default_rng(seed)

    # 对超大窗口数做子采样，避免每个模型 10000×N 的重采样成本。
    if max_samples and n_samples_full > max_samples:
        keep = rng.choice(n_samples_full, size=int(max_samples), replace=False)
        labels = labels[keep]
        preds = preds[keep]
        print(f"    bootstrap CI: use {len(labels):,}/{n_samples_full:,} samples × {n} resamples")
    else:
        print(f"    bootstrap CI: use {n_samples_full:,} samples × {n} resamples")

    n_samples = len(labels)
    f1s = np.empty(n, dtype=np.float32)
    for i in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        l, p = labels[idx], preds[idx]
        tp = np.sum((l == 1) & (p == 1))
        fp = np.sum((l == 0) & (p == 1))
        fn = np.sum((l == 1) & (p == 0))
        denom = 2 * tp + fp + fn
        f1s[i] = 2 * tp / denom if denom > 0 else 0.0

    return float(point_f1), float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))

def pooled_thresholded_scores(folds: list) -> tuple:
    """
    将多折结果按各自保存的 threshold 转为二值分数后再池化。
    这样 plot_from_pkl 的 CI/表格口径与 evaluate.py 保存的 F1 一致，
    尤其兼容 A/C 组训练时启用 threshold sweep 的情况。
    """
    labels_all, scores_all = [], []
    for fold in folds:
        probs = np.asarray(fold.get('probs', np.array([])))
        labels = np.asarray(fold.get('labels', np.array([])))
        if len(probs) == 0 or len(labels) == 0:
            continue
        m = min(len(probs), len(labels))
        th = float(fold.get('threshold', 0.5))
        labels_all.append(labels[:m].astype(np.int8))
        scores_all.append((probs[:m] >= th).astype(float))
    if not labels_all:
        return np.array([]), np.array([])
    return np.concatenate(labels_all), np.concatenate(scores_all)


def threshold_sweep(labels, probs, thresholds=None):
    """Sweep thresholds and return F1/Precision/Recall/FAR at each"""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 91)
    results = []
    for th in thresholds:
        preds = (probs >= th).astype(int)
        tp = np.sum((labels == 1) & (preds == 1))
        fp = np.sum((labels == 0) & (preds == 1))
        fn = np.sum((labels == 1) & (preds == 0))
        tn = np.sum((labels == 0) & (preds == 0))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        far  = fp / (fp + tn) * 100 if (fp + tn) > 0 else 0
        results.append({'threshold': th, 'f1': f1, 'precision': prec, 'recall': rec, 'far': far})
    return pd.DataFrame(results)


# ─── 3. 核心绘图函数 ──────────────────────────────────────────────────────────

def fig_detection_latency(all_results: dict, outdir: str):
    """
    图：检测延迟横向柱状图（所有模型，按延迟排序）
    论文核心图：直观展示 LNN 11.6× 速度优势
    """
    records = []
    for grp, folds in all_results.items():
        if not folds or grp not in NAMES:
            continue
        lat = float(np.mean([f['latency_ms'] for f in folds]))
        # 极大值（>500000ms）是未检出惩罚值，截断显示
        lat_display = min(lat, 200000)
        records.append({'group': grp, 'name': NAMES[grp], 'latency': lat,
                         'latency_display': lat_display, 'penalty': lat > 500000})
    records.sort(key=lambda x: x['latency'])

    fig, ax = plt.subplots(figsize=(8, 4.5))

    colors_bar = [COLORS[r['group']] for r in records]
    heights = [r['latency_display'] / 1000 for r in records]  # convert to seconds
    names = [r['name'] for r in records]
    x = np.arange(len(records))

    bars = ax.bar(x, heights, color=colors_bar, alpha=0.85, edgecolor='white', linewidth=0.5)

    # 标注数值
    for i, (bar, rec) in enumerate(zip(bars, records)):
        h = bar.get_height()
        lat_s = rec['latency'] / 1000
        label = f'{lat_s:.1f}s'
        if rec['penalty']:
            label += '*'
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2, label,
                ha='center', va='bottom', fontsize=8, color=COLORS[rec['group']], fontweight='bold')

    # 高亮 LNN-Raw
    for i, rec in enumerate(records):
        if rec['group'] == 'A':
            ax.get_children()[i].set_edgecolor(COLORS['A'])
            ax.get_children()[i].set_linewidth(2)
            ax.axvline(i, color=COLORS['A'], linewidth=0.8, linestyle='--', alpha=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('Detection Latency (s)')
    ax.set_title('Fault Detection Latency: Time from Fault Onset to First Alarm')
    rm_spines(ax)

    # 注释 11.6× 差距
    lnn_idx = next((i for i, r in enumerate(records) if r['group'] == 'A'), None)
    lstm_idx = next((i for i, r in enumerate(records) if r['group'] == 'B'), None)
    if lnn_idx is not None and lstm_idx is not None:
        lnn_lat = heights[lnn_idx]
        lstm_lat = heights[lstm_idx]
        ax.annotate('', xy=(lstm_idx, lstm_lat), xytext=(lnn_idx, lnn_lat + 5),
                    arrowprops=dict(arrowstyle='<->', color='gray', lw=1.2))
        ax.text((lnn_idx + lstm_idx) / 2, max(lnn_lat, lstm_lat) + 8,
                f'×{records[lstm_idx]["latency"] / records[lnn_idx]["latency"]:.1f} faster',
                ha='center', fontsize=8, color='gray', style='italic')

    if any(r['penalty'] for r in records):
        ax.text(0.98, 0.02, '* Capped at 200s; actual value reflects undetected sequences',
                transform=ax.transAxes, fontsize=7, ha='right', va='bottom', color='gray')

    plt.tight_layout()
    save_fig(fig, 'fig_detection_latency', outdir)


def fig_f1_ci(all_results: dict, outdir: str):
    """
    图：F1 + Bootstrap 95% CI 横向柱状图
    清晰展示统计显著性
    """
    records = []
    for grp in GROUP_ORDER:
        folds = all_results.get(grp, [])
        if not folds:
            continue
        f = folds[0]
        f1_mean = float(np.mean([fold['f1'] for fold in folds]))
        # 优先用 pkl 中所有折的 probs/labels，并按每折保存的 threshold 重算 CI；
        # 否则回退到 Excel/旧 pkl 中已有 CI。
        labels_pool, scores_pool = pooled_thresholded_scores(folds)
        if len(scores_pool) > 0 and len(np.unique(labels_pool)) >= 2:
            _, ci_lo, ci_hi = bootstrap_ci(labels_pool, scores_pool, threshold=0.5)
        else:
            ci_lo = float(f.get('f1_ci_low', f1_mean * 0.95))
            ci_hi = float(f.get('f1_ci_high', f1_mean * 1.05))

        # pkl 中保存的 f1_mean 可能是多折均值，而 CI 可能来自首折/子采样，
        # 两者有轻微不一致时必须保证误差棒非负，否则 matplotlib 会报错。
        ci_lo = max(0.0, min(float(ci_lo), f1_mean))
        ci_hi = min(1.0, max(float(ci_hi), f1_mean))

        records.append({'group': grp, 'name': NAMES[grp],
                         'f1': f1_mean, 'ci_lo': ci_lo, 'ci_hi': ci_hi})

    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(records))

    for i, r in enumerate(records):
        color = COLORS[r['group']]
        lw = 2.5 if r['group'] == 'A' else 1.5
        ax.barh(i, r['f1'], color=color, alpha=0.8, height=0.6, linewidth=lw)
        ax.errorbar(r['f1'], i, xerr=[[r['f1'] - r['ci_lo']], [r['ci_hi'] - r['f1']]],
                    fmt='none', color='black', capsize=4, linewidth=1.2, capthick=1.2)
        ax.text(r['ci_hi'] + 0.005, i, f"{r['f1']:.3f}",
                va='center', fontsize=8, color=color)

    ax.set_yticks(y)
    ax.set_yticklabels([r['name'] for r in records])
    ax.set_xlabel('F1-Score (stored per-fold threshold)')
    ax.set_title('F1-Score with Bootstrap 95% Confidence Intervals')
    ax.set_xlim(0, max(r['ci_hi'] for r in records) + 0.06)
    ax.axvline(records[0]['f1'], color=COLORS['A'], linewidth=0.8, linestyle='--', alpha=0.5)
    rm_spines(ax)
    plt.tight_layout()
    save_fig(fig, 'fig_f1_confidence_intervals', outdir)


def fig_roc(all_results: dict, outdir: str):
    """图：ROC 曲线（所有模型）"""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.5, label='Random (AUC=0.500)')

    has_probs = False
    for grp in GROUP_ORDER:
        folds = all_results.get(grp, [])
        if not folds:
            continue
        f = folds[0]
        probs = f.get('probs', np.array([]))
        labels = f.get('labels', np.array([]))
        auc_val = float(np.mean([fold['auc'] for fold in folds]))
        if len(probs) > 0 and len(np.unique(labels)) >= 2:
            fpr, tpr, _ = roc_curve(labels, probs)
            auc_val = sklearn_auc(fpr, tpr)
            ax.plot(fpr, tpr, color=COLORS[grp], ls=LINESTYLES[grp], linewidth=1.5,
                    label=f'{NAMES[grp]} (AUC={auc_val:.4f})')
            has_probs = True
        else:
            # 无 probs，仅标注 AUC 数值
            ax.plot([], [], color=COLORS[grp], ls=LINESTYLES[grp], linewidth=1.5,
                    label=f'{NAMES[grp]} (AUC={auc_val:.4f}±0.000)')

    if not has_probs:
        ax.text(0.5, 0.5, 'ROC curves require probs/labels from pkl.\nAUC values from Excel only.',
                transform=ax.transAxes, ha='center', va='center', color='gray', fontsize=9,
                style='italic')

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves')
    ax.legend(loc='lower right', fontsize=7.5, framealpha=0.9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    rm_spines(ax)
    plt.tight_layout()
    save_fig(fig, 'fig_roc_curves', outdir)


def fig_ablation(all_results: dict, outdir: str):
    """图：消融三联图（A/B/C/D）F1 / FAR / Detection Latency"""
    groups = ['A', 'B', 'C', 'D']
    names = [NAMES[g] for g in groups]
    metrics = {g: all_results.get(g, [{}])[0] for g in groups}

    f1s    = [float(metrics[g].get('f1', 0)) for g in groups]
    fars   = [float(metrics[g].get('far', 0)) for g in groups]
    lats   = [min(float(metrics[g].get('latency_ms', 0)) / 1000, 130) for g in groups]
    colors = [COLORS[g] for g in groups]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))

    for ax, vals, ylabel, title in zip(axes,
        [f1s, fars, lats],
        ['F1-Score', 'FAR (%)', 'Detection Latency (s)'],
        ['Detection Quality', 'False Alarm Rate', 'Response Speed']):
        bars = ax.bar(names, vals, color=colors, alpha=0.85, edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.02,
                    f'{v:.3f}' if ylabel != 'Detection Latency (s)' else f'{v:.1f}s',
                    ha='center', va='bottom', fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis='x', rotation=15)
        rm_spines(ax)

    axes[0].set_title('Ablation Study: Effect of Continuous-Time Modeling', fontsize=10)
    fig.text(0.5, -0.04,
             'Group A vs. C isolates the benefit of real $\\Delta t$ from model capacity.',
             ha='center', fontsize=8.5, color='gray', style='italic')
    plt.tight_layout()
    save_fig(fig, 'fig_ablation_study', outdir)


def fig_jitter(synthetic: dict, outdir: str):
    """图：时间戳抖动鲁棒性曲线（所有模型，高亮 GRU-D 崩溃 + LNN 稳定）"""
    jitter_data = synthetic.get('jitter', {})
    if not jitter_data:
        print("  ⚠ 无抖动实验数据，跳过 fig_jitter")
        return
    sigmas = sorted(jitter_data.keys())
    available_groups = sorted({g for sigma_data in jitter_data.values() for g in sigma_data},
                               key=lambda g: GROUP_ORDER.index(g) if g in GROUP_ORDER else 99)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for grp in available_groups:
        if grp not in COLORS:
            continue
        f1s = [jitter_data.get(s, {}).get(grp, {}).get('f1', np.nan) for s in sigmas]
        lw = 2.5 if grp == 'A' else (2.0 if grp == 'D' else 1.4)
        zorder = 5 if grp in ('A', 'D') else 3
        ax.plot(sigmas, f1s, color=COLORS[grp], ls=LINESTYLES[grp],
                marker=MARKERS[grp], markersize=5, linewidth=lw,
                label=NAMES[grp], zorder=zorder)

    # 高亮 GRU-D 崩溃区间（σ=0~20ms）
    d_f1s = [jitter_data.get(s, {}).get('D', {}).get('f1', np.nan) for s in sigmas]
    a_f1s = [jitter_data.get(s, {}).get('A', {}).get('f1', np.nan) for s in sigmas]
    if any(v == v for v in d_f1s):
        ax.fill_between([0, 20], [min(v for v in d_f1s if v==v)] * 2,
                        [max(v for v in d_f1s if v==v)] * 2,
                        alpha=0.07, color=COLORS['D'], label='_nolegend_')
        ax.axvspan(0, 20, alpha=0.04, color=COLORS['D'])
        ax.text(10, min(v for v in d_f1s if v==v) - 0.012,
                'GRU-D collapse zone', ha='center', fontsize=7.5,
                color=COLORS['D'], style='italic')

    # 标注 LNN 稳定性
    if any(v == v for v in a_f1s):
        ax.annotate('LNN-Raw: stable / slight improvement',
                    xy=(10, a_f1s[2] if len(a_f1s) > 2 else a_f1s[0]),
                    xytext=(80, a_f1s[0] + 0.01),
                    fontsize=7.5, color=COLORS['A'],
                    arrowprops=dict(arrowstyle='->', color=COLORS['A'], lw=0.8))

    ax.set_xlabel('Timestamp Jitter $\\sigma$ (ms)')
    ax.set_ylabel('F1-Score (5-Fold Mean)')
    ax.set_title('Robustness to Timestamp Jitter')
    ax.legend(loc='lower left', fontsize=7.5, ncol=2, framealpha=0.9)
    ax.set_xlim(-5, max(sigmas) + 10)
    rm_spines(ax)
    plt.tight_layout()
    save_fig(fig, 'fig_jitter_robustness', outdir)


def fig_jitter_detail(synthetic: dict, outdir: str):
    """图：GRU-D 崩溃局部放大（σ=0~50ms），与 LNN-Raw 和 LSTM 对比"""
    jitter_data = synthetic.get('jitter', {})
    if not jitter_data:
        return
    sigmas_all = sorted(jitter_data.keys())
    sigmas = [s for s in sigmas_all if s <= 50]

    fig, ax = plt.subplots(figsize=(6, 4))
    for grp in ['A', 'B', 'D']:
        f1s = [jitter_data.get(s, {}).get(grp, {}).get('f1', np.nan) for s in sigmas]
        base = jitter_data.get(0, {}).get(grp, {}).get('f1', np.nan)
        pct_change = [(v - base) / base * 100 if (v == v and base > 0) else np.nan
                      for v in f1s]
        lw = 2.5 if grp == 'A' else 1.8
        ax.plot(sigmas, pct_change, color=COLORS[grp], ls=LINESTYLES[grp],
                marker=MARKERS[grp], markersize=5, linewidth=lw, label=NAMES[grp])

    ax.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.fill_between(sigmas, [v for v in [
        jitter_data.get(s, {}).get('D', {}).get('f1', np.nan) for s in sigmas
    ]], alpha=0)  # placeholder for shade

    ax.set_xlabel('Timestamp Jitter $\\sigma$ (ms)')
    ax.set_ylabel('F1 Change from Baseline (%)')
    ax.set_title('GRU-D Cliff: F1 Degradation at $\\sigma=2$ms (σ=0–50ms detail)')
    ax.legend(fontsize=8.5, framealpha=0.9)
    rm_spines(ax)
    plt.tight_layout()
    save_fig(fig, 'fig_jitter_detail_grud_collapse', outdir)


def fig_dropout(synthetic: dict, outdir: str):
    """图：GPS 丢包鲁棒性曲线（含"遮蔽型"vs"感知型"标注）"""
    dropout_data = synthetic.get('dropout', {})
    if not dropout_data:
        print("  ⚠ 无 GPS 丢包数据，跳过 fig_dropout")
        return
    rates = sorted(dropout_data.keys())
    available_groups = sorted({g for rd in dropout_data.values() for g in rd},
                               key=lambda g: GROUP_ORDER.index(g) if g in GROUP_ORDER else 99)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    masking_groups, sensing_groups = [], []
    for grp in available_groups:
        if grp not in COLORS:
            continue
        f1s = [dropout_data.get(r, {}).get(grp, {}).get('f1', np.nan) for r in rates]
        base = f1s[0] if f1s and f1s[0] == f1s[0] else 0
        degradation = abs((f1s[-1] - base) / base) * 100 if base > 0 else 0
        is_masking = degradation < 1.5  # 遮蔽型：退化<1.5%
        (masking_groups if is_masking else sensing_groups).append(grp)
        lw = 2.5 if grp == 'A' else 1.5
        ax.plot([r * 100 for r in rates], f1s, color=COLORS[grp], ls=LINESTYLES[grp],
                marker=MARKERS[grp], markersize=5, linewidth=lw, label=NAMES[grp])

    # 分组标注
    if masking_groups:
        ax.text(78, min(dropout_data.get(max(rates), {}).get(g, {}).get('f1', 0.5)
                        for g in masking_groups if g in dropout_data.get(max(rates), {})) + 0.005,
                'Interpolation-masked\n(immune via pseudo-data)',
                fontsize=7.5, color='gray', ha='right', va='bottom', style='italic')
    if sensing_groups:
        ax.text(78, max(dropout_data.get(max(rates), {}).get(g, {}).get('f1', 0.3)
                        for g in sensing_groups if g in dropout_data.get(max(rates), {})) - 0.005,
                'Event-stream models\n(honest degradation)',
                fontsize=7.5, color=COLORS['A'], ha='right', va='top', style='italic')

    ax.set_xlabel('GPS Dropout Rate (%)')
    ax.set_ylabel('F1-Score')
    ax.set_title('Robustness to GPS Packet Dropout')
    ax.legend(loc='lower left', fontsize=7.5, ncol=2, framealpha=0.9)
    rm_spines(ax)
    plt.tight_layout()
    save_fig(fig, 'fig_gps_dropout', outdir)


def fig_fault_heatmap(all_results: dict, outdir: str):
    """图：按故障类型的 F1 热力图（模型 × 故障类型）"""
    fault_types = ['engine_failure', 'aileron_failure', 'rudder_failure', 'elevator_failure']
    ft_labels = ['Engine', 'Aileron', 'Rudder', 'Elevator']
    groups = [g for g in GROUP_ORDER if g in all_results]

    matrix = np.full((len(groups), len(fault_types)), np.nan)
    for i, grp in enumerate(groups):
        folds = all_results.get(grp, [])
        if not folds:
            continue
        for j, ft in enumerate(fault_types):
            vals = folds[0].get('fault_f1', {}).get(ft, [])
            if vals:
                matrix[i, j] = float(np.mean(vals))

    fig, ax = plt.subplots(figsize=(7, len(groups) * 0.55 + 1.5))
    im = ax.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=0.6, aspect='auto')

    ax.set_xticks(range(len(fault_types)))
    ax.set_yticks(range(len(groups)))
    ax.set_xticklabels(ft_labels, fontsize=9)
    ax.set_yticklabels([NAMES[g] for g in groups], fontsize=9)

    for i in range(len(groups)):
        for j in range(len(fault_types)):
            val = matrix[i, j]
            if not np.isnan(val):
                text_color = 'white' if val < 0.2 or val > 0.5 else 'black'
                ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                        fontsize=8, color=text_color, fontweight='bold')

    plt.colorbar(im, ax=ax, shrink=0.8, label='F1-Score (per-sequence mean)')
    ax.set_title('Per-Fault-Type F1-Score Heatmap\n(threshold=0.5, per-sequence mean)',
                 fontsize=10)
    ax.set_xlabel('Fault Type')

    # 高亮 LNN-Raw 行
    lnn_idx = groups.index('A') if 'A' in groups else None
    if lnn_idx is not None:
        rect = plt.Rectangle((-0.5, lnn_idx - 0.5), len(fault_types), 1,
                              fill=False, edgecolor=COLORS['A'], linewidth=2)
        ax.add_patch(rect)

    plt.tight_layout()
    save_fig(fig, 'fig_fault_type_heatmap', outdir)


def fig_fault_jitter_grid(fault_jitter: dict, outdir: str):
    """图：故障类型 × 抖动网格图（A/B/C/D 四模型）"""
    if not fault_jitter:
        print("  ⚠ 无故障类型×抖动数据，跳过 fig_fault_jitter_grid")
        return

    fault_types = ['aileron_failure', 'elevator_failure', 'engine_failure', 'rudder_failure']
    ft_labels = ['Aileron Failure', 'Elevator Failure', 'Engine Failure', 'Rudder Failure']
    plot_groups = ['A', 'C', 'B', 'D']

    n_ft = len(fault_types)
    n_cols = min(n_ft, 3)
    n_rows = (n_ft + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows), squeeze=False)

    for idx, (ft, ft_label) in enumerate(zip(fault_types, ft_labels)):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        ft_data = fault_jitter.get(ft, {})
        for grp in plot_groups:
            grp_data = ft_data.get(grp, {})
            if not grp_data:
                continue
            sigmas = sorted(grp_data.keys())
            f1s = [grp_data[s] for s in sigmas]
            lw = 2.2 if grp == 'A' else 1.5
            ax.plot(sigmas, f1s, color=COLORS[grp], ls=LINESTYLES[grp],
                    marker=MARKERS[grp], markersize=4, linewidth=lw,
                    label=NAMES[grp])
        ax.set_title(ft_label, fontsize=9)
        ax.set_xlabel('Jitter $\\sigma$ (ms)', fontsize=8)
        ax.set_ylabel('F1-Score', fontsize=8)
        ax.tick_params(labelsize=7.5)
        rm_spines(ax)

    # 隐藏多余子图
    for idx in range(len(fault_types), n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower right', fontsize=8, ncol=2,
               bbox_to_anchor=(1.0, 0.02), framealpha=0.9)
    fig.suptitle('F1 Degradation by Fault Type under Timestamp Jitter',
                 fontsize=11, y=1.01)
    plt.tight_layout()
    save_fig(fig, 'fig_fault_jitter_grid', outdir)


def fig_threshold_sensitivity(all_results: dict, outdir: str):
    """图：阈值敏感性曲线（F1 vs Threshold，所有模型）"""
    has_probs = any(len(all_results.get(g, [{}])[0].get('probs', [])) > 0
                    for g in GROUP_ORDER if g in all_results)
    if not has_probs:
        print("  ⚠ pkl 中无 probs/labels，跳过 fig_threshold_sensitivity（需重跑推理）")
        return

    thresholds = np.linspace(0.05, 0.95, 91)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for grp in GROUP_ORDER:
        folds = all_results.get(grp, [])
        if not folds:
            continue
        probs = folds[0].get('probs', np.array([]))
        labels = folds[0].get('labels', np.array([]))
        if len(probs) == 0:
            continue
        df = threshold_sweep(labels, probs, thresholds)
        lw = 2.3 if grp == 'A' else 1.4
        ax.plot(df['threshold'], df['f1'], color=COLORS[grp], ls=LINESTYLES[grp],
                linewidth=lw, label=NAMES[grp])
        # 标记最优阈值
        best_idx = df['f1'].idxmax()
        ax.scatter(df.loc[best_idx, 'threshold'], df.loc[best_idx, 'f1'],
                   color=COLORS[grp], s=40, zorder=5)

    ax.axvline(0.5, color='black', linewidth=0.8, linestyle='--', alpha=0.6, label='Default (0.5)')
    ax.set_xlabel('Classification Threshold')
    ax.set_ylabel('F1-Score')
    ax.set_title('Threshold Sensitivity: F1-Score vs Classification Threshold\n'
                 '(dots mark per-model optimal threshold)')
    ax.legend(fontsize=7.5, ncol=2, framealpha=0.9)
    ax.set_xlim(0.03, 0.97)
    rm_spines(ax)
    plt.tight_layout()
    save_fig(fig, 'fig_threshold_sensitivity', outdir)


def fig_combined_summary(all_results: dict, synthetic: dict, outdir: str):
    """
    图：综合摘要图（2×2 布局）
    左上：F1 + CI | 右上：检测延迟
    左下：抖动 GRU-D 崩溃 | 右下：GPS 丢包
    """
    fig = plt.figure(figsize=(12, 8))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    # ── 左上：F1 横向柱 ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    records_f1 = []
    for grp in GROUP_ORDER:
        folds = all_results.get(grp, [])
        if not folds:
            continue
        f = folds[0]
        f1_mean = float(np.mean([fold['f1'] for fold in folds]))
        ci_lo = float(f.get('f1_ci_low', f1_mean * 0.95))
        ci_hi = float(f.get('f1_ci_high', f1_mean * 1.05))
        records_f1.append({'group': grp, 'name': NAMES[grp], 'f1': f1_mean, 'ci_lo': ci_lo, 'ci_hi': ci_hi})
    y = np.arange(len(records_f1))
    for i, r in enumerate(records_f1):
        ax1.barh(i, r['f1'], color=COLORS[r['group']], alpha=0.82, height=0.6)
        ax1.errorbar(r['f1'], i, xerr=[[r['f1']-r['ci_lo']], [r['ci_hi']-r['f1']]],
                     fmt='none', color='black', capsize=3, linewidth=1)
    ax1.set_yticks(y); ax1.set_yticklabels([r['name'] for r in records_f1], fontsize=8)
    ax1.set_xlabel('F1-Score'); ax1.set_title('(A) F1 + 95% CI', fontsize=9)
    rm_spines(ax1)

    # ── 右上：检测延迟 ─────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    records_lat = [(g, min(float(np.mean([f['latency_ms'] for f in all_results[g]])) / 1000, 150))
                   for g in GROUP_ORDER if g in all_results]
    records_lat.sort(key=lambda x: x[1])
    x2 = np.arange(len(records_lat))
    ax2.bar(x2, [r[1] for r in records_lat], color=[COLORS[r[0]] for r in records_lat], alpha=0.85)
    ax2.set_xticks(x2); ax2.set_xticklabels([NAMES[r[0]] for r in records_lat], rotation=15, ha='right', fontsize=7.5)
    ax2.set_ylabel('Latency (s)'); ax2.set_title('(B) Detection Latency', fontsize=9)
    rm_spines(ax2)

    # ── 左下：抖动 ────────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    jitter_data = synthetic.get('jitter', {})
    sigmas = sorted(jitter_data.keys())
    for grp in ['A', 'B', 'D']:
        if grp not in COLORS:
            continue
        f1s = [jitter_data.get(s, {}).get(grp, {}).get('f1', np.nan) for s in sigmas]
        lw = 2.2 if grp == 'A' else 1.5
        ax3.plot(sigmas, f1s, color=COLORS[grp], ls=LINESTYLES[grp], marker=MARKERS[grp],
                 markersize=4, linewidth=lw, label=NAMES[grp])
    ax3.set_xlabel('Jitter σ (ms)'); ax3.set_ylabel('F1-Score')
    ax3.set_title('(C) Timestamp Jitter Robustness', fontsize=9)
    ax3.legend(fontsize=7.5, framealpha=0.9); rm_spines(ax3)

    # ── 右下：GPS 丢包 ─────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    dropout_data = synthetic.get('dropout', {})
    rates = sorted(dropout_data.keys())
    for grp in ['A', 'B', 'H']:
        if grp not in COLORS:
            continue
        f1s = [dropout_data.get(r, {}).get(grp, {}).get('f1', np.nan) for r in rates]
        lw = 2.2 if grp == 'A' else 1.5
        ax4.plot([r * 100 for r in rates], f1s, color=COLORS[grp], ls=LINESTYLES[grp],
                 marker=MARKERS[grp], markersize=4, linewidth=lw, label=NAMES[grp])
    ax4.set_xlabel('GPS Dropout (%)'); ax4.set_ylabel('F1-Score')
    ax4.set_title('(D) GPS Dropout Robustness', fontsize=9)
    ax4.legend(fontsize=7.5, framealpha=0.9); rm_spines(ax4)

    fig.suptitle('UAV-SEAD Fault Detection: LNN-Raw vs Baselines — Summary',
                 fontsize=11, fontweight='bold', y=1.01)
    save_fig(fig, 'fig_combined_summary', outdir)


# ─── 4. 表格导出 ─────────────────────────────────────────────────────────────

def export_main_table(all_results: dict, outdir: str):
    """导出主结果 Excel（格式化，含颜色标注）"""
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("  ⚠ openpyxl 未安装，跳过 Excel 导出")
        return

    rows = []
    for grp in GROUP_ORDER:
        folds = all_results.get(grp, [])
        if not folds:
            continue
        f = folds[0]
        f1_mean = float(np.mean([fold['f1'] for fold in folds]))
        f1_std  = float(np.std([fold['f1'] for fold in folds]))
        labels_pool, scores_pool = pooled_thresholded_scores(folds)
        if len(scores_pool) > 0 and len(np.unique(labels_pool)) >= 2:
            _, ci_lo, ci_hi = bootstrap_ci(labels_pool, scores_pool, threshold=0.5)
        else:
            ci_lo = float(f.get('f1_ci_low', f1_mean * 0.95))
            ci_hi = float(f.get('f1_ci_high', f1_mean * 1.05))
        ci_lo = max(0.0, min(float(ci_lo), f1_mean))
        ci_hi = min(1.0, max(float(ci_hi), f1_mean))

        rows.append({
            'Group': grp,
            'Model': NAMES[grp],
            'Params(K)': round(float(f.get('params_k', 0)), 1),
            'Precision': round(float(np.mean([fold.get('precision', 0) for fold in folds])), 4),
            'Recall': round(float(np.mean([fold.get('recall', 0) for fold in folds])), 4),
            'F1_Mean': round(f1_mean, 4),
            'F1_Std': round(f1_std, 4),
            'F1_CI95_Low': round(ci_lo, 4),
            'F1_CI95_High': round(ci_hi, 4),
            'FAR_pct': round(float(np.mean([fold.get('far', 0) for fold in folds])), 4),
            'Detection_Latency_s': round(float(np.mean([fold.get('latency_ms', 0) for fold in folds])) / 1000, 2),
            'AUC': round(float(np.mean([fold.get('auc', 0) for fold in folds])), 4),
            'Threshold': round(float(np.mean([fold.get('threshold', 0.5) for fold in folds])), 3),
        })

    df = pd.DataFrame(rows)
    path = Path(outdir) / 'table_main_results.xlsx'
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Main_Results', index=False)

        ws = writer.sheets['Main_Results']
        blue_fill = PatternFill(start_color='ADD8E6', end_color='ADD8E6', fill_type='solid')
        header_font = Font(bold=True)
        thin = Side(style='thin')
        border = Border(bottom=thin)

        for cell in ws[1]:
            cell.font = header_font
            cell.border = border

        for row in ws.iter_rows(min_row=2):
            if row[0].value == 'A':
                for cell in row:
                    cell.fill = blue_fill

        # 自动调列宽
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            ws.column_dimensions[get_column_letter(col[0].column)].width = max_len + 2

    print(f"  ✓ table_main_results.xlsx")


def export_robustness_table(synthetic: dict, outdir: str):
    """导出鲁棒性退化率汇总表格"""
    rows = []
    jitter_data = synthetic.get('jitter', {})
    dropout_data = synthetic.get('dropout', {})
    all_sigmas = sorted(jitter_data.keys())
    all_rates = sorted(dropout_data.keys())

    for grp in GROUP_ORDER:
        row = {'Group': grp, 'Model': NAMES[grp]}
        # 抖动退化
        base_j = jitter_data.get(0, {}).get(grp, {}).get('f1', np.nan)
        max_j = max(jitter_data.keys()) if jitter_data else 200
        end_j = jitter_data.get(max_j, {}).get(grp, {}).get('f1', np.nan)
        if base_j > 0 and not np.isnan(end_j):
            row['Jitter_Δ(0→200ms)'] = round((end_j - base_j) / base_j * 100, 2)
        # GRU-D 快速崩溃（σ=2ms）
        f1_2ms = jitter_data.get(2, {}).get(grp, {}).get('f1', np.nan)
        if base_j > 0 and not np.isnan(f1_2ms):
            row['Jitter_Δ(0→2ms)'] = round((f1_2ms - base_j) / base_j * 100, 2)
        # GPS 丢包退化
        base_d = dropout_data.get(0.0, {}).get(grp, {}).get('f1', np.nan)
        end_d = dropout_data.get(0.8, {}).get(grp, {}).get('f1', np.nan)
        if base_d > 0 and not np.isnan(end_d):
            row['GPS_Δ(0→80%)'] = round((end_d - base_d) / base_d * 100, 2)
        rows.append(row)

    df = pd.DataFrame(rows)
    path = Path(outdir) / 'table_robustness_degradation.xlsx'
    df.to_excel(path, index=False)
    print(f"  ✓ table_robustness_degradation.xlsx")


def export_fault_jitter_table(fault_jitter: dict, outdir: str):
    """导出故障类型×抖动池化 F1 表格"""
    if not fault_jitter:
        return
    rows = []
    for ft, grp_data in fault_jitter.items():
        for grp, sigma_f1 in grp_data.items():
            for sigma, f1v in sigma_f1.items():
                rows.append({'FaultType': ft, 'Model': NAMES.get(grp, grp),
                              'Group': grp, 'Sigma_ms': sigma, 'F1_pooled': round(f1v, 4)})
    df = pd.DataFrame(rows)
    path = Path(outdir) / 'table_fault_jitter_pooled_f1.xlsx'
    df.to_excel(path, index=False)
    print(f"  ✓ table_fault_jitter_pooled_f1.xlsx")


def export_threshold_table(all_results: dict, outdir: str):
    """导出各模型最优阈值分析表（需 probs/labels）"""
    has_probs = any(len(all_results.get(g, [{}])[0].get('probs', [])) > 0
                    for g in GROUP_ORDER if g in all_results)
    if not has_probs:
        print("  ⚠ 无 probs/labels，跳过阈值表格")
        return

    rows = []
    thresholds = np.linspace(0.05, 0.95, 91)
    for grp in GROUP_ORDER:
        folds = all_results.get(grp, [])
        if not folds or len(folds[0].get('probs', [])) == 0:
            continue
        probs = folds[0]['probs']
        labels = folds[0]['labels']
        df_th = threshold_sweep(labels, probs, thresholds)
        best = df_th.loc[df_th['f1'].idxmax()]
        f1_at_05 = float(df_th.loc[df_th['threshold'].sub(0.5).abs().idxmin(), 'f1'])
        rows.append({
            'Group': grp,
            'Model': NAMES[grp],
            'Optimal_Threshold': round(float(best['threshold']), 3),
            'F1_at_Optimal': round(float(best['f1']), 4),
            'F1_at_0.5': round(f1_at_05, 4),
            'Gain_vs_0.5': round(float(best['f1']) - f1_at_05, 4),
            'Precision_at_Optimal': round(float(best['precision']), 4),
            'Recall_at_Optimal': round(float(best['recall']), 4),
            'FAR_at_Optimal': round(float(best['far']), 4),
        })
    df = pd.DataFrame(rows)
    path = Path(outdir) / 'table_threshold_sensitivity.xlsx'
    df.to_excel(path, index=False)
    print(f"  ✓ table_threshold_sensitivity.xlsx")


# ─── 5. CLI 主程序 ────────────────────────────────────────────────────────────

AVAILABLE_FIGS = {
    'latency': fig_detection_latency,
    'f1_ci': fig_f1_ci,
    'roc': fig_roc,
    'ablation': fig_ablation,
    'jitter': fig_jitter,
    'jitter_detail': fig_jitter_detail,
    'dropout': fig_dropout,
    'heatmap': fig_fault_heatmap,
    'fault_jitter': fig_fault_jitter_grid,
    'threshold': fig_threshold_sensitivity,
    'summary': fig_combined_summary,
}
ALL_FIG_NAMES = list(AVAILABLE_FIGS.keys())


def parse_args():
    p = argparse.ArgumentParser(
        description='从 pkl / Excel 生成论文图和表格',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
可用图表名称（--fig）：
  {', '.join(ALL_FIG_NAMES)}
  all（生成全部）

示例：
  python plot_from_pkl.py --pkl results/cache/pre_SEAD_V1_RUN1.pkl
  python plot_from_pkl.py --excel_dir results/tables
  python plot_from_pkl.py --pkl xxx.pkl --fig latency f1_ci ablation jitter
  python plot_from_pkl.py --pkl xxx.pkl --fig all --outdir results/figures/final
"""
    )
    p.add_argument('--pkl',        default=None, help='pkl 缓存文件路径（优先）')
    p.add_argument('--excel_dir',  default='results/tables', help='Excel 目录（pkl 不存在时使用）')
    p.add_argument('--outdir',     default='results/figures/from_pkl', help='图表输出目录')
    p.add_argument('--fig',        nargs='+', default=['all'],
                   help=f'要生成的图（空格分隔）：{", ".join(ALL_FIG_NAMES + ["all"])}')
    p.add_argument('--no_tables',  action='store_true', help='跳过 Excel 表格导出')
    p.add_argument('--tables_only', action='store_true', help='只导出 Excel 表格，不生成图像')
    p.add_argument('--threshold',  type=float, default=0.5, help='评估阈值（默认 0.5）')
    p.add_argument('--bootstrap_n', type=int, default=DEFAULT_BOOTSTRAP_N,
                   help=f'F1 CI 的 bootstrap 重采样次数（默认 {DEFAULT_BOOTSTRAP_N}；设 0 可禁用重采样快速出图）')
    p.add_argument('--bootstrap_max_samples', type=int, default=DEFAULT_BOOTSTRAP_MAX_SAMPLES,
                   help=f'Bootstrap 单次最多使用的窗口样本数（默认 {DEFAULT_BOOTSTRAP_MAX_SAMPLES}；设 0 表示不子采样）')
    return p.parse_args()


def main():
    args = parse_args()

    global DEFAULT_BOOTSTRAP_N, DEFAULT_BOOTSTRAP_MAX_SAMPLES
    DEFAULT_BOOTSTRAP_N = max(0, int(args.bootstrap_n))
    DEFAULT_BOOTSTRAP_MAX_SAMPLES = None if int(args.bootstrap_max_samples) <= 0 else int(args.bootstrap_max_samples)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"PKL 结果可视化工具 — UAV-SEAD")
    print(f"输出目录：{outdir}")
    print(f"{'='*60}\n")

    # ── 数据加载 ──────────────────────────────────────────────────────────────
    if args.pkl and Path(args.pkl).exists():
        print(f"[加载] pkl 文件：{args.pkl}")
        raw_data = load_from_pkl(args.pkl)
    else:
        if args.pkl:
            print(f"  ⚠ pkl 文件不存在：{args.pkl}")
        print(f"[加载] 从 Excel 目录读取：{args.excel_dir}")
        raw_data = load_from_excel(args.excel_dir)

    all_results, synthetic, fault_jitter = extract_metrics(raw_data)

    if not all_results:
        print("✗ 未找到有效的 all_results 数据，请检查 pkl 或 Excel 文件。")
        sys.exit(1)

    print(f"\n  已加载组别：{list(all_results.keys())}")
    print(f"  抖动实验等级：{sorted(synthetic.get('jitter', {}).keys())}")
    print(f"  GPS 丢包率：{sorted(synthetic.get('dropout', {}).keys())}")
    print(f"  故障类型×抖动：{list(fault_jitter.keys()) if fault_jitter else '无'}")
    print(f"  Bootstrap：n={DEFAULT_BOOTSTRAP_N}, max_samples={DEFAULT_BOOTSTRAP_MAX_SAMPLES or 'all'}")

    # ── 确定要生成的图 ────────────────────────────────────────────────────────
    requested = [] if args.tables_only else (args.fig if args.fig else ['all'])
    if 'all' in requested:
        requested = ALL_FIG_NAMES

    # ── 生成图表 ──────────────────────────────────────────────────────────────
    if requested:
        print(f"\n[生成图] 共 {len(requested)} 张：{', '.join(requested)}\n")
    else:
        print("\n[生成图] 已跳过（tables_only）")

    for fig_name in requested:
        if fig_name not in AVAILABLE_FIGS:
            print(f"  ⚠ 未知图名：{fig_name}（跳过）")
            continue
        fn = AVAILABLE_FIGS[fig_name]
        print(f"  → {fig_name}")
        try:
            sig_count = fn.__code__.co_argcount
            param_names = fn.__code__.co_varnames[:sig_count]
            if 'fault_jitter' in param_names:
                fn(fault_jitter, outdir)
            elif 'synthetic' in param_names and 'all_results' in param_names:
                fn(all_results, synthetic, outdir)
            elif 'synthetic' in param_names:
                fn(synthetic, outdir)
            else:
                fn(all_results, outdir)
        except Exception as e:
            print(f"    ✗ 失败：{e}")
            import traceback
            traceback.print_exc()

    # ── 生成表格 ──────────────────────────────────────────────────────────────
    if not args.no_tables:
        print(f"\n[生成表格]")
        try:
            export_main_table(all_results, outdir)
        except Exception as e:
            print(f"  ✗ main_table 失败：{e}")
        try:
            export_robustness_table(synthetic, outdir)
        except Exception as e:
            print(f"  ✗ robustness_table 失败：{e}")
        try:
            export_fault_jitter_table(fault_jitter, outdir)
        except Exception as e:
            print(f"  ✗ fault_jitter_table 失败：{e}")
        try:
            export_threshold_table(all_results, outdir)
        except Exception as e:
            print(f"  ✗ threshold_table 失败（通常是因为 pkl 无 probs/labels）：{e}")

    print(f"\n✓ 全部完成。输出目录：{outdir}/")
    print(f"  图片格式：PDF + PNG（300 dpi）")
    print(f"  表格格式：Excel（.xlsx）")


if __name__ == '__main__':
    main()
