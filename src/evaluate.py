"""
evaluate.py — 评估/推理缓存生成器
=================================

职责边界：
  - 只负责加载模型、在数据集上推理、计算指标，并把结果保存为 pickle 缓存；
  - 不再负责生成 Excel 表格或论文图；
  - 表格与图像统一交给 plot_from_pkl.py。

推荐用法（项目根目录）：
  python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
      --save_results results/cache/sead_eval.pkl
  python src/plot_from_pkl.py --pkl results/cache/sead_eval.pkl --fig all \
      --outdir results/figures/sead_eval

兼容说明：
  --synthetic 仍表示“只运行合成鲁棒性实验并保存 pkl”；
  --fig / --load_results 不再在 evaluate.py 内画图，请改用 plot_from_pkl.py。
"""

import argparse
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config_paths import (
    MODELS_BASE, MODELS_BASE_SEAD, MODELS_EKF, MODELS_EKF_SEAD, MODELS_LNN, MODELS_LNN_SEAD,
    RESULTS_FIG, RESULTS_TAB,
)
from data_loader import (
    TOTAL_FEATURE_DIM,
    add_sensor_dropout, add_timestamp_jitter,
    apply_normalization, compute_normalization,
    get_fold_splits, load_dataset, rebuild_sync_from_events,
)
from ekf_estimate import run_ekf_on_sequence
from metrics import (
    compute_auc, compute_detection_latency_ms,
    compute_f1, compute_far, bootstrap_ci, friedman_test,
)
from train_baselines import (
    GRUDModel, GRUModel, LSTMModel, TransformerModel,
    Time2VecTransformerModel, SyncSensorDataset,
)
from train_lnn import (
    AsyncSensorDataset, LNNModel,
    get_lnn_input_dim, get_lnn_dataset_kwargs,
)

warnings.filterwarnings('ignore')

TS = datetime.now().strftime('%Y%m%d_%H%M%S')

# ─── 全局绘图样式（SCI 期刊规范）─────────────────────────────────────────────

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'lines.linewidth': 1.5,
    'axes.linewidth': 0.8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# 色盲友好颜色方案（Wong 2011 + 扩展）
COLORS = {
    'A': '#0072B2', 'B': '#E69F00', 'C': '#009E73',
    'D': '#CC79A7', 'E': '#56B4E9', 'G': '#F0E442',
    'F': '#D55E00', 'H': '#332288',
}
GROUP_NAMES = {
    'A': 'LNN-Raw',
    'B': 'LSTM+Interp',
    'C': 'LNN-UniformΔt',
    'D': 'GRU-D',
    'E': 'GRU+Interp',
    'G': 'Transformer',
    'F': 'EKF',
    'H': 'Time2Vec-T',
}

# 合成实验参数（与 config.yaml 对应，可被 config 覆盖）
JITTER_LEVELS_MS  = [0, 5, 20, 50, 100]   # 默认值，运行时被 config 覆盖
GPS_DROPOUT_RATES = [0.0, 0.2, 0.5, 0.8]  # 默认值，运行时被 config 覆盖
# 合成实验参与方法：A/B/C/G（代表性方法对比）+ D/H（新增对比）
MODELS_FOR_SYNTHETIC = ['A', 'B', 'C', 'D', 'G', 'H']


# ─── 工具函数 ──────────────────────────────────────────────────────────────────

def remove_top_right_spines(ax):
    """移除上边框和右边框（SCI 标准样式）"""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def save_figure(fig, name: str, fig_dir: Path):
    """保存为 PDF + PNG（300dpi），图中文字全英文"""
    fig_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ['pdf', 'png']:
        fig.savefig(fig_dir / f"{name}.{fmt}", format=fmt)
    print(f"  图像已保存：{name}.pdf / .png")


def load_config(config_path: Path = None, dataset_hint: str = None):
    """加载配置文件，自动根据数据集选择 config_alfa.yaml / config_sead.yaml"""
    from types import SimpleNamespace
    if config_path is None:
        root = Path(__file__).parent.parent
        if dataset_hint == 'uav_sead':
            candidate = root / 'config_sead.yaml'
        else:
            candidate = root / 'config_alfa.yaml'
        config_path = candidate if candidate.exists() else root / 'config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)



def normalize_state_dict_for_eval(state_dict: dict) -> dict:
    """
    兼容 torch.compile 保存出的 `_orig_mod.` 前缀键名。
    新训练代码已保存未编译模型的 state_dict；该函数用于兜底加载旧 checkpoint。
    """
    if state_dict and all(k.startswith('_orig_mod.') for k in state_dict.keys()):
        return {k[len('_orig_mod.'):]: v for k, v in state_dict.items()}
    return state_dict


# ─── 模型加载 ──────────────────────────────────────────────────────────────────

def _cfg(config, name: str, fallback_name: str = None, default=None):
    """读取 baseline 专用配置；不存在时回退到通用配置。"""
    if hasattr(config, name):
        return getattr(config, name)
    if fallback_name and hasattr(config, fallback_name):
        return getattr(config, fallback_name)
    return default


def _baseline_dims(config):
    return {
        'rnn_hidden': int(_cfg(config, 'baseline_lstm_hidden', 'lstm_hidden', 128)),
        'rnn_layers': int(_cfg(config, 'baseline_lstm_layers', 'lstm_layers', 2)),
        'grud_layers': int(_cfg(config, 'baseline_grud_layers', None, 1)),
        'dropout': float(_cfg(config, 'baseline_dropout', 'lstm_dropout', 0.1)),
        'tr_d_model': int(_cfg(config, 'baseline_transformer_d_model', 'transformer_d_model', 64)),
        'tr_nhead': int(_cfg(config, 'baseline_transformer_nhead', 'transformer_nhead', 4)),
        'tr_layers': int(_cfg(config, 'baseline_transformer_layers', 'transformer_layers', 2)),
        't2v_k': int(_cfg(config, 'baseline_time2vec_k', 'time2vec_k', 32)),
    }

def load_best_model(group: str, fold_k: int, device: torch.device, config,
                    dataset: str = "alfa"):
    """
    从磁盘加载指定组/折的最优模型及归一化参数。
    dataset 参数决定从哪个数据集的模型目录加载。
    未找到时返回 (None, None)。
    """
    _lnn_dir = MODELS_LNN_SEAD if dataset == "uav_sead" else MODELS_LNN
    _base_dir = MODELS_BASE_SEAD if dataset == "uav_sead" else MODELS_BASE
    best_dir = _lnn_dir / 'best' if group in ('A', 'C') else _base_dir / 'best'
    ckpts = sorted(best_dir.glob(f"group{group}_fold{fold_k}_best_*.pth"))
    if not ckpts:
        return None, None

    ckpt = torch.load(ckpts[-1], map_location=device, weights_only=False)
    bd = _baseline_dims(config)

    if group == 'A' or group == 'C':
        mc        = ckpt.get('model_config', {}) or {}
        input_dim = int(mc.get('input_dim', get_lnn_input_dim(config)))
        model     = LNNModel(input_dim, config.lnn_units,
                             dropout=getattr(config, 'lnn_dropout', 0.0))
    elif group == 'B':
        model = LSTMModel(TOTAL_FEATURE_DIM, bd['rnn_hidden'],
                          bd['rnn_layers'], bd['dropout'])
    elif group == 'D':
        model = GRUDModel(TOTAL_FEATURE_DIM, bd['rnn_hidden'],
                          bd['grud_layers'], bd['dropout'])
    elif group == 'E':
        model = GRUModel(TOTAL_FEATURE_DIM, bd['rnn_hidden'],
                         bd['rnn_layers'], bd['dropout'])
    elif group == 'G':
        model = TransformerModel(TOTAL_FEATURE_DIM, bd['tr_d_model'],
                                 bd['tr_nhead'], bd['tr_layers'],
                                 bd['dropout'])
    elif group == 'H':
        model = Time2VecTransformerModel(
            TOTAL_FEATURE_DIM, bd['tr_d_model'],
            bd['tr_nhead'], bd['tr_layers'],
            bd['dropout'],
            time2vec_k=bd['t2v_k'],
        )
    else:
        return None, None

    model.load_state_dict(normalize_state_dict_for_eval(ckpt['model_state_dict']))
    model.to(device).eval()

    # 训练阶段 A/C 组可能启用 threshold sweep，并把最佳阈值写入 checkpoint。
    # 评估必须读取该阈值，否则会出现“训练 best 指标”和“evaluate 指标”口径不一致。
    val_metrics = ckpt.get('val_metrics', {}) or {}
    eval_threshold = ckpt.get('best_threshold', val_metrics.get('threshold', getattr(config, 'fault_threshold', 0.5)))
    try:
        eval_threshold = float(eval_threshold)
    except Exception:
        eval_threshold = float(getattr(config, 'fault_threshold', 0.5))
    model.eval_threshold = eval_threshold
    model.checkpoint_path = str(ckpts[-1])

    params_k = round(sum(p.numel() for p in model.parameters()) / 1000, 1)
    norm_params = ckpt.get('norm_params')
    return model, norm_params


# ─── 推理函数 ──────────────────────────────────────────────────────────────────

def _make_loader(ds, config):
    """
    统一 DataLoader 构造。
    · num_workers 读取 config.num_workers（ALFA=8，SEAD=4~5），
      让 CPU 数据预取与 GPU 推理真正并行，消除 GPU 等待 CPU 的空转。
    · persistent_workers=True 避免每次 DataLoader 迭代完毕后销毁/重建 worker 进程，
      在按序列逐条推理（fault_f1 细分）时效果显著。
    · pin_memory 仅在 CUDA 可用时开启，避免 CPU-only 机器报错。
    """
    from torch.utils.data import DataLoader
    nw = getattr(config, 'num_workers', 0)
    pm = getattr(config, 'pin_memory', False) and torch.cuda.is_available()
    return DataLoader(ds, batch_size=config.batch_size, shuffle=False,
                      num_workers=nw, pin_memory=pm,
                      persistent_workers=(nw > 0))


def _dispatch_infer(model, test_seqs, group, config, device, norm_params):
    """统一推理分发，消除各处重复的 if/elif 链。"""
    if group in ('A', 'C'):
        return infer_lnn(model, test_seqs, config, device,
                         is_constant_dt=(group == 'C'), norm_params=norm_params)
    elif group == 'H':
        return infer_h(model, test_seqs, config, device, norm_params=norm_params)
    else:
        return infer_sync(model, test_seqs, group, config, device, norm_params=norm_params)


@torch.no_grad()
def infer_lnn(model, test_seqs: list, config, device: torch.device,
              is_constant_dt: bool = False, norm_params: dict = None):
    """
    LNN（A/C 组）推理。
    norm_params: 若提供则在 AsyncSensorDataset 内部归一化（无需预先调用 apply_normalization）。
    返回：(probs, labels, timestamps) 均为 np.ndarray
    """
    from torch.cuda.amp import autocast

    group = 'C' if is_constant_dt else 'A'
    ds = AsyncSensorDataset(
        test_seqs, config.window_size, config.window_stride,
        group=group,
        constant_dt=getattr(config, 'sync_step_ms', 40) / 1000.0,
        norm_params=norm_params,
        **get_lnn_dataset_kwargs(config),
    )
    if len(ds) == 0:
        return np.array([]), np.array([]), np.array([])

    loader = _make_loader(ds, config)
    all_probs, all_labels, all_ts = [], [], []

    for x, delta_t, labels, timestamps in loader:
        x = x.to(device, non_blocking=True)
        delta_t = delta_t.to(device, non_blocking=True)
        with autocast(enabled=(device.type == 'cuda')):
            probs = model(x, delta_t).squeeze(-1).cpu().float().numpy()
        all_probs.append(probs.reshape(-1))
        all_labels.append(labels.numpy().reshape(-1))
        all_ts.append(timestamps.numpy().reshape(-1))

    probs_arr = np.concatenate(all_probs) if all_probs else np.array([])
    labels_arr = np.concatenate(all_labels) if all_labels else np.array([])
    ts_arr = np.concatenate(all_ts) if all_ts else np.array([])
    return probs_arr, labels_arr, ts_arr


@torch.no_grad()
def infer_sync(model, test_seqs: list, group: str, config, device: torch.device,
               norm_params: dict = None):
    """
    同步基线（B/D/E/G 组）推理；H 组由 infer_h 单独处理。
    B/E/G 输出 logits，需过 sigmoid；D（GRU-D）输出概率，无需重复 sigmoid。
    返回：(probs, labels, timestamps) 均为 np.ndarray
    """
    from torch.cuda.amp import autocast

    ds = SyncSensorDataset(test_seqs, config.window_size, config.window_stride,
                           group=group, norm_params=norm_params)
    if len(ds) == 0:
        return np.array([]), np.array([]), np.array([])

    loader = _make_loader(ds, config)
    all_probs, all_labels, all_ts = [], [], []

    for feat, mask, labels, timestamps in loader:
        feat = feat.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with autocast(enabled=(device.type == 'cuda')):
            if group == 'D':
                # GRU-D 输出概率（内置 sigmoid）
                probs = model(feat, mask).squeeze(-1)
            else:
                # B/E/G 输出 logits，需过 sigmoid 转为概率
                probs = torch.sigmoid(model(feat).squeeze(-1))
        all_probs.append(probs.cpu().float().numpy().reshape(-1))
        all_labels.append(labels.numpy().reshape(-1))
        all_ts.append(timestamps.numpy().reshape(-1))

    return (
        np.concatenate(all_probs) if all_probs else np.array([]),
        np.concatenate(all_labels) if all_labels else np.array([]),
        np.concatenate(all_ts) if all_ts else np.array([]),
    )


@torch.no_grad()
def infer_h(model, test_seqs: list, config, device: torch.device,
            norm_params: dict = None):
    """
    H 组（Time2Vec Transformer）推理。
    与 train_baselines.py 保持一致：H 组使用 SyncSensorDataset，
    输入 22 维同步特征，并把 sync_timestamps 传入 Time2Vec。
    返回：(probs, labels, timestamps) 均为 np.ndarray
    """
    from torch.cuda.amp import autocast

    ds = SyncSensorDataset(
        test_seqs, config.window_size, config.window_stride,
        group='H', norm_params=norm_params,
    )
    if len(ds) == 0:
        return np.array([]), np.array([]), np.array([])

    loader = _make_loader(ds, config)
    all_probs, all_labels, all_ts = [], [], []

    for feat, mask, labels, timestamps in loader:
        feat = feat.to(device, non_blocking=True)
        timestamps_dev = timestamps.to(device, non_blocking=True)
        with autocast(enabled=(device.type == 'cuda')):
            probs = model(feat, timestamps_dev).squeeze(-1)
        all_probs.append(probs.cpu().float().numpy().reshape(-1))
        all_labels.append(labels.numpy().reshape(-1))
        all_ts.append(timestamps.numpy().reshape(-1))

    return (
        np.concatenate(all_probs) if all_probs else np.array([]),
        np.concatenate(all_labels) if all_labels else np.array([]),
        np.concatenate(all_ts) if all_ts else np.array([]),
    )


# ─── 主实验评估 ────────────────────────────────────────────────────────────────

def evaluate_all_groups(sequences, fold_splits, config, device, folds=None, dataset="alfa"):
    """
    性能修复（v2）：
    · 每组每折只加载模型一次：主推理完成后不 del model，直接复用于按序列细分 F1，
      消除原先的二次磁盘 IO + GPU 显存来回申请。
      SEAD 5折×7组=35次加载（原版70次）。
    · compute_f1 只调用一次：结果同时用于打印与存储，消除重复计算。
    · DataLoader 使用 num_workers（via _make_loader），GPU 不再等待 CPU。
    """
    all_results = {g: [] for g in ['A', 'B', 'C', 'D', 'E', 'G', 'H', 'F']}
    folds_to_eval = folds if folds is not None else list(range(len(fold_splits)))

    for fold_k in tqdm(folds_to_eval, desc="评估折"):
        train_idx, test_idx = fold_splits[fold_k]
        train_seqs = [sequences[i] for i in train_idx]
        test_seqs = [sequences[i] for i in test_idx]
        norm_ref = compute_normalization(train_seqs)

        for group in tqdm(['A', 'B', 'C', 'D', 'E', 'G', 'H'], desc=f"  折{fold_k} 各组推理", leave=False):
            _t_grp = datetime.now()
            model, saved_norm = load_best_model(group, fold_k, device, config, dataset)
            if model is None:
                print(f"  ⚠ 组 {group} 折 {fold_k}：最优模型未找到，跳过")
                continue
            np_p = saved_norm if saved_norm else norm_ref
            threshold = float(getattr(model, 'eval_threshold', getattr(config, 'fault_threshold', 0.5)))
            params_k = round(sum(p.numel() for p in model.parameters()) / 1000, 1)
            print(f"  [{group}] 推理中...", end=' ', flush=True)

            probs, labels, ts = _dispatch_infer(model, test_seqs, group,
                                                 config, device, np_p)

            if len(probs) == 0:
                del model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                continue

            # ── compute_f1 只调用一次，打印与存储共用 ─────────────────────────
            f1d = compute_f1(labels, probs, threshold)
            far = compute_far(labels, probs, threshold)
            lat = compute_detection_latency_ms(labels, probs, ts, threshold)
            auc = compute_auc(labels, probs)
            print(f"F1={f1d['f1']:.4f} ({(datetime.now()-_t_grp).seconds}s)", flush=True)

            # ── 按故障类型细分 F1（复用已加载的 model，不再二次加载）────────────
            fault_f1 = {}
            _t0 = datetime.now()
            print(f"    [{group}] 按序列细分 F1（{len(test_seqs)} 条）...", end=' ', flush=True)
            for seq in tqdm(test_seqs, desc=f"      {group} seq-F1", leave=False):
                sp, sl, _ = _dispatch_infer(model, [seq], group, config, device, np_p)
                if len(sp) > 0:
                    fault_f1.setdefault(seq.fault_type, []).append(
                        compute_f1(sl, sp, threshold)['f1'])
            print(f"完成 ({(datetime.now()-_t0).seconds}s)", flush=True)

            # ── 全部用完后统一释放 ─────────────────────────────────────────────
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

            all_results[group].append({
                'fold_k': fold_k, 'f1': f1d['f1'],
                'precision': f1d['precision'], 'recall': f1d['recall'],
                'far': far, 'latency_ms': lat, 'auc': auc,
                'params_k': params_k, 'threshold': threshold,
                'probs': probs, 'labels': labels, 'timestamps': ts,
                'fault_f1': fault_f1,
            })

        # EKF（F 组）
        _ekf_dir = MODELS_EKF_SEAD if dataset == 'uav_sead' else MODELS_EKF
        ekf_files = sorted(_ekf_dir.glob(
            f"ekf_params_{config.dataset}_fold{fold_k}_*.pkl"))
        if ekf_files:
            with open(ekf_files[-1], 'rb') as fp:
                ep = pickle.load(fp)
            sigma = getattr(config, 'ekf_sigma', 3.0)
            ap, al, at = [], [], []
            for seq in test_seqs:
                r = run_ekf_on_sequence(seq, ep['Q'], ep['R'], sigma)
                if r is not None:
                    ap.append(r['probs']);
                    al.append(r['labels']);
                    at.append(r['timestamps'])
            if ap:
                p = np.concatenate(ap);
                l = np.concatenate(al);
                t = np.concatenate(at)
                f1d = compute_f1(l, p, 0.5)
                all_results['F'].append({
                    'fold_k': fold_k, 'f1': f1d['f1'],
                    'precision': f1d['precision'], 'recall': f1d['recall'],
                    'far': compute_far(l, p, 0.5),
                    'latency_ms': compute_detection_latency_ms(l, p, t, 0.5),
                    'auc': 0.5, 'params_k': 0, 'threshold': 0.5,
                    'probs': p, 'labels': l, 'timestamps': t, 'fault_f1': {},
                })
    return all_results


# ─── Excel 输出 ────────────────────────────────────────────────────────────────

def write_main_results_excel(all_results, sequences, config):
    """
    主实验结果 Excel，包含：
    Main_Results  : 各组汇总（Bootstrap 95% CI 替代 Wilcoxon p 值）
    Per_Fold_Details : 每折原始值（5 个 F1 直观展示差异）
    Per_FaultType_F1 : 按故障类型细分
    Ablation       : 消融实验（A/B/C/D）
    Bootstrap_CI   : 各组 Bootstrap 置信区间对照表
    """
    from openpyxl.styles import PatternFill
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    grp_order = ['A', 'B', 'C', 'D', 'E', 'G', 'H', 'F']
    blue_fill = PatternFill(start_color="ADD8E6", end_color="ADD8E6", fill_type="solid")
    gold_fill = PatternFill(start_color="FFD700", end_color="FFD700", fill_type="solid")

    # ── Sheet 1：主结果汇总 ──────────────────────────────────────────────────
    ws = wb.create_sheet("Main_Results")
    ws.append([
        'Model', 'Params(K)', 'Precision', 'Recall',
        'F1_Mean', 'F1_Std', 'F1_PerFold',
        'F1_CI95_Low', 'F1_CI95_High',
        'FAR_pct', 'FAR_Std',
        'Detection_Latency_ms', 'Latency_Std',
        'AUC',
        'Note',
    ])

    for grp in grp_order:
        res = all_results.get(grp, [])
        if not res:
            continue
        f1s      = [r['f1'] for r in res]
        precs    = [r['precision'] for r in res]
        recs     = [r['recall'] for r in res]
        fars     = [r['far'] for r in res]
        lats     = [r['latency_ms'] for r in res]
        aucs     = [r['auc'] for r in res]
        pk       = res[0].get('params_k', 0)

        # Bootstrap CI：池化全部折的预测数据
        all_probs_pooled  = np.concatenate([r['probs']  for r in res if len(r.get('probs', [])) > 0])
        all_labels_pooled = np.concatenate([r['labels'] for r in res if len(r.get('labels', [])) > 0])
        if len(all_probs_pooled) > 0 and len(np.unique(all_labels_pooled)) >= 2:
            ci = bootstrap_ci(all_labels_pooled, all_probs_pooled,
                              threshold=config.fault_threshold)
            ci_low  = round(ci['f1_ci_low'],  4)
            ci_high = round(ci['f1_ci_high'], 4)
        else:
            ci_low = ci_high = round(np.mean(f1s), 4)

        per_fold_str = '/'.join(f'{v:.4f}' for v in f1s)

        # 说明列
        note = ''
        if grp == 'F':
            note = 'Reference baseline (physics model, 4D input only)'
        elif grp == 'D':
            note = 'Che et al. 2018 AAAI - irregular sampling baseline'
        elif grp == 'H':
            note = 'Time2Vec PE, async event stream (same format as LNN)'

        ws.append([
            GROUP_NAMES.get(grp, grp), pk,
            round(np.mean(precs), 4), round(np.mean(recs), 4),
            round(np.mean(f1s), 4), round(np.std(f1s), 4),
            per_fold_str, ci_low, ci_high,
            round(np.mean(fars), 4), round(np.std(fars), 4),
            round(np.mean(lats), 2), round(np.std(lats), 2),
            round(np.mean(aucs), 4),
            note,
        ])

    # 高亮 LNN-Raw 行（蓝色）和 EKF 行（标注为参照）
    for row in ws.iter_rows(min_row=2):
        if row[0].value == 'LNN-Raw':
            for cell in row:
                cell.fill = blue_fill
        elif row[0].value == 'EKF':
            row[14].fill = gold_fill  # Note 列金色提示

    # ── Sheet 2：每折原始值（透明展示，让审稿人自行判断） ────────────────────
    ws2 = wb.create_sheet("Per_Fold_Details")
    ws2.append(['Model', 'Fold', 'F1', 'Precision', 'Recall', 'FAR_pct',
                'Latency_ms', 'AUC', 'Params_K'])
    for grp in grp_order:
        for r in all_results.get(grp, []):
            ws2.append([
                GROUP_NAMES.get(grp, grp), r['fold_k'],
                round(r['f1'], 4), round(r['precision'], 4), round(r['recall'], 4),
                round(r['far'], 4), round(r['latency_ms'], 2), round(r['auc'], 4),
                r.get('params_k', 0),
            ])

    # ── Sheet 3：按故障类型细分 ──────────────────────────────────────────────
    ws3 = wb.create_sheet("Per_FaultType_F1")
    ws3.append(['Model', 'fault_type', 'F1_mean', 'F1_std', 'N_sequences', 'Note'])
    ft_order = ['engine_failure', 'no_failure', 'aileron_failure',
                'rudder_failure', 'elevator_failure', 'compound_failure']
    low_sample = {'elevator_failure', 'compound_failure'}
    for grp in grp_order:
        for ft in ft_order:
            sc = []
            for r in all_results.get(grp, []):
                sc.extend(r.get('fault_f1', {}).get(ft, []))
            if not sc:
                continue
            n_seq = sum(1 for s in sequences if s.fault_type == ft)
            note = 'low sample count, interpret with caution' if ft in low_sample else ''
            ws3.append([GROUP_NAMES.get(grp, grp), ft,
                        round(np.mean(sc), 4), round(np.std(sc), 4), n_seq, note])

    # ── Sheet 4：消融实验（A/B/C/D） ────────────────────────────────────────
    ws4 = wb.create_sheet("Ablation")
    ws4.append(['Model', 'F1_mean', 'F1_std', 'FAR_pct_mean', 'Latency_ms_mean',
                'F1_CI95_Low', 'F1_CI95_High'])
    for grp in ['A', 'B', 'C', 'D']:
        res = all_results.get(grp, [])
        if not res:
            continue
        f1s  = [r['f1'] for r in res]
        fars = [r['far'] for r in res]
        lats = [r['latency_ms'] for r in res]
        all_p = np.concatenate([r['probs']  for r in res if len(r.get('probs', [])) > 0])
        all_l = np.concatenate([r['labels'] for r in res if len(r.get('labels', [])) > 0])
        if len(all_p) > 0 and len(np.unique(all_l)) >= 2:
            ci = bootstrap_ci(all_l, all_p, threshold=config.fault_threshold)
            ci_low, ci_high = round(ci['f1_ci_low'], 4), round(ci['f1_ci_high'], 4)
        else:
            ci_low = ci_high = round(np.mean(f1s), 4)
        ws4.append([GROUP_NAMES.get(grp, grp),
                    round(np.mean(f1s), 4), round(np.std(f1s), 4),
                    round(np.mean(fars), 4), round(np.mean(lats), 2),
                    ci_low, ci_high])
    for row in ws4.iter_rows(min_row=2):
        if row[0].value == 'LNN-Raw':
            for cell in row:
                cell.fill = blue_fill

    # ── Sheet 5：Bootstrap CI 对照表（论文统计证据核心） ─────────────────────
    ws5 = wb.create_sheet("Bootstrap_CI")
    ws5.append([
        'Comparison', 'A_F1_mean', 'A_CI_Low', 'A_CI_High',
        'B_F1_mean', 'B_CI_Low', 'B_CI_High',
        'CI_Overlap', 'Interpretation',
    ])
    res_a = all_results.get('A', [])
    if res_a:
        a_probs  = np.concatenate([r['probs']  for r in res_a if len(r.get('probs', [])) > 0])
        a_labels = np.concatenate([r['labels'] for r in res_a if len(r.get('labels', [])) > 0])
        ci_a = bootstrap_ci(a_labels, a_probs, threshold=config.fault_threshold) \
               if len(a_probs) > 0 else {}

        for grp in ['B', 'C', 'D', 'E', 'G', 'H']:
            res_b = all_results.get(grp, [])
            if not res_b or not ci_a:
                continue
            b_probs  = np.concatenate([r['probs']  for r in res_b if len(r.get('probs', [])) > 0])
            b_labels = np.concatenate([r['labels'] for r in res_b if len(r.get('labels', [])) > 0])
            ci_b = bootstrap_ci(b_labels, b_probs, threshold=config.fault_threshold) \
                   if len(b_probs) > 0 else {}
            if not ci_b:
                continue

            overlap = not (ci_a['f1_ci_low'] > ci_b['f1_ci_high'] or
                           ci_b['f1_ci_low'] > ci_a['f1_ci_high'])
            if overlap:
                interp = 'CIs overlap (no clear separation)'
            elif ci_a['f1_ci_low'] > ci_b['f1_ci_high']:
                interp = f'CIs do NOT overlap - LNN-Raw is statistically superior to {GROUP_NAMES.get(grp, grp)}'
            else:
                interp = f'CIs do NOT overlap - {GROUP_NAMES.get(grp, grp)} is statistically superior to LNN-Raw'

            ws5.append([
                f'A vs {grp}',
                round(ci_a['f1_mean'], 4),
                round(ci_a['f1_ci_low'], 4),
                round(ci_a['f1_ci_high'], 4),
                round(ci_b['f1_mean'], 4),
                round(ci_b['f1_ci_low'], 4),
                round(ci_b['f1_ci_high'], 4),
                'Yes' if overlap else 'No',
                interp,
            ])
        ws5.append([])
        ws5.append(['Note: Bootstrap CI (n=10000 resamples, pooled across all folds). '
                    'Non-overlapping CIs provide direct evidence of superiority '
                    'without relying on fold count assumptions.'])

    out = RESULTS_TAB / f"main_results_{getattr(config, 'dataset', 'dataset')}_{TS}.xlsx"
    wb.save(out)
    print(f"  主实验 Excel 已保存：{out.name}")
    return out


# ─── 合成实验 ──────────────────────────────────────────────────────────────────

def run_synthetic_experiments(sequences, fold_splits, config, device, dataset: str = None):
    """
    合成实验一（时间戳抖动）+ 合成实验二（GPS 丢包）。
    公平性：
    - A/C 组直接使用含噪 delta_t 推理
    - B/G 组先注入 jitter 再重新插值，模拟真实流程影响

    性能修复（v2）：
    · 循环结构重组：外层 (fold, group)，内层 (扰动等级)。
      每个模型只加载一次，跨所有扰动等级复用。
      SEAD 下抖动实验：8等级×5折×6组=240次 → 5折×6组=30次（-87.5%）。
      GPS 丢包实验：4等级×5折×6组=120次 → 30次（-75%）。
    · fold_norms 在折循环外预先计算，消除原版每个 (等级×折) 重复调用
      compute_normalization 的开销（SEAD 下原为 (8+4)×5=60次冗余调用）。
    """
    syn_seed = getattr(config, 'synthetic_seed', 123)
    dataset  = dataset or getattr(config, 'dataset', 'alfa')
    default_threshold = float(getattr(config, 'fault_threshold', 0.5))
    GPS_SID   = 1

    jitter_res  = {g: {} for g in MODELS_FOR_SYNTHETIC}
    dropout_res = {g: {} for g in MODELS_FOR_SYNTHETIC}

    # ── 预计算每折的归一化参数（只算一次，两个实验共用）─────────────────────────
    fold_data = []
    for fold_k, (train_idx, test_idx) in enumerate(fold_splits):
        train_seqs = [sequences[i] for i in train_idx]
        test_seqs  = [sequences[i] for i in test_idx]
        fold_data.append({
            'train_seqs': train_seqs,
            'test_seqs':  test_seqs,
            'norm':       compute_normalization(train_seqs),
        })

    # ── 合成实验一：时间戳抖动 ────────────────────────────────────────────────
    print("\n  合成实验一：时间戳抖动")
    for fold_k, fd in enumerate(tqdm(fold_data, desc="  Fold", unit="fold")):
        test_seqs = fd['test_seqs']
        np_ref    = fd['norm']

        for grp in tqdm(MODELS_FOR_SYNTHETIC, desc=f"    折{fold_k}", leave=False, unit="grp"):
            model, saved_norm = load_best_model(grp, fold_k, device, config, dataset=dataset)
            if model is None:
                continue
            np_p = saved_norm if saved_norm else np_ref
            threshold = float(getattr(model, 'eval_threshold', default_threshold))

            # 同一个 model 跑完所有抖动等级后再释放
            for sigma_ms in JITTER_LEVELS_MS:
                test_j = add_timestamp_jitter(test_seqs, sigma_ms, seed=syn_seed)
                if grp in ('A', 'C'):
                    probs, labels, ts = infer_lnn(model, test_j, config, device,
                                                  grp == 'C', norm_params=np_p)
                elif grp == 'H':
                    probs, labels, ts = infer_h(
                        model, [rebuild_sync_from_events(s) for s in test_j],
                        config, device, norm_params=np_p)
                else:
                    probs, labels, ts = infer_sync(
                        model, [rebuild_sync_from_events(s) for s in test_j],
                        grp, config, device, norm_params=np_p)
                if len(probs) == 0:
                    continue
                f1d = compute_f1(labels, probs, threshold)
                jitter_res[grp].setdefault(sigma_ms, []).append({
                    'fold_k': fold_k, 'f1': f1d['f1'],
                    'far': compute_far(labels, probs, threshold),
                    'latency_ms': compute_detection_latency_ms(labels, probs, ts, threshold),
                    'threshold': threshold,
                })

            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    # ── 合成实验二：GPS 丢包 ──────────────────────────────────────────────────
    print("\n  合成实验二：GPS 丢包（GPS_global sensor_id=1，约 4Hz，丢包效果最明显）")
    for fold_k, fd in enumerate(tqdm(fold_data, desc="  Fold", unit="fold")):
        test_seqs = fd['test_seqs']
        np_ref    = fd['norm']

        for grp in tqdm(MODELS_FOR_SYNTHETIC, desc=f"    折{fold_k}", leave=False, unit="grp"):
            model, saved_norm = load_best_model(grp, fold_k, device, config, dataset=dataset)
            if model is None:
                continue
            np_p = saved_norm if saved_norm else np_ref
            threshold = float(getattr(model, 'eval_threshold', default_threshold))

            for dr in GPS_DROPOUT_RATES:
                test_d = add_sensor_dropout(test_seqs, GPS_SID, dr, seed=syn_seed)
                if grp in ('A', 'C'):
                    probs, labels, ts = infer_lnn(model, test_d, config, device,
                                                  grp == 'C', norm_params=np_p)
                elif grp == 'H':
                    probs, labels, ts = infer_h(
                        model, [rebuild_sync_from_events(s) for s in test_d],
                        config, device, norm_params=np_p)
                else:
                    probs, labels, ts = infer_sync(
                        model, [rebuild_sync_from_events(s) for s in test_d],
                        grp, config, device, norm_params=np_p)
                if len(probs) == 0:
                    continue
                f1d = compute_f1(labels, probs, threshold)
                dropout_res[grp].setdefault(dr, []).append({
                    'fold_k': fold_k, 'f1': f1d['f1'],
                    'far': compute_far(labels, probs, threshold),
                    'latency_ms': compute_detection_latency_ms(labels, probs, ts, threshold),
                    'threshold': threshold,
                })

            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    return {'jitter': jitter_res, 'dropout': dropout_res}


def run_faulttype_jitter_experiment(sequences, fold_splits, config, device, dataset=None):
    """
    故障类型 × 时间戳抖动 交叉实验（新叙事核心实验）。

    分析不同故障类型在不同抖动等级下的 F1 退化模式。
    只跑关键 4 组：A（LNN-Raw）、C（LNN-UniformΔt，消融）、B（LSTM 代表插值族）、
    D（GRU-D，显式缺失建模参照）——避免图表过于拥挤。

    核心假设：控制面故障（rudder/aileron）的精细时序特征在高抖动下
    比发动机故障（engine）更容易被掩盖，而 LNN-Raw（真实 Δt）在此场景
    优于均匀 Δt 基线（C 组）和插值基线（B 组）。

    性能修复（v2）：
    · 循环结构重组：外层 (fold, group)，内层 (sigma, fault_type)。
      每个模型只加载一次（5折×4组=20次，原版8等级×5折×4组=160次，减少87.5%）。
    · compute_normalization 按折预计算，消除原版每个 (sigma×fold) 的重复调用
      （原版 8×5=40次冗余 → 5次）。

    返回：
    {
      fault_type: {
        grp: {sigma_ms: [f1_fold0, ...]},
      }
    }
    """
    KEY_GROUPS = ['A', 'C', 'B', 'D']
    dataset  = dataset or getattr(config, 'dataset', 'alfa')
    syn_seed = getattr(config, 'synthetic_seed', 123)
    default_threshold = float(getattr(config, 'fault_threshold', 0.5))

    # 收集所有故障类型（只看第 0 折的测试集，代表性足够）
    test_seqs_fold0 = [sequences[i] for i in fold_splits[0][1]]
    fault_types = sorted(set(
        s.fault_type for s in test_seqs_fold0
        if getattr(s, 'fault_type', None) and s.fault_type != 'no_failure'
    ))

    results = {ft: {g: {} for g in KEY_GROUPS} for ft in fault_types}

    # ── 预计算每折的归一化参数 ───────────────────────────────────────────────
    fold_data = []
    for fold_k, (train_idx, test_idx) in enumerate(fold_splits):
        fold_data.append({
            'test_seqs': [sequences[i] for i in test_idx],
            'norm':      compute_normalization([sequences[i] for i in train_idx]),
        })

    print(f"\n  故障类型×抖动实验（{len(fault_types)} 种故障 × {len(JITTER_LEVELS_MS)} 级抖动）")
    for fold_k, fd in enumerate(tqdm(fold_data, desc="  Fold", unit="fold")):
        test_seqs = fd['test_seqs']
        np_ref    = fd['norm']

        for grp in tqdm(KEY_GROUPS, desc=f"    折{fold_k}", leave=False, unit="grp"):
            model, saved_norm = load_best_model(grp, fold_k, device, config, dataset=dataset)
            if model is None:
                continue
            np_p = saved_norm if saved_norm else np_ref
            threshold = float(getattr(model, 'eval_threshold', default_threshold))

            # 同一个 model 跑完所有 (sigma × fault_type) 组合后再释放
            for sigma_ms in JITTER_LEVELS_MS:
                for ft in fault_types:
                    ft_seqs = [s for s in test_seqs
                               if getattr(s, 'fault_type', None) == ft]
                    if not ft_seqs:
                        continue
                    ft_jitter = add_timestamp_jitter(ft_seqs, sigma_ms, seed=syn_seed)
                    probs, labels, _ = _dispatch_infer(
                        model, ft_jitter if grp in ('A', 'C', 'H') else
                        [rebuild_sync_from_events(s) for s in ft_jitter],
                        grp, config, device, np_p)
                    if len(probs) == 0:
                        continue
                    f1 = compute_f1(labels, probs, threshold)['f1']
                    results[ft][grp].setdefault(sigma_ms, []).append(f1)

            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    return results


def write_synthetic_excel(synthetic_results):
    """
    合成实验结果 Excel：
    Jitter    : 时间戳抖动实验各方法 F1
    GPS_Dropout: GPS 丢包实验各方法 F1
    Friedman_Jitter   : 双因素 Friedman 检验（时间戳抖动）
    Friedman_Dropout  : 双因素 Friedman 检验（GPS 丢包）
    """
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    ws_j = wb.create_sheet("Jitter")
    ws_j.append(['Sigma_ms', 'Model', 'F1_mean', 'F1_std', 'FAR_pct', 'Latency_ms'])
    for sigma in JITTER_LEVELS_MS:
        for grp in MODELS_FOR_SYNTHETIC:
            data = synthetic_results['jitter'].get(grp, {}).get(sigma, [])
            if not data:
                continue
            f1s = [d['f1'] for d in data]
            ws_j.append([sigma, GROUP_NAMES.get(grp, grp),
                         round(np.mean(f1s), 4), round(np.std(f1s), 4),
                         round(np.mean([d['far'] for d in data]), 4),
                         round(np.mean([d['latency_ms'] for d in data]), 2)])

    ws_d = wb.create_sheet("GPS_Dropout")
    ws_d.append(['Dropout_rate', 'Model', 'F1_mean', 'F1_std', 'FAR_pct', 'Latency_ms'])
    for dr in GPS_DROPOUT_RATES:
        for grp in MODELS_FOR_SYNTHETIC:
            data = synthetic_results['dropout'].get(grp, {}).get(dr, [])
            if not data:
                continue
            f1s = [d['f1'] for d in data]
            ws_d.append([dr, GROUP_NAMES.get(grp, grp),
                         round(np.mean(f1s), 4), round(np.std(f1s), 4),
                         round(np.mean([d['far'] for d in data]), 4),
                         round(np.mean([d['latency_ms'] for d in data]), 2)])

    # ── Friedman 检验：时间戳抖动 ─────────────────────────────────────────
    ws_fj = wb.create_sheet("Friedman_Jitter")
    jitter_scores = {grp: synthetic_results['jitter'].get(grp, {})
                     for grp in MODELS_FOR_SYNTHETIC}
    fj = friedman_test(jitter_scores, metric_key='f1')
    ws_fj.append(['Friedman Test: F1 across methods x jitter levels'])
    ws_fj.append(['Statistic', 'P_Value', 'Significant(p<0.05)', 'Note'])
    ws_fj.append([round(fj['statistic'], 4), round(fj['p_value'], 4),
                  'Yes' if fj['significant'] else 'No', fj['note']])
    ws_fj.append([])
    ws_fj.append(['Matrix (rows=jitter levels, cols=groups)'])
    ws_fj.append(['Sigma_ms'] + [GROUP_NAMES.get(g, g) for g in fj['groups']])
    for i, level in enumerate(fj['levels']):
        if i < len(fj['matrix']):
            ws_fj.append([level] + [round(v, 4) for v in fj['matrix'][i]])

    # ── Friedman 检验：GPS 丢包 ────────────────────────────────────────────
    ws_fd = wb.create_sheet("Friedman_Dropout")
    dropout_scores = {grp: synthetic_results['dropout'].get(grp, {})
                      for grp in MODELS_FOR_SYNTHETIC}
    fd = friedman_test(dropout_scores, metric_key='f1')
    ws_fd.append(['Friedman Test: F1 across methods x GPS dropout rates'])
    ws_fd.append(['Statistic', 'P_Value', 'Significant(p<0.05)', 'Note'])
    ws_fd.append([round(fd['statistic'], 4), round(fd['p_value'], 4),
                  'Yes' if fd['significant'] else 'No', fd['note']])
    ws_fd.append([])
    ws_fd.append(['Matrix (rows=dropout rates, cols=groups)'])
    ws_fd.append(['Dropout_rate'] + [GROUP_NAMES.get(g, g) for g in fd['groups']])
    for i, level in enumerate(fd['levels']):
        if i < len(fd['matrix']):
            ws_fd.append([level] + [round(v, 4) for v in fd['matrix'][i]])

    out = RESULTS_TAB / f"synthetic_experiments_{TS}.xlsx"
    wb.save(out)
    print(f"  合成实验 Excel 已保存：{out.name}")
    return out


def write_faulttype_jitter_excel(ft_jitter_results):
    """故障类型×抖动交叉实验结果写入 Excel。"""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "FaultType_Jitter"
    ws.append(['FaultType', 'Model', 'Sigma_ms', 'F1_mean', 'F1_std', 'N_folds'])
    for ft, grp_data in ft_jitter_results.items():
        for grp, sigma_data in grp_data.items():
            for sigma, f1_list in sorted(sigma_data.items()):
                ws.append([ft, GROUP_NAMES.get(grp, grp), sigma,
                            round(float(np.mean(f1_list)), 4),
                            round(float(np.std(f1_list)), 4),
                            len(f1_list)])
    out = RESULTS_TAB / f"faulttype_jitter_{TS}.xlsx"
    wb.save(out)
    print(f"  故障类型×抖动 Excel 已保存：{out.name}")
    return out


def plot_fig_fault_jitter(ft_jitter_results, fig_dir, raw_data):
    """
    图：故障类型 × 时间戳抖动交叉分析。

    每个子图对应一种故障类型，x 轴为抖动 σ，y 轴为 F1，
    高亮 A（LNN-Raw）与 C（LNN-UniformΔt）的退化差距，
    直观验证"真实 Δt 在控制面故障+高抖动下具有独特优势"的核心主张。
    """
    fault_types = [ft for ft in ft_jitter_results if ft != 'no_failure']
    if not fault_types:
        return
    KEY_GROUPS = ['A', 'C', 'B', 'D']
    styles = {'A': ('-',  'o', 2.0), 'C': ('--', '^', 1.5),
              'B': ('-.', 's', 1.5), 'D': (':', 'D', 1.5)}

    ncols = min(3, len(fault_types))
    nrows = (len(fault_types) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for ax_idx, ft in enumerate(fault_types):
        ax = axes[ax_idx // ncols][ax_idx % ncols]
        for grp in KEY_GROUPS:
            sigma_data = ft_jitter_results[ft].get(grp, {})
            if not sigma_data:
                continue
            sigmas = sorted(sigma_data.keys())
            means  = [np.mean(sigma_data[s]) for s in sigmas]
            ls, mk, lw = styles.get(grp, ('-', 'o', 1.2))
            lbl = GROUP_NAMES.get(grp, grp)
            # A 组加粗高亮
            ax.plot(sigmas, means, linestyle=ls, marker=mk,
                    color=COLORS.get(grp, '#999'), linewidth=lw * (1.5 if grp == 'A' else 1.0),
                    label=lbl, markersize=5)

        ft_label = ft.replace('_', ' ').title()
        ax.set_title(ft_label, fontsize=11)
        ax.set_xlabel('Jitter σ (ms)')
        ax.set_ylabel('F1-Score')
        remove_top_right_spines(ax)
        if ax_idx == 0:
            ax.legend(fontsize=8, loc='lower left')

    # 隐藏多余子图
    for i in range(len(fault_types), nrows * ncols):
        axes[i // ncols][i % ncols].set_visible(False)

    fig.suptitle('F1 Degradation by Fault Type under Timestamp Jitter', fontsize=13, y=1.02)
    plt.tight_layout()
    save_figure(fig, "fig_fault_jitter", fig_dir)

    # 写入 raw_data
    raw_data['fault_jitter'] = {
        ft: {grp: {s: float(np.mean(v)) for s, v in sigma_data.items()}
             for grp, sigma_data in ft_jitter_results[ft].items()}
        for ft in fault_types
    }


# ─── 7 张论文图 ────────────────────────────────────────────────────────────────

def plot_fig1_sensor_misalignment(sequences, fig_dir, raw_data):
    """图 1：传感器时序错位动机图"""
    demo_seq = next((s for s in sequences if s.fault_type != 'no_failure'), sequences[0])
    # 兼容列式 numpy（UAV-SEAD）和 dict 列表（ALFA）两种格式
    events = list(demo_seq.iter_events())
    sensor_colors = {0: '#2ca02c', 1: '#1f77b4', 3: '#ff7f0e', 4: '#9467bd'}
    sensor_labels = {0: 'IMU (~100Hz)', 1: 'GPS_global (~4Hz)',
                     3: 'Airspeed (~22Hz)', 4: 'Roll (~22Hz)'}
    t0 = events[0]['timestamp']
    t_end = t0 + 0.5

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4))
    yticks, ylabels = [], []
    for y_pos, (sid, color) in enumerate(sensor_colors.items()):
        ts_list = [e['timestamp'] - t0 for e in events
                   if e['sensor_id'] == sid and t0 <= e['timestamp'] <= t_end]
        ax1.vlines(ts_list, y_pos - 0.4, y_pos + 0.4, color=color, linewidth=0.8)
        yticks.append(y_pos);
        ylabels.append(sensor_labels[sid])
    ax1.set_yticks(yticks);
    ax1.set_yticklabels(ylabels, fontsize=8)
    ax1.set_xlim(0, 0.5);
    ax1.set_xlabel("Time (s)")
    ax1.set_title("Temporal Misalignment of Multi-Rate UAV Sensors (ALFA Dataset)")
    remove_top_right_spines(ax1)

    gps_evs = [(e['timestamp'] - t0, e['features'][2])
               for e in events if e['sensor_id'] == 1 and t0 <= e['timestamp'] <= t_end + 2.0]
    if gps_evs:
        gts, galts = zip(*gps_evs)
        gts, galts = np.array(gts), np.array(galts)
        t_fine = np.linspace(0, min(float(gts.max()), 0.5), 200)
        alt_i = np.interp(t_fine, gts, galts)
        for i in range(len(gts) - 1):
            ax2.axvspan(gts[i], gts[i + 1], alpha=0.1, color='grey',
                        label='Interpolated Region' if i == 0 else '')
        ax2.plot(t_fine, alt_i, 'k--', linewidth=1.0, label='Interpolated')
        ax2.scatter(gts, galts, c='#1f77b4', s=30, zorder=5, label='Raw Sample')
        ax2.set_xlabel("Time (s)");
        ax2.set_ylabel("GPS Altitude (m)")
        ax2.legend(fontsize=8);
        remove_top_right_spines(ax2)

    plt.tight_layout()
    save_figure(fig, "fig1_sensor_misalignment", fig_dir)
    plt.close(fig)
    raw_data['Figure_1'] = {'sensors': list(sensor_labels.values())}


def plot_fig2_roc_curves(all_results, fig_dir, raw_data):
    """图 2：8 组 ROC 曲线（5 折均值 + 折间方差阴影）"""
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=0.8)
    fig2_data = {}
    for grp in ['A', 'B', 'C', 'D', 'E', 'G', 'H', 'F']:
        res = all_results.get(grp, [])
        if not res: continue
        base_fpr = np.linspace(0, 1, 100)
        all_tprs = [];
        aucs = []
        for r in res:
            if len(r['probs']) < 2: continue
            try:
                fpr, tpr, _ = roc_curve(r['labels'], r['probs'])
                all_tprs.append(np.interp(base_fpr, fpr, tpr));
                aucs.append(r['auc'])
            except Exception:
                pass
        if not all_tprs: continue
        mean_tpr = np.mean(all_tprs, axis=0);
        std_tpr = np.std(all_tprs, axis=0)
        ma = np.mean(aucs);
        sa = np.std(aucs)
        label = f"{GROUP_NAMES[grp]} (AUC={ma:.4f}±{sa:.3f})"
        ax.plot(base_fpr, mean_tpr, color=COLORS[grp], label=label)
        ax.fill_between(base_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr,
                        color=COLORS[grp], alpha=0.15)
        fig2_data[grp] = {'fpr': base_fpr.tolist(), 'tpr': mean_tpr.tolist(), 'auc': ma}
    ax.set_xlabel("False Positive Rate");
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc='lower right', fontsize=7);
    remove_top_right_spines(ax)
    plt.tight_layout();
    save_figure(fig, "fig2_roc_curves", fig_dir);
    plt.close(fig)
    raw_data['Figure_2'] = fig2_data


def plot_fig3_fault_timeline(all_results, sequences, config, device, fig_dir, raw_data, dataset: str = None):
    """
    图 3：故障检测时间线（选延迟差最大的引擎故障序列）。
    注：此图为定性展示，主表格报告所有序列的 5 折平均结果。
    """
    dataset = dataset or getattr(config, 'dataset', 'alfa')
    engine_seqs = [s for s in sequences if s.fault_type == 'engine_failure']
    if not engine_seqs: print("  图 3：无引擎故障序列，跳过"); return

    # 取中间序列作为代表性展示（延迟差最大序列需完整推理才能确定，此处用代表性序列）
    demo_seq = engine_seqs[len(engine_seqs) // 2]
    model_a, norm_a = load_best_model('A', 0, device, config, dataset=dataset)
    model_b, norm_b = load_best_model('B', 0, device, config, dataset=dataset)
    if model_a is None or model_b is None:
        print("  图 3：模型未找到，跳过");
        return

    np_p = norm_a or compute_normalization([demo_seq])
    seq_n = apply_normalization([demo_seq], np_p)[0]
    probs_a, _, _ = infer_lnn(model_a, [seq_n], config, device, False)
    probs_b, _, _ = infer_sync(model_b, [seq_n], 'B', config, device)
    del model_a, model_b
    if device.type == 'cuda': torch.cuda.empty_cache()

    ts = demo_seq.sync_timestamps;
    t0 = ts[0];
    ts_rel = ts - t0
    # sync_data 特征槽位：0-5=IMU, 6-11=local_position(x/y/z/vx/vy/vz), 12=baro_alt, 15-18=actuator
    # [:, 9] = vx（前向速度，m/s），比 [:, 15]（执行机构 PWM ~1500）更有物理意义
    fwd_vel = demo_seq.sync_data[:, 9]
    accel_z = demo_seq.sync_data[:, 5]
    fault_rel = demo_seq.fault_time_sec - t0;
    T = len(ts_rel)

    pa = np.interp(np.arange(T), np.linspace(0, T - 1, len(probs_a)), probs_a) if len(
        probs_a) > 0 else np.zeros(T)
    pb = np.interp(np.arange(T), np.linspace(0, T - 1, len(probs_b)), probs_b) if len(
        probs_b) > 0 else np.zeros(T)

    fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(ts_rel, fwd_vel, color='#1f77b4', linewidth=1.0)
    axes[0].set_ylabel("Fwd Velocity (m/s)")
    axes[1].plot(ts_rel, accel_z, color='#ff7f0e', linewidth=1.0)
    axes[1].set_ylabel("Vert. Accel. (m/s²)")

    for i, (p_arr, clr, lbl) in enumerate([(pa, COLORS['A'], 'LNN-Raw'), (pb, COLORS['B'], 'LSTM+Interp')]):
        ax = axes[i + 2]
        ax.plot(ts_rel, p_arr, color=clr, linewidth=1.0, label=lbl)
        ax.axhline(0.5, color='red', linestyle='--', linewidth=0.8, alpha=0.7)
        ax.axvline(fault_rel, color='red', linestyle='--', alpha=0.7, label='Ground Truth Fault Onset')
        ax.set_ylim(-0.05, 1.05);
        ax.set_ylabel("Fault Prob.");
        ax.legend(fontsize=7, loc='upper left')
        detect = np.where(p_arr >= 0.5)[0]
        if len(detect) > 0 and ts_rel[detect[0]] > fault_rel - 0.1:
            dt_ms = max(0, (ts_rel[detect[0]] - fault_rel) * 1000)
            ax.annotate(f'Detect (+{dt_ms:.0f}ms)',
                        xy=(ts_rel[detect[0]], 0.5), xytext=(ts_rel[detect[0]] + 0.5, 0.7),
                        arrowprops=dict(arrowstyle='->', color=clr), fontsize=8, color=clr)

    for ax in axes: remove_top_right_spines(ax)
    axes[3].set_xlabel("Time (s)")
    fig.suptitle("Fault Detection Timeline: Engine Failure Scenario", fontsize=11)
    plt.tight_layout();
    save_figure(fig, "fig3_fault_timeline", fig_dir);
    plt.close(fig)


def plot_fig4_ablation(all_results, config, fig_dir, raw_data):
    """图 4：消融实验柱状图（A/B/C/D，3 子图：F1/FAR/Latency）
    误差棒为 5 折标准差；Bootstrap CI 在 Excel Bootstrap_CI Sheet 中报告。
    """
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    ablation_groups = ['A', 'B', 'C', 'D']
    x = np.arange(len(ablation_groups))
    width = 0.6

    # 检测跨域退化：若所有组 F1 均接近 0，显示警告文字而非无意义的极小量级柱图
    all_f1s = [np.mean([r['f1'] for r in all_results.get(g, [{'f1': 0}])]) for g in ablation_groups]
    cross_domain_failure = all(v < 0.01 for v in all_f1s)

    for col, (metric_key, ylabel) in enumerate([('f1', 'F1-Score'),
                                                ('far', 'FAR (%)'),
                                                ('latency_ms', 'Detection Latency (ms)')]):
        ax = axes[col]
        if cross_domain_failure and metric_key == 'latency_ms':
            ax.text(0.5, 0.5, 'N/A\n(cross-domain:\nno fault detected)',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=9, color='gray', style='italic')
            ax.set_xticks(x)
            ax.set_xticklabels([GROUP_NAMES[g] for g in ablation_groups], rotation=15, fontsize=8)
            ax.set_ylabel(ylabel)
            remove_top_right_spines(ax)
            continue
        for i, grp in enumerate(ablation_groups):
            res = all_results.get(grp, [])
            if not res:
                continue
            vals = [r[metric_key] for r in res]
            mean_val = np.mean(vals)
            # 对延迟指标过滤掉异常大/负值（跨域未检出时的惩罚延迟）
            if metric_key == 'latency_ms':
                vals = [v for v in vals if 0 <= v < 1e6]
                mean_val = np.mean(vals) if vals else 0.0
            ax.bar(i, mean_val, width, color=COLORS[grp],
                   yerr=np.std(vals) if len(vals) > 1 else 0,
                   capsize=4, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([GROUP_NAMES[g] for g in ablation_groups], rotation=15, fontsize=8)
        ax.set_ylabel(ylabel)
        remove_top_right_spines(ax)
    axes[0].set_title("Ablation Study: Effect of Continuous-Time Modeling")
    fig.text(0.5, -0.02,
             "Group A vs. C isolates the benefit of continuous-time modeling from model capacity.",
             ha='center', fontsize=9, color='gray')
    plt.tight_layout()
    save_figure(fig, "fig4_ablation", fig_dir)
    plt.close(fig)


def plot_fig5_convergence(fig_dir, raw_data):
    """图 5：从 Excel 日志读取第 0 折的 Val_F1 vs Epoch 曲线"""
    from config_paths import RESULTS_LOG
    log_files = (list(RESULTS_LOG.glob("lnn_training_log_*.xlsx")) +
                 list(RESULTS_LOG.glob("baselines_training_log_*.xlsx")) +
                 list(RESULTS_LOG.glob("pre_lnn_training_log_*.xlsx")) +
                 list(RESULTS_LOG.glob("pre_baselines_training_log_*.xlsx")))
    fig, ax = plt.subplots(figsize=(7, 4));
    plotted = set()
    for log_f in log_files:
        try:
            wb = openpyxl.load_workbook(log_f, read_only=True, data_only=True)
            for sn in wb.sheetnames:
                if 'Fold_0' not in sn: continue
                grp = sn.split('_')[1]
                if grp not in COLORS or grp in plotted: continue
                ws = wb[sn];
                rows = list(ws.iter_rows(values_only=True))
                if len(rows) < 2: continue
                hdr = rows[0]
                if 'Epoch' not in hdr or 'Val_F1' not in hdr: continue
                ce = hdr.index('Epoch');
                cf = hdr.index('Val_F1')
                epochs = [r[ce] for r in rows[1:] if r[ce] is not None]
                f1s = [r[cf] for r in rows[1:] if r[cf] is not None]
                if not epochs: continue
                ls = '-' if grp in ('A', 'C') else '--'
                ax.plot(epochs[:len(f1s)], f1s, color=COLORS[grp], linestyle=ls,
                        label=GROUP_NAMES.get(grp, grp), linewidth=1.2)
                if f1s:
                    ax.text(epochs[min(len(f1s) - 1, len(epochs) - 1)], f1s[-1],
                            f' {f1s[-1]:.3f}', fontsize=7, color=COLORS[grp], va='center')
                plotted.add(grp)
            wb.close()
        except Exception as e:
            print(f"  ⚠ 读取日志 {log_f.name} 失败：{e}")
    ax.set_xlabel("Epoch");
    ax.set_ylabel("Validation F1-Score")
    ax.set_title("Validation F1-Score Convergence (Fold 0)")
    ax.legend(fontsize=8);
    remove_top_right_spines(ax)
    plt.tight_layout();
    save_figure(fig, "fig5_convergence", fig_dir);
    plt.close(fig)


def plot_fig6_jitter_robustness(synthetic_results, fig_dir, raw_data):
    """图 6：时间戳抖动鲁棒性（合成实验一）—— 论文最重要的图"""
    jres = synthetic_results['jitter']
    fig, ax = plt.subplots(figsize=(8, 4))
    line_styles = {'A': '-', 'B': '--', 'C': '-.',  'D': ':', 'G': '--', 'H': ':'}
    markers     = {'A': 'o', 'B': 's', 'C': '^',   'D': 'D', 'G': 'v', 'H': 'P'}
    fig6_data = {}
    for grp in MODELS_FOR_SYNTHETIC:
        means = []
        stds  = []
        for sigma in JITTER_LEVELS_MS:
            data = jres.get(grp, {}).get(sigma, [])
            f1s = [d['f1'] for d in data]
            means.append(np.mean(f1s) if f1s else np.nan)
            stds.append(np.std(f1s) if f1s else 0.0)
        ax.errorbar(JITTER_LEVELS_MS, means, yerr=stds,
                    color=COLORS.get(grp, '#888888'),
                    linestyle=line_styles.get(grp, '-'),
                    marker=markers.get(grp, 'o'),
                    markersize=5, capsize=4,
                    label=GROUP_NAMES.get(grp, grp), linewidth=1.5)
        fig6_data[grp] = {'sigma_ms': JITTER_LEVELS_MS, 'f1_mean': means, 'f1_std': stds}
    ax.set_xlabel("Timestamp Jitter \u03c3 (ms)")
    ax.set_ylabel("F1-Score (5-Fold Mean)")
    ax.set_title("Robustness to Timestamp Jitter")
    ax.legend(fontsize=8, ncol=2)
    remove_top_right_spines(ax)
    plt.tight_layout()
    save_figure(fig, "fig6_jitter_robustness", fig_dir)
    plt.close(fig)
    raw_data['Figure_6'] = fig6_data


def plot_fig7_gps_dropout(synthetic_results, fig_dir, raw_data):
    """图 7：GPS 丢包鲁棒性（合成实验二）"""
    dres = synthetic_results['dropout']
    fig, ax = plt.subplots(figsize=(8, 4))
    line_styles = {'A': '-', 'B': '--', 'C': '-.',  'D': ':', 'G': '--', 'H': ':'}
    markers     = {'A': 'o', 'B': 's', 'C': '^',   'D': 'D', 'G': 'v', 'H': 'P'}
    dropout_pct = [r * 100 for r in GPS_DROPOUT_RATES]
    fig7_data = {}
    for grp in MODELS_FOR_SYNTHETIC:
        means = []
        stds  = []
        for dr in GPS_DROPOUT_RATES:
            data = dres.get(grp, {}).get(dr, [])
            f1s = [d['f1'] for d in data]
            means.append(np.mean(f1s) if f1s else np.nan)
            stds.append(np.std(f1s) if f1s else 0.0)
        ax.errorbar(dropout_pct, means, yerr=stds,
                    color=COLORS.get(grp, '#888888'),
                    linestyle=line_styles.get(grp, '-'),
                    marker=markers.get(grp, 'o'),
                    markersize=5, capsize=4,
                    label=GROUP_NAMES.get(grp, grp), linewidth=1.5)
        fig7_data[grp] = {'dropout_pct': dropout_pct, 'f1_mean': means, 'f1_std': stds}
    ax.set_xlabel("GPS Dropout Rate (%)")
    ax.set_ylabel("F1-Score (5-Fold Mean)")
    ax.set_title("Robustness to GPS Packet Dropout")
    ax.legend(fontsize=8, ncol=2)
    remove_top_right_spines(ax)
    plt.tight_layout()
    save_figure(fig, "fig7_gps_dropout", fig_dir)
    plt.close(fig)
    raw_data['Figure_7'] = fig7_data


def write_figure_raw_data_excel(raw_data):
    """各图原始数据 → Excel，每图一个 Sheet，保留 float64 精度"""
    wb = openpyxl.Workbook();
    wb.remove(wb.active)
    for fig_name, data in raw_data.items():
        ws = wb.create_sheet(fig_name)
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        row = [f"{k}_{k2}"]
                        if hasattr(v2, '__iter__') and not isinstance(v2, str):
                            row += list(v2)
                        else:
                            row += [v2]
                        ws.append(row)
                elif hasattr(v, '__iter__') and not isinstance(v, str):
                    ws.append([k] + list(v))
                else:
                    ws.append([k, v])
    out = RESULTS_TAB / f"figure_raw_data_{TS}.xlsx"
    wb.save(out);
    print(f"  原始数据 Excel 已保存：{out.name}");
    return out


# ─── 主程序 ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description='评估/推理缓存生成器：只生成 pkl；图表和 Excel 请使用 plot_from_pkl.py',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
典型流程：
  1) 生成推理缓存：
     python src/evaluate.py --dataset uav_sead --config config_sead.yaml \
       --save_results results/cache/sead_eval.pkl

  2) 从缓存生成图表和表格：
     python src/plot_from_pkl.py --pkl results/cache/sead_eval.pkl --fig all \
       --outdir results/figures/sead_eval

快速模式：
  python src/evaluate.py --dataset uav_sead --fold 0 --main_only \
       --save_results results/cache/sead_fold0_main.pkl
"""
    )
    parser.add_argument('--dataset', default=None, help='数据集名称：alfa 或 uav_sead')
    parser.add_argument('--config', default=None, help='配置文件路径；默认按 dataset 自动选择')
    parser.add_argument('--fold', type=int, default=None, help='只评估指定折；默认评估全部 5 折')

    # 运行范围
    parser.add_argument('--synthetic', action='store_true',
                        help='只运行合成鲁棒性实验（时间戳抖动 + GPS 丢包 + 故障类型×抖动）')
    parser.add_argument('--main_only', action='store_true',
                        help='只运行主实验 all_results，不运行合成鲁棒性实验')
    parser.add_argument('--skip_synthetic', action='store_true',
                        help='完整评估时跳过 jitter/dropout 合成实验')
    parser.add_argument('--skip_fault_jitter', action='store_true',
                        help='完整评估时跳过“故障类型×抖动”交叉实验')

    # 结果缓存
    parser.add_argument('--save_results', '--out', dest='save_results', default=None, metavar='PATH',
                        help='保存 pkl 的路径；未指定时自动保存到 results/cache/')
    parser.add_argument('--load_results', default=None, metavar='PATH',
                        help='只检查/摘要已有 pkl，不画图；画图请使用 plot_from_pkl.py')

    # 兼容旧命令，但不再执行绘图
    parser.add_argument('--fig', type=int, default=None,
                        help='已废弃：evaluate.py 不再画图；请使用 plot_from_pkl.py --fig')
    return parser.parse_args()


def _default_cache_path(dataset: str, fold: int = None, synthetic_only: bool = False) -> Path:
    """自动生成 pkl 输出路径。"""
    cache_dir = RESULTS_TAB.parent / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    fold_tag = f'_fold{fold}' if fold is not None else '_5fold'
    mode_tag = '_synthetic' if synthetic_only else '_eval'
    return cache_dir / f'{dataset}{fold_tag}{mode_tag}_{TS}.pkl'


def _save_inference_cache(path: str, all_results, syn, ft_jitter, metadata: dict = None):
    """
    将评估结果序列化到 pickle。新旧字段同时写入：
      - all_results: 主实验结果
      - synthetic / syn: 合成鲁棒性实验结果（双字段兼容 plot_from_pkl 与旧脚本）
      - fault_jitter / ft_jitter: 故障类型×抖动结果
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': 2,
        'all_results': all_results or {},
        'synthetic': syn or {},
        'fault_jitter': ft_jitter or {},
        # legacy aliases, kept for old plot_from_pkl/pre_evaluate caches
        'syn': syn or {},
        'ft_jitter': ft_jitter or {},
        'metadata': metadata or {},
        'saved_at': datetime.now().isoformat(),
    }
    with open(p, 'wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = p.stat().st_size / 1024 / 1024
    print(f"✓ 推理结果 pkl 已保存：{p}  ({size_mb:.1f} MB)")
    print("  下一步生成图表/表格：")
    print(f"  python src/plot_from_pkl.py --pkl {p} --fig all --outdir results/figures/{p.stem}")
    return p


def _load_inference_cache(path: str):
    """从 pickle 加载评估缓存，兼容 v1/v2 字段名。"""
    with open(path, 'rb') as f:
        payload = pickle.load(f)
    all_results = payload.get('all_results', {}) or {}
    syn = payload.get('synthetic', payload.get('syn', {})) or {}
    ft_jitter = payload.get('fault_jitter', payload.get('ft_jitter', {})) or {}
    print(f"✓ 已读取 pkl：{path}")
    print(f"  保存时间：{payload.get('saved_at', '?')}")
    print(f"  schema_version：{payload.get('schema_version', 'legacy')}")
    print(f"  all_results 组别：{[g for g, v in all_results.items() if v]}")
    print(f"  synthetic 字段：{list(syn.keys()) if isinstance(syn, dict) else type(syn).__name__}")
    print(f"  fault_jitter 类型数：{len(ft_jitter) if isinstance(ft_jitter, dict) else 0}")
    return all_results, syn, ft_jitter, payload


def evaluate_crossdomain(config, device):
    """
    跨域泛化评估：加载在源数据集上训练的模型，在目标数据集上推理。
    遍历所有跨域方向：sead→alfa 和 alfa→sead。
    每个方向跑全部 5 折，汇总 F1/FAR/Latency。
    """
    from config_paths import RESULTS_TAB
    directions = [
        ('uav_sead', 'alfa', 'SEAD→ALFA'),
        ('alfa', 'uav_sead', 'ALFA→SEAD'),
    ]
    parse_workers = getattr(config, 'parse_workers', 0)
    default_threshold = float(getattr(config, 'fault_threshold', 0.5))
    rows = []

    for src_ds, tgt_ds, label in directions:
        print(f"\n  方向：{label}")
        src_seqs = load_dataset(src_ds, parse_workers=parse_workers)
        tgt_seqs = load_dataset(tgt_ds, parse_workers=parse_workers)
        fold_splits = get_fold_splits(src_seqs, n_splits=5, seed=config.seed)

        for group in ['A', 'B', 'C', 'D', 'E', 'G', 'H']:
            fold_f1s, fold_fars, fold_lats, fold_params = [], [], [], []
            for fold_k, (train_idx, _) in enumerate(fold_splits):
                model, saved_norm = load_best_model(
                    group, fold_k, device, config, dataset=src_ds)
                if model is None:
                    continue
                train_seqs_fold = [src_seqs[i] for i in train_idx]
                np_p = saved_norm if saved_norm else compute_normalization(train_seqs_fold)
                pk = round(sum(p.numel() for p in model.parameters()) / 1000, 1)
                threshold = float(getattr(model, 'eval_threshold', default_threshold))

                if group in ('A', 'C'):
                    probs, labels, ts = infer_lnn(
                        model, tgt_seqs, config, device,
                        is_constant_dt=(group == 'C'), norm_params=np_p)
                elif group == 'H':
                    probs, labels, ts = infer_h(
                        model, tgt_seqs, config, device, norm_params=np_p)
                else:
                    probs, labels, ts = infer_sync(
                        model, tgt_seqs, group, config, device, norm_params=np_p)
                del model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                if len(probs) == 0:
                    continue
                fold_f1s.append(compute_f1(labels, probs, threshold)['f1'])
                fold_fars.append(compute_far(labels, probs, threshold))
                fold_lats.append(compute_detection_latency_ms(labels, probs, ts, threshold))
                fold_params.append(pk)

            if fold_f1s:
                rows.append({
                    'direction': label, 'group': GROUP_NAMES.get(group, group),
                    'params_k': fold_params[0] if fold_params else 0,
                    'f1_mean': float(np.mean(fold_f1s)),
                    'f1_std':  float(np.std(fold_f1s)),
                    'per_fold_f1': '/'.join(f'{v:.4f}' for v in fold_f1s),
                    'far_mean': float(np.mean(fold_fars)),
                    'lat_mean': float(np.mean(fold_lats)) if fold_lats else 0.0,
                })
                print(f"    {label} Group {group}: "
                      f"F1={rows[-1]['f1_mean']:.3f}±{rows[-1]['f1_std']:.3f} "
                      f"FAR={rows[-1]['far_mean']:.1f}%")

        # EKF（F 组）跨域评估
        print(f"    {label} Group F (EKF)...")
        _ekf_src_dir = MODELS_EKF_SEAD if src_ds == 'uav_sead' else MODELS_EKF
        fold_f1s_ekf, fold_fars_ekf, fold_lats_ekf = [], [], []
        for fold_k, (train_idx, _) in enumerate(fold_splits):
            ekf_files = sorted(_ekf_src_dir.glob(
                f"ekf_params_{src_ds}_fold{fold_k}_*.pkl"))
            if not ekf_files:
                continue
            with open(ekf_files[-1], 'rb') as fp:
                ep = pickle.load(fp)
            sigma = getattr(config, 'ekf_sigma', 3.0)
            ap, al, at = [], [], []
            for seq in tgt_seqs:
                r = run_ekf_on_sequence(seq, ep['Q'], ep['R'], sigma)
                if r is not None:
                    ap.append(r['probs']); al.append(r['labels']); at.append(r['timestamps'])
            if ap:
                p = np.concatenate(ap); l = np.concatenate(al); t = np.concatenate(at)
                fold_f1s_ekf.append(compute_f1(l, p, 0.5)['f1'])
                fold_fars_ekf.append(compute_far(l, p, 0.5))
                fold_lats_ekf.append(compute_detection_latency_ms(l, p, t, 0.5))
        if fold_f1s_ekf:
            rows.append({
                'direction': label, 'group': 'EKF (ref)',
                'params_k': 0,
                'f1_mean': float(np.mean(fold_f1s_ekf)),
                'f1_std':  float(np.std(fold_f1s_ekf)),
                'per_fold_f1': '/'.join(f'{v:.4f}' for v in fold_f1s_ekf),
                'far_mean': float(np.mean(fold_fars_ekf)),
                'lat_mean': float(np.mean(fold_lats_ekf)) if fold_lats_ekf else 0.0,
            })

    # Write Excel
    try:
        import openpyxl as _opx
        wb = _opx.Workbook()
        ws = wb.active
        ws.title = "CrossDomain"
        headers = ['Direction', 'Model', 'Params(K)',
                   'F1 Mean', 'F1 Std', 'F1 Per-Fold',
                   'FAR Mean (%)', 'Latency Mean (ms)',
                   'Note']
        ws.append(headers)
        for r in rows:
            note = 'Reference baseline (4D GPS only)' if 'EKF' in r['group'] else ''
            ws.append([
                r['direction'], r['group'], r.get('params_k', 0),
                round(r['f1_mean'], 4), round(r['f1_std'], 4),
                r.get('per_fold_f1', ''),
                round(r['far_mean'], 2),
                round(r['lat_mean'], 1) if r.get('lat_mean') else None,
                note,
            ])
        # 计算并附加域迁移代价（跨域 F1 vs 域内 F1）
        # 域内结果需要从 main_results 中读取（此处仅标记，实际对比在论文中处理）
        ws.append([])
        ws.append(['Note: Domain Transfer Cost = In-domain F1 - Cross-domain F1. '
                   'Compare with main_results_*.xlsx for in-domain upper bounds.'])
        out = RESULTS_TAB / 'crossdomain_results.xlsx'
        wb.save(out)
        print(f"\n  ✓ 跨域结果表：{out}")
    except Exception as e:
        print(f"  ⚠ Excel 写入失败：{e}")


def main():
    args = parse_args()

    if args.fig is not None:
        print("⚠ --fig 已从 evaluate.py 移除：本脚本现在只生成 pkl。")
        print("  请改用：python src/plot_from_pkl.py --pkl <your.pkl> --fig all")

    config = load_config(Path(args.config) if args.config else None,
                         dataset_hint=args.dataset)
    if args.dataset:
        config.dataset = args.dataset

    # 用 config 覆盖模块级常量，保证 synthetic 参数与训练配置一致。
    global JITTER_LEVELS_MS, GPS_DROPOUT_RATES
    JITTER_LEVELS_MS = getattr(config, 'jitter_levels_ms', JITTER_LEVELS_MS)
    GPS_DROPOUT_RATES = getattr(config, 'gps_dropout_rates', GPS_DROPOUT_RATES)

    print(f"\n══ 评估缓存生成器 · 数据集：{config.dataset} ══")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not torch.cuda.is_available():
        print("⚠ 未检测到 GPU，使用 CPU 评估")

    # --load_results 只做缓存检查，不再触发任何绘图/制表。
    if args.load_results:
        _load_inference_cache(args.load_results)
        print("\n此脚本不再从 pkl 生成图表/Excel。请使用：")
        print(f"  python src/plot_from_pkl.py --pkl {args.load_results} --fig all")
        return

    parse_workers = getattr(config, 'parse_workers', 0)
    print(f"\n加载 {config.dataset} 数据集...")
    sequences = load_dataset(config.dataset, parse_workers=parse_workers)
    fold_splits = get_fold_splits(sequences, n_splits=5, seed=config.seed)
    folds = [args.fold] if args.fold is not None else None

    all_results = {}
    syn = {}
    ft_jitter = {}

    if args.synthetic:
        print("\n[1/2] 只运行合成鲁棒性实验（时间戳抖动 + GPS 丢包）...")
        syn = run_synthetic_experiments(sequences, fold_splits, config, device,
                                        dataset=config.dataset)
        if not args.skip_fault_jitter:
            print("\n[2/2] 故障类型 × 时间戳抖动交叉实验...")
            ft_jitter = run_faulttype_jitter_experiment(sequences, fold_splits, config,
                                                        device, dataset=config.dataset)
    else:
        print("\n[1/3] 主实验评估（A/B/C/D/E/F/G/H）...")
        all_results = evaluate_all_groups(sequences, fold_splits, config, device,
                                          folds, dataset=config.dataset)

        if not args.main_only and not args.skip_synthetic:
            print("\n[2/3] 合成鲁棒性实验（时间戳抖动 + GPS 丢包）...")
            syn = run_synthetic_experiments(sequences, fold_splits, config, device,
                                            dataset=config.dataset)
        else:
            print("\n[2/3] 已跳过合成鲁棒性实验")

        if not args.main_only and not args.skip_fault_jitter:
            print("\n[3/3] 故障类型 × 时间戳抖动交叉实验...")
            ft_jitter = run_faulttype_jitter_experiment(sequences, fold_splits, config,
                                                        device, dataset=config.dataset)
        else:
            print("\n[3/3] 已跳过故障类型×抖动交叉实验")

    out_path = Path(args.save_results) if args.save_results else _default_cache_path(
        config.dataset, fold=args.fold, synthetic_only=args.synthetic)
    metadata = {
        'dataset': config.dataset,
        'config': str(Path(args.config).resolve()) if args.config else None,
        'fold': args.fold,
        'synthetic_only': bool(args.synthetic),
        'main_only': bool(args.main_only),
        'skip_synthetic': bool(args.skip_synthetic),
        'skip_fault_jitter': bool(args.skip_fault_jitter),
        'jitter_levels_ms': list(JITTER_LEVELS_MS),
        'gps_dropout_rates': list(GPS_DROPOUT_RATES),
    }
    _save_inference_cache(str(out_path), all_results, syn, ft_jitter, metadata=metadata)

    print("\n评估阶段完成：evaluate.py 已停止生成 Excel/PNG/PDF。")
    print("所有表格与论文图请从 pkl 用 plot_from_pkl.py 生成。")


def _run_plots(args, all_results, syn, ft_jitter,
               sequences, config, device, fig_dir, raw_data):
    """统一图表生成，--fig 单图模式与全量模式共用。"""
    dataset = getattr(config, 'dataset', 'alfa')
    funcs = {
        1: lambda: plot_fig1_sensor_misalignment(sequences, fig_dir, raw_data),
        2: lambda: plot_fig2_roc_curves(all_results, fig_dir, raw_data),
        3: lambda: plot_fig3_fault_timeline(all_results, sequences, config, device,
                                            fig_dir, raw_data, dataset=dataset),
        4: lambda: plot_fig4_ablation(all_results, config, fig_dir, raw_data),
        5: lambda: plot_fig5_convergence(fig_dir, raw_data),
        6: lambda: plot_fig6_jitter_robustness(syn, fig_dir, raw_data),
        7: lambda: plot_fig7_gps_dropout(syn, fig_dir, raw_data),
        8: lambda: plot_fig_fault_jitter(ft_jitter, fig_dir, raw_data) if ft_jitter else None,
    }
    if args.fig is not None:
        if args.fig in funcs:
            funcs[args.fig]()
        else:
            print(f"  ⚠ 图编号 {args.fig} 不存在（有效范围 1-8）")
    else:
        for fn in funcs.values():
            fn()
        write_figure_raw_data_excel(raw_data)


if __name__ == '__main__':
    main()