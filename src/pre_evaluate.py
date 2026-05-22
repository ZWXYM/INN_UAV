# pre_evaluate.py - 单一划分 PRE 模型评估缓存生成器（读取 models/pre_* 目录）
#
# 性能改进（相比原版）：
#   1. 修复 evaluate_all_groups 双重模型加载：第一次推理后不 del model，
#      直接复用同一个模型实例做按序列细分F1，消除重复磁盘IO + GPU显存来回申请。
#   2. 三个推理函数的 DataLoader 增加 num_workers（由 config.num_workers 控制），
#      让 CPU 预取数据与 GPU 推理真正并行。
#   3. 修复 compute_f1 重复调用（原先打印时调一次、存结果时再调一次）。
#   4. 新增 --max_test_seqs：按故障类型分层采样验证集，快速确认模型是否正常，
#      SEAD 下从 ~250 条压到 50 条可节省约 80% 推理时间。
#   5. 当前版本只负责将 all_results / synthetic / fault_jitter 序列化到 pickle；
#      图表与 Excel 统一交给 plot_from_pkl.py。

import argparse
import pickle
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

import evaluate as ev
from config_paths import PROJECT_ROOT
from data_loader import (
    compute_normalization, load_dataset,
    add_timestamp_jitter, add_sensor_dropout, rebuild_sync_from_events,
)
from metrics import compute_f1, compute_far, compute_detection_latency_ms, compute_auc
from train_lnn import (
    AsyncSensorDataset, load_config,
    get_lnn_dataset_kwargs,
)
from train_baselines import SyncSensorDataset


# ─── 工具：分层采样验证索引 ────────────────────────────────────────────────────

def _stratified_subsample(sequences, indices, max_seqs: int, seed: int):
    """
    对 indices 按故障类型分层采样，返回采样后的子集索引（numpy int array）。
    保证每种故障类型至少保留 1 条；total <= max_seqs。
    """
    if max_seqs is None or len(indices) <= max_seqs:
        return np.asarray(indices, dtype=int)

    rng = np.random.default_rng(seed)
    fault_types = [sequences[i].fault_type for i in indices]
    type_counts  = Counter(fault_types)
    sampled = []
    for ft, cnt in type_counts.items():
        n_take = max(1, round(max_seqs * cnt / len(indices)))
        ft_idx = [idx for idx, ft2 in zip(indices, fault_types) if ft2 == ft]
        chosen = rng.choice(ft_idx, size=min(n_take, len(ft_idx)), replace=False)
        sampled.extend(chosen.tolist())

    rng.shuffle(sampled)
    result = np.asarray(sampled[:max_seqs], dtype=int)
    print(f"  → 验证集分层采样：{len(indices)} → {len(result)} 条"
          f"（故障分布：{ {ft: sum(1 for i in result if sequences[i].fault_type == ft) for ft in set(fault_types)} }）")
    return result


# ─── 本地修复：eval_all_groups 的推理函数（增加 num_workers）──────────────────

def _make_loader(ds, config):
    """统一 DataLoader 构造：增加 num_workers 与 pin_memory，消除 GPU 等待 CPU。"""
    nw = getattr(config, 'num_workers', 0)
    pm = getattr(config, 'pin_memory', False) and torch.cuda.is_available()
    return DataLoader(ds, batch_size=config.batch_size, shuffle=False,
                      num_workers=nw, pin_memory=pm, persistent_workers=(nw > 0))


@torch.no_grad()
def _infer_lnn(model, test_seqs, config, device, is_constant_dt=False, norm_params=None):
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
        x       = x.to(device, non_blocking=True)
        delta_t = delta_t.to(device, non_blocking=True)
        with autocast(enabled=(device.type == 'cuda')):
            probs = model(x, delta_t).squeeze(-1).cpu().float().numpy()
        all_probs.append(probs.reshape(-1))
        all_labels.append(labels.numpy().reshape(-1))
        all_ts.append(timestamps.numpy().reshape(-1))
    return (np.concatenate(all_probs)  if all_probs  else np.array([]),
            np.concatenate(all_labels) if all_labels else np.array([]),
            np.concatenate(all_ts)     if all_ts     else np.array([]))


@torch.no_grad()
def _infer_sync(model, test_seqs, group, config, device, norm_params=None):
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
                probs = model(feat, mask).squeeze(-1)
            else:
                probs = torch.sigmoid(model(feat).squeeze(-1))
        all_probs.append(probs.cpu().float().numpy().reshape(-1))
        all_labels.append(labels.numpy().reshape(-1))
        all_ts.append(timestamps.numpy().reshape(-1))
    return (np.concatenate(all_probs)  if all_probs  else np.array([]),
            np.concatenate(all_labels) if all_labels else np.array([]),
            np.concatenate(all_ts)     if all_ts     else np.array([]))


@torch.no_grad()
@torch.no_grad()
def _infer_h(model, test_seqs, config, device, norm_params=None):
    """H 组推理：与 train_baselines.py 保持一致，使用同步 22 维序列 + Time2Vec 时间戳。"""
    from torch.cuda.amp import autocast
    ds = SyncSensorDataset(test_seqs, config.window_size, config.window_stride,
                           group='H', norm_params=norm_params)
    if len(ds) == 0:
        return np.array([]), np.array([]), np.array([])
    loader = _make_loader(ds, config)
    all_probs, all_labels, all_ts = [], [], []
    for feat, mask, labels, timestamps in loader:
        feat = feat.to(device, non_blocking=True)
        ts_dev = timestamps.to(device, non_blocking=True)
        with autocast(enabled=(device.type == 'cuda')):
            probs = model(feat, ts_dev).squeeze(-1)
        all_probs.append(probs.cpu().float().numpy().reshape(-1))
        all_labels.append(labels.numpy().reshape(-1))
        all_ts.append(timestamps.numpy().reshape(-1))
    return (np.concatenate(all_probs)  if all_probs  else np.array([]),
            np.concatenate(all_labels) if all_labels else np.array([]),
            np.concatenate(all_ts)     if all_ts     else np.array([]))


def _dispatch_infer(model, test_seqs, group, config, device, norm_params):
    """统一推理分发，避免各处重复 if/elif 链。"""
    if group in ('A', 'C'):
        return _infer_lnn(model, test_seqs, config, device,
                          is_constant_dt=(group == 'C'), norm_params=norm_params)
    elif group == 'H':
        return _infer_h(model, test_seqs, config, device, norm_params=norm_params)
    else:
        return _infer_sync(model, test_seqs, group, config, device, norm_params=norm_params)


# ─── 本地修复：evaluate_all_groups（消除双重模型加载 + compute_f1 重复调用）──

def evaluate_all_groups_fixed(sequences, fold_splits, config, device,
                               folds=None, dataset="alfa"):
    """
    修复版 evaluate_all_groups：
    · 每组每折只加载模型一次，主推理与按序列细分 F1 复用同一实例。
    · compute_f1 只调用一次，结果复用于打印与存储。
    · DataLoader 使用 num_workers（由 config.num_workers 控制）。
    """
    import pickle as _pkl
    from ekf_estimate import run_ekf_on_sequence

    all_results = {g: [] for g in ['A', 'B', 'C', 'D', 'E', 'G', 'H', 'F']}
    folds_to_eval = folds if folds is not None else list(range(len(fold_splits)))

    for fold_k in tqdm(folds_to_eval, desc="评估折"):
        train_idx, test_idx = fold_splits[fold_k]
        train_seqs = [sequences[i] for i in train_idx]
        test_seqs  = [sequences[i] for i in test_idx]
        norm_ref   = compute_normalization(train_seqs)

        for group in tqdm(['A', 'B', 'C', 'D', 'E', 'G', 'H'],
                          desc=f"  折{fold_k} 各组推理", leave=False):
            _t_grp = datetime.now()
            model, saved_norm = ev.load_best_model(group, fold_k, device, config, dataset)
            if model is None:
                print(f"  ⚠ 组 {group} 折 {fold_k}：最优模型未找到，跳过")
                continue

            np_p   = saved_norm if saved_norm else norm_ref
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

            # ── 只计算一次，打印与存储共用 ────────────────────────────────
            f1d = compute_f1(labels, probs, threshold)
            far = compute_far(labels, probs, threshold)
            lat = compute_detection_latency_ms(labels, probs, ts, threshold)
            auc = compute_auc(labels, probs)
            elapsed = (datetime.now() - _t_grp).seconds
            print(f"F1={f1d['f1']:.4f} ({elapsed}s)", flush=True)

            # ── 按故障类型细分 F1（复用已加载的 model，不再二次加载）────────
            fault_f1 = {}
            _t0 = datetime.now()
            print(f"    [{group}] 按序列细分 F1（{len(test_seqs)} 条）...",
                  end=' ', flush=True)
            for seq in tqdm(test_seqs, desc=f"      {group} seq-F1", leave=False):
                sp, sl, _ = _dispatch_infer(model, [seq], group,
                                             config, device, np_p)
                if len(sp) > 0:
                    fault_f1.setdefault(seq.fault_type, []).append(
                        compute_f1(sl, sp, threshold)['f1'])
            print(f"完成 ({(datetime.now()-_t0).seconds}s)", flush=True)

            # ── 释放模型（只释放一次）──────────────────────────────────────
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

            all_results[group].append({
                'fold_k': fold_k,
                'f1': f1d['f1'], 'precision': f1d['precision'], 'recall': f1d['recall'],
                'far': far, 'latency_ms': lat, 'auc': auc,
                'params_k': params_k, 'threshold': threshold,
                'probs': probs, 'labels': labels, 'timestamps': ts,
                'fault_f1': fault_f1,
            })

        # EKF（F 组）：使用 patch_pre_model_dirs 后的 PRE EKF 目录，
        # 保持 PRE 评估不会误读正式 5 折 EKF 参数。
        _ekf_dir = ev.MODELS_EKF_SEAD if dataset == 'uav_sead' else ev.MODELS_EKF
        ekf_files = sorted(_ekf_dir.glob(
            f"ekf_params_{config.dataset}_fold{fold_k}_*.pkl"))
        if ekf_files:
            with open(ekf_files[-1], 'rb') as fp:
                ep = _pkl.load(fp)
            sigma = getattr(config, 'ekf_sigma', 3.0)
            ap, al, at = [], [], []
            for seq in test_seqs:
                r = run_ekf_on_sequence(seq, ep['Q'], ep['R'], sigma)
                if r is not None:
                    ap.append(r['probs']); al.append(r['labels']); at.append(r['timestamps'])
            if ap:
                p = np.concatenate(ap); l = np.concatenate(al); t = np.concatenate(at)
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


# ─── 原有辅助函数（保持不变）──────────────────────────────────────────────────

def make_single_split(sequences, val_ratio: float, seed: int):
    labels = np.array([0 if s.fault_type == 'no_failure' else 1 for s in sequences])
    idx = np.arange(len(sequences))
    try:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio,
                                          random_state=seed)
        train_idx, val_idx = next(splitter.split(idx, labels))
    except Exception as exc:
        print(f"⚠ 分层单划分失败（{exc}），回退到随机划分。")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        val_idx   = perm[:n_val]
        train_idx = perm[n_val:]
    return [(np.asarray(train_idx, dtype=int), np.asarray(val_idx, dtype=int))]


def patch_pre_model_dirs(dataset: str):
    if dataset == 'uav_sead':
        ev.MODELS_LNN_SEAD = PROJECT_ROOT / 'models' / 'pre_lnn_sead'
        ev.MODELS_BASE_SEAD = PROJECT_ROOT / 'models' / 'pre_baselines_sead'
        ev.MODELS_EKF_SEAD  = PROJECT_ROOT / 'models' / 'pre_ekf_sead'
    else:
        ev.MODELS_LNN  = PROJECT_ROOT / 'models' / 'pre_lnn'
        ev.MODELS_BASE = PROJECT_ROOT / 'models' / 'pre_baselines'
        ev.MODELS_EKF  = PROJECT_ROOT / 'models' / 'pre_ekf'


# ─── 结果持久化 ────────────────────────────────────────────────────────────────

def save_inference_cache(cache_path: Path, all_results, syn, ft_jitter, metadata: dict = None):
    """
    将 PRE 评估结果序列化到 pickle。新旧字段同时写入，便于 plot_from_pkl.py
    读取：all_results、synthetic/syn、fault_jitter/ft_jitter。
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': 2,
        'all_results': all_results or {},
        'synthetic': syn or {},
        'fault_jitter': ft_jitter or {},
        # legacy aliases
        'syn': syn or {},
        'ft_jitter': ft_jitter or {},
        'metadata': metadata or {},
        'saved_at': datetime.now().isoformat(),
    }
    with open(cache_path, 'wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = cache_path.stat().st_size / 1024 / 1024
    print(f"✓ PRE 推理结果 pkl 已保存：{cache_path}  ({size_mb:.1f} MB)")
    print("  下一步生成图表/表格：")
    print(f"  python src/plot_from_pkl.py --pkl {cache_path} --fig all --outdir results/figures/{cache_path.stem}")
    return cache_path


def load_inference_cache(cache_path: Path):
    """加载 PRE 评估缓存，兼容旧版 syn/ft_jitter 字段。"""
    with open(cache_path, 'rb') as f:
        payload = pickle.load(f)
    all_results = payload.get('all_results', {}) or {}
    syn = payload.get('synthetic', payload.get('syn', {})) or {}
    ft_jitter = payload.get('fault_jitter', payload.get('ft_jitter', {})) or {}
    print(f"✓ 已读取 pkl：{cache_path}")
    print(f"  保存时间：{payload.get('saved_at', '?')}")
    print(f"  schema_version：{payload.get('schema_version', 'legacy')}")
    print(f"  all_results 组别：{[g for g, v in all_results.items() if v]}")
    print(f"  synthetic 字段：{list(syn.keys()) if isinstance(syn, dict) else type(syn).__name__}")
    print(f"  fault_jitter 类型数：{len(ft_jitter) if isinstance(ft_jitter, dict) else 0}")
    return all_results, syn, ft_jitter, payload


def _default_pre_cache_path(dataset: str, eval_dataset: str = None,
                            synthetic_only: bool = False,
                            max_test_seqs: int = None) -> Path:
    cache_dir = ev.RESULTS_TAB.parent / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_tag = f'_to_{eval_dataset}' if eval_dataset else ''
    limit_tag = f'_n{max_test_seqs}' if max_test_seqs else ''
    mode_tag = '_synthetic' if synthetic_only else '_eval'
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    return cache_dir / f'pre_{dataset}{target_tag}{limit_tag}{mode_tag}_{ts}.pkl'


# ─── 主程序 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='评估 PRE 单一划分模型并保存 pkl；图表/Excel 请使用 plot_from_pkl.py',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
典型流程：
  python src/pre_evaluate.py --dataset uav_sead --config config_sead.yaml \
      --save_results results/cache/pre_sead_eval.pkl
  python src/plot_from_pkl.py --pkl results/cache/pre_sead_eval.pkl --fig all \
      --outdir results/figures/pre_sead_eval
"""
    )
    parser.add_argument('--dataset', default=None,
                        help='源域数据集（模型训练所用），如 alfa / uav_sead')
    parser.add_argument('--config', default=None)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--eval_dataset', default=None,
                        help='跨域目标数据集（如 uav_sead）；省略则在源域验证集上评估')
    parser.add_argument('--eval_max_seqs', type=int, default=None,
                        help='跨域评估时目标域序列上限（按故障类型分层采样）')
    parser.add_argument('--max_test_seqs', type=int, default=None,
                        help='同域评估时验证集序列上限（按故障类型分层采样）')
    parser.add_argument('--synthetic', action='store_true',
                        help='只运行合成鲁棒性实验并保存 pkl')
    parser.add_argument('--main_only', action='store_true',
                        help='只运行主实验 all_results，不运行合成鲁棒性实验')
    parser.add_argument('--skip_synthetic', action='store_true',
                        help='完整评估时跳过 jitter/dropout 合成实验')
    parser.add_argument('--skip_fault_jitter', action='store_true',
                        help='完整评估时跳过“故障类型×抖动”交叉实验')
    parser.add_argument('--fig', type=int, default=None,
                        help='已废弃：pre_evaluate.py 不再画图，请使用 plot_from_pkl.py --fig')
    parser.add_argument('--save_results', '--out', dest='save_results', default=None, metavar='PATH',
                        help='保存 pkl 的路径；未指定时自动保存到 results/cache/')
    parser.add_argument('--load_results', default=None, metavar='PATH',
                        help='只检查/摘要已有 pkl，不画图；画图请使用 plot_from_pkl.py')
    args = parser.parse_args()

    if args.fig is not None:
        print("⚠ --fig 已从 pre_evaluate.py 移除：本脚本现在只生成 pkl。")
        print("  请改用：python src/plot_from_pkl.py --pkl <your.pkl> --fig all")

    config_path = Path(args.config) if args.config else None
    config = load_config(config_path, dataset_hint=args.dataset)
    if args.dataset:
        config.dataset = args.dataset

    ev.JITTER_LEVELS_MS = getattr(config, 'jitter_levels_ms', ev.JITTER_LEVELS_MS)
    ev.GPS_DROPOUT_RATES = getattr(config, 'gps_dropout_rates', ev.GPS_DROPOUT_RATES)
    patch_pre_model_dirs(config.dataset)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'=' * 60}")
    if args.eval_dataset:
        print(f"PRE 评估缓存生成 · 源域：{config.dataset} → 目标域：{args.eval_dataset}")
    else:
        mode_note = f"（验证集上限 {args.max_test_seqs} 条）" if args.max_test_seqs else ""
        print(f"PRE 评估缓存生成 · 数据集：{config.dataset}{mode_note}")
    print(f"{'=' * 60}\n")

    if args.load_results:
        load_inference_cache(Path(args.load_results))
        print("\n此脚本不再从 pkl 生成图表/Excel。请使用：")
        print(f"  python src/plot_from_pkl.py --pkl {args.load_results} --fig all")
        return

    src_sequences = load_dataset(config.dataset, config.parse_workers)

    if args.eval_dataset and args.eval_dataset != config.dataset:
        tgt_sequences = load_dataset(args.eval_dataset, config.parse_workers)
        print(f"✓ 目标域（{args.eval_dataset}）加载完成：{len(tgt_sequences)} 条序列")

        max_seqs = args.eval_max_seqs
        if max_seqs is not None and len(tgt_sequences) > max_seqs:
            rng_sub = np.random.default_rng(getattr(config, 'seed', 42))
            fault_types = [s.fault_type for s in tgt_sequences]
            type_counts = Counter(fault_types)
            sampled = []
            for ft, cnt in type_counts.items():
                n_take = max(1, round(max_seqs * cnt / len(tgt_sequences)))
                indices = [i for i, s in enumerate(tgt_sequences) if s.fault_type == ft]
                chosen = rng_sub.choice(indices, size=min(n_take, len(indices)), replace=False)
                sampled.extend(chosen.tolist())
            rng_sub.shuffle(sampled)
            tgt_sequences = [tgt_sequences[i] for i in sampled[:max_seqs]]
            print(f"  → 分层采样后：{len(tgt_sequences)} 条")

        src_n = len(src_sequences)
        combined = list(src_sequences) + list(tgt_sequences)
        train_idx = np.arange(src_n, dtype=int)
        test_idx = np.arange(src_n, src_n + len(tgt_sequences), dtype=int)
        fold_splits = [(train_idx, test_idx)]
        use_sequences = combined
        eval_label = f"{config.dataset}→{args.eval_dataset}"
    else:
        fold_splits = make_single_split(src_sequences, args.val_ratio, config.seed)
        tr_idx, val_idx = fold_splits[0]
        if args.max_test_seqs is not None:
            val_idx = _stratified_subsample(
                src_sequences, val_idx.tolist(), args.max_test_seqs, config.seed)
            fold_splits = [(tr_idx, val_idx)]
        print(f"✓ 复现单一划分：训练 {len(tr_idx)} 条，验证 {len(val_idx)} 条")
        use_sequences = src_sequences
        eval_label = config.dataset

    all_results = {}
    syn = {}
    ft_jitter = {}

    if args.synthetic:
        print(f"\n[1/2] 合成鲁棒性实验（{eval_label}）...")
        syn = ev.run_synthetic_experiments(
            use_sequences, fold_splits, config, device, dataset=config.dataset)
        if not args.skip_fault_jitter:
            print(f"\n[2/2] 故障类型 × 时间戳抖动交叉实验...")
            ft_jitter = ev.run_faulttype_jitter_experiment(
                use_sequences, fold_splits, config, device, dataset=config.dataset)
    else:
        print(f"\n[1/3] 主实验评估（{eval_label}）...")
        all_results = evaluate_all_groups_fixed(
            use_sequences, fold_splits, config, device, folds=[0], dataset=config.dataset)

        if not args.main_only and not args.skip_synthetic:
            print(f"\n[2/3] 合成鲁棒性实验（时间戳抖动 + GPS 丢包）...")
            syn = ev.run_synthetic_experiments(
                use_sequences, fold_splits, config, device, dataset=config.dataset)
        else:
            print("\n[2/3] 已跳过合成鲁棒性实验")

        if not args.main_only and not args.skip_fault_jitter:
            print(f"\n[3/3] 故障类型 × 时间戳抖动交叉实验...")
            ft_jitter = ev.run_faulttype_jitter_experiment(
                use_sequences, fold_splits, config, device, dataset=config.dataset)
        else:
            print("\n[3/3] 已跳过故障类型×抖动交叉实验")

    out_path = Path(args.save_results) if args.save_results else _default_pre_cache_path(
        config.dataset, eval_dataset=args.eval_dataset, synthetic_only=args.synthetic,
        max_test_seqs=args.max_test_seqs or args.eval_max_seqs)
    metadata = {
        'pre_single_split': True,
        'dataset': config.dataset,
        'eval_dataset': args.eval_dataset,
        'eval_label': eval_label,
        'val_ratio': args.val_ratio,
        'max_test_seqs': args.max_test_seqs,
        'eval_max_seqs': args.eval_max_seqs,
        'synthetic_only': bool(args.synthetic),
        'main_only': bool(args.main_only),
        'skip_synthetic': bool(args.skip_synthetic),
        'skip_fault_jitter': bool(args.skip_fault_jitter),
        'config': str(config_path.resolve()) if config_path else None,
    }
    save_inference_cache(out_path, all_results, syn, ft_jitter, metadata=metadata)

    print(f"\n✓ PRE 评估缓存完成（{eval_label}）")
    print("  evaluate 阶段已停止生成 Excel/PNG/PDF；请使用 plot_from_pkl.py。")


# ─── 内部辅助 ──────────────────────────────────────────────────────────────────

def _save_if_requested(args, all_results, syn, ft_jitter):
    if args.save_results:
        save_inference_cache(Path(args.save_results), all_results, syn, ft_jitter)


def _goto_figures(args, all_results, syn, ft_jitter,
                  fig_sequences, fig_dir, raw_data, config, device,
                  eval_dataset=None):
    """统一图表生成入口，--fig 和 --load_results 模式共用。"""
    funcs = {
        1: lambda: ev.plot_fig1_sensor_misalignment(fig_sequences, fig_dir, raw_data),
        2: lambda: ev.plot_fig2_roc_curves(all_results, fig_dir, raw_data),
        3: lambda: ev.plot_fig3_fault_timeline(
                all_results, fig_sequences, config, device, fig_dir, raw_data,
                dataset=eval_dataset or config.dataset),
        4: lambda: ev.plot_fig4_ablation(all_results, config, fig_dir, raw_data),
        5: lambda: ev.plot_fig5_convergence(fig_dir, raw_data),
        6: lambda: ev.plot_fig6_jitter_robustness(syn, fig_dir, raw_data),
        7: lambda: ev.plot_fig7_gps_dropout(syn, fig_dir, raw_data),
        8: lambda: ev.plot_fig_fault_jitter(ft_jitter, fig_dir, raw_data),
    }
    if args.fig is not None:
        if args.fig in funcs:
            funcs[args.fig]()
        else:
            print(f"  ⚠ 图编号 {args.fig} 不存在（有效范围 1-8）")
    else:
        # --load_results 模式：重新生成全部图
        for fn in funcs.values():
            fn()
        ev.write_figure_raw_data_excel(raw_data)
        print(f"✓ 图表已保存至：{fig_dir}/")


if __name__ == '__main__':
    main()