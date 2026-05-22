# pre_train_baselines.py - 单一划分版基线训练入口（B/D/E/G/H 组）

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent))

import train_baselines as base
from config_paths import PROJECT_ROOT, RESULTS_LOG
from data_loader import load_dataset


def make_single_split(sequences, val_ratio: float, seed: int):
    labels = np.array([0 if s.fault_type == 'no_failure' else 1 for s in sequences])
    idx = np.arange(len(sequences))
    try:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx, val_idx = next(splitter.split(idx, labels))
    except Exception as exc:
        print(f"⚠ 分层单划分失败（{exc}），回退到随机划分。")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
    return [(np.asarray(train_idx, dtype=int), np.asarray(val_idx, dtype=int))]


def print_split_stats(sequences, split):
    train_idx, val_idx = split
    def count(indices):
        vals = [0 if sequences[i].fault_type == 'no_failure' else 1 for i in indices]
        return vals.count(0), vals.count(1)
    tr_n, tr_p = count(train_idx)
    va_n, va_p = count(val_idx)
    print(f"✓ 单一划分完成：训练 {len(train_idx)} 条（正常 {tr_n} / 故障 {tr_p}），"
          f"验证 {len(val_idx)} 条（正常 {va_n} / 故障 {va_p}）")


def stratified_subsample(sequences, indices, ratio: float, seed: int,
                         min_per_type: int = 10) -> np.ndarray:
    """
    按故障类型分层从 indices 中采样，保持各类比例，验证集不调用此函数。
    min_per_type：每种故障类型最少保留条数，防止稀有类型信号过弱（默认 10）。
    """
    rng = np.random.default_rng(seed)
    buckets: dict = {}
    for i in indices:
        ft = getattr(sequences[i], 'fault_type', 'unknown')
        buckets.setdefault(ft, []).append(int(i))
    sampled = []
    for ft, idxs in buckets.items():
        n_by_ratio = round(len(idxs) * ratio)
        n_take = min(max(min_per_type, n_by_ratio), len(idxs))
        chosen = rng.choice(idxs, size=n_take, replace=False)
        sampled.extend(chosen.tolist())
    return np.array(sorted(sampled), dtype=int)


def main():
    parser = argparse.ArgumentParser(description='单一划分版基线训练（B/D/E/G/H 组）')
    parser.add_argument('--group', choices=['B', 'D', 'E', 'G', 'H'], default=None,
                        help='只训练指定组；默认 B/D/E/G/H 全部')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dataset', default=None)
    parser.add_argument('--config', default=None)
    parser.add_argument('--eval_dataset', default=None)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--subsample_ratio', type=float, default=None,
                        help='训练序列比例采样（如 0.4=用40%%，按故障类型分层）；'
                             'SEAD 推荐 0.4，验证集不采样；默认不采样')
    parser.add_argument('--subsample_min_per_type', type=int, default=10,
                        help='每种故障类型最少保留条数（默认 10）；与 --subsample_ratio 配合使用')
    parser.add_argument('--launch_tb', action='store_true',
                        help='训练开始时在后台自动启动 TensorBoard（localhost:6006）')
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else None
    config = base.load_config(config_path, dataset_hint=args.dataset)
    if args.dataset:
        config.dataset = args.dataset
    config.eval_dataset = args.eval_dataset

    groups_to_train = [args.group] if args.group else ['B', 'D', 'E', 'G', 'H']
    groups_str = ''.join(groups_to_train)   # e.g. "B", "BDEGH"

    ts = datetime.now().strftime('%Y%m%d_%H%M%S') + '_pre_single'
    print(f"\n{'=' * 60}")
    print(f"PRE 单一划分基线训练 · 数据集：{config.dataset} · 时间：{ts}")
    print(f"{'=' * 60}\n")

    device = base.setup_performance(config)
    print('正在加载数据集...')
    sequences = load_dataset(config.dataset, config.parse_workers)
    print(f"✓ 加载完成：{len(sequences)} 条序列")

    if config.eval_dataset and config.eval_dataset != config.dataset:
        eval_sequences = load_dataset(config.eval_dataset, config.parse_workers)
        print(f"✓ 跨域验证集（{config.eval_dataset}）：{len(eval_sequences)} 条")
        config._eval_sequences = eval_sequences
        config._cross_domain = True
        fold_splits = [(np.arange(len(sequences), dtype=int), np.array([], dtype=int))]
        print(f"✓ 跨域单一训练：源域全集训练 {len(sequences)} 条，目标域全集验证 {len(eval_sequences)} 条")
    else:
        config._eval_sequences = None
        config._cross_domain = False
        fold_splits = make_single_split(sequences, args.val_ratio, config.seed)
        print_split_stats(sequences, fold_splits[0])

    model_root = PROJECT_ROOT / 'models' / ('pre_baselines_sead' if config.dataset == 'uav_sead' else 'pre_baselines')
    (model_root / 'best').mkdir(parents=True, exist_ok=True)
    (model_root / 'checkpoints').mkdir(parents=True, exist_ok=True)
    config.model_root_override = str(model_root)

    # log 命名：包含组名，方便在 results/logs/ 里区分
    # 示例：pre_baselines_training_log_BDEGH_20260515_...xlsx
    #        pre_baselines_training_log_E_20260515_...xlsx
    excel_path = RESULTS_LOG / f"pre_baselines_training_log_{groups_str}_{ts}.xlsx"
    excel_logger = base.ExcelLogger(excel_path)
    tb_logdir = RESULTS_LOG
    writer = SummaryWriter(log_dir=str(tb_logdir / f"pre_tb_baselines_{groups_str}_{ts}"))

    print(f"\n  📊 TensorBoard 命令（新终端执行）：")
    print(f"     tensorboard --logdir \"{tb_logdir}\" --port 6006")
    print(f"     浏览器：http://localhost:6006\n")
    if args.launch_tb:
        import subprocess as _sp
        try:
            _sp.Popen(['tensorboard', '--logdir', str(tb_logdir), '--port', '6006'],
                      stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
            print("  ✓ TensorBoard 已在后台启动\n")
        except FileNotFoundError:
            print("  ⚠ tensorboard 未找到，请手动执行上述命令\n")

    if args.subsample_ratio and 0.0 < args.subsample_ratio < 1.0:
        train_idx, val_idx = fold_splits[0]
        sampled = stratified_subsample(sequences, train_idx, args.subsample_ratio,
                                       config.seed, min_per_type=args.subsample_min_per_type)
        fold_splits = [(sampled, val_idx)]
        print(f"✓ 训练集分层采样：{len(train_idx)} → {len(sampled)} 条"
              f"（{args.subsample_ratio:.0%}，每类最少 {args.subsample_min_per_type} 条，"
              f"验证集 {len(val_idx)} 条不变）")

    names = {
        'B': 'LSTM+Interp', 'D': 'GRU-D', 'E': 'GRU+Interp',
        'G': 'Transformer+Sinusoidal PE', 'H': 'Time2Vec Transformer'
    }
    for group in groups_to_train:
        print(f"\n{'=' * 40}")
        print(f"PRE 训练 Group {group}（{names[group]}）")
        print(f"{'=' * 40}")
        if args.resume:
            existing = list((model_root / 'best').glob(f"group{group}_fold0_best_*.pth"))
            if existing:
                print(f"  ↳ Group {group} 已有 PRE 单一 best，跳过（--resume）")
                continue
        base.train_one_fold(0, group, config, sequences, fold_splits,
                            device, excel_logger, writer, ts)

    excel_logger.close()
    writer.close()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f"\n✓ PRE 单一划分基线训练完成。模型目录：{model_root / 'best'}")
    print(f"  Excel 日志：{excel_path.name}\n")


if __name__ == '__main__':
    main()