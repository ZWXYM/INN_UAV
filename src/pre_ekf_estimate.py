# pre_ekf_estimate.py - 单一划分版 EKF 参数估计与验证（F 组）

import argparse
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))

import ekf_estimate as base
from config_paths import PROJECT_ROOT
from data_loader import load_dataset
from train_lnn import load_config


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


def main():
    parser = argparse.ArgumentParser(description='单一划分版 EKF 故障检测（F 组）')
    parser.add_argument('--dataset', default=None)
    parser.add_argument('--config', default=None)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else None
    config = load_config(config_path, dataset_hint=args.dataset)
    if args.dataset:
        config.dataset = args.dataset

    ts = datetime.now().strftime('%Y%m%d_%H%M%S') + '_pre_single'
    print(f"\n{'=' * 60}")
    print(f"PRE 单一划分 EKF · 数据集：{config.dataset} · 时间：{ts}")
    print(f"{'=' * 60}\n")

    print('正在加载数据集...')
    sequences = load_dataset(config.dataset, config.parse_workers)
    print(f"✓ 加载完成：{len(sequences)} 条序列")

    fold_splits = make_single_split(sequences, args.val_ratio, config.seed)
    train_idx, val_idx = fold_splits[0]
    print(f"✓ 单一划分完成：训练 {len(train_idx)} 条，验证 {len(val_idx)} 条")

    model_root = PROJECT_ROOT / 'models' / ('pre_ekf_sead' if config.dataset == 'uav_sead' else 'pre_ekf')
    model_root.mkdir(parents=True, exist_ok=True)
    config.model_root_override = str(model_root)

    result = base.estimate_fold_ekf(0, sequences, fold_splits[0], config)
    print(f"  PRE EKF: F1={result['f1']:.4f}, FAR={result['far_pct']:.2f}%, "
          f"Latency={result['detection_latency_ms']:.1f}ms")

    result_path = model_root / f"ekf_results_summary_{config.dataset}_{ts}.pkl"
    with open(result_path, 'wb') as f:
        pickle.dump({0: result}, f)
    print(f"✓ PRE EKF 结果已保存：{result_path.name}")


if __name__ == '__main__':
    main()
