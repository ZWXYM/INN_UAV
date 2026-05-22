# ekf_estimate.py - EKF（扩展卡尔曼滤波）故障检测脚本（F 组）
#
# 依赖：pip install filterpy numba
# 使用方式：
#   python src/ekf_estimate.py
#   python src/ekf_estimate.py --fold 0
#   python src/ekf_estimate.py --dataset uav_sead

import sys
import os
import argparse
import pickle
import random
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from config_paths import PROJECT_ROOT, MODELS_EKF, MODELS_EKF_SEAD, RESULTS_LOG
from data_loader import (
    load_dataset, get_fold_splits, compute_normalization, apply_normalization,
    SENSOR_OFFSETS, SENSOR_DIMS
)
from metrics import compute_all_metrics
from train_lnn import load_config

# EKF 库
try:
    from filterpy.kalman import KalmanFilter
    import filterpy
except ImportError:
    raise ImportError("filterpy 未安装，请运行：pip install filterpy")

# Numba JIT 加速（可选）
try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("⚠ numba 未安装，EKF Mahalanobis 距离将使用纯 numpy 计算（较慢）")

# ====================== Numba 加速的 Mahalanobis 距离 ======================

if NUMBA_AVAILABLE:
    @njit(cache=True, fastmath=True)
    def mahalanobis_batch_numba(innovations: np.ndarray, S_inv: np.ndarray) -> np.ndarray:
        """
        批量计算马哈拉诺比斯距离，Numba JIT 加速。
        innovations: (T, obs_dim)，每个时间步的滤波残差
        S_inv:       (obs_dim, obs_dim)，创新协方差的逆矩阵（预先计算）
        返回：(T,) 的马哈拉诺比斯距离序列
        """
        T = innovations.shape[0]
        distances = np.empty(T)
        for t in range(T):
            v = innovations[t]
            d = 0.0
            for i in range(len(v)):
                tmp = 0.0
                for j in range(len(v)):
                    tmp += S_inv[i, j] * v[j]
                d += v[i] * tmp
            distances[t] = d ** 0.5
        return distances
else:
    def mahalanobis_batch_numba(innovations: np.ndarray, S_inv: np.ndarray) -> np.ndarray:
        """纯 numpy 实现（numba 不可用时的 fallback）"""
        # innovations: (T, obs_dim)，S_inv: (obs_dim, obs_dim)
        # 计算 sqrt(v^T @ S_inv @ v) 对每个时间步
        intermediate = innovations @ S_inv  # (T, obs_dim)
        distances_sq = (intermediate * innovations).sum(axis=1)  # (T,)
        return np.sqrt(np.maximum(distances_sq, 0.0))

# ====================== EKF 配置与运行 ======================

# EKF 状态向量（6 维）：[x, y, z, vx, vy, vz]（GPS_local 本地坐标系）
STATE_DIM = 6
# 观测量（4 维）：GPS_local 位置 xyz + GPS_global altitude
OBS_DIM = 4


def build_ekf(dt: float, Q: np.ndarray, R: np.ndarray) -> KalmanFilter:
    """
    构建匀速运动 EKF。
    状态转移：位置 = 位置 + 速度 × dt
    x = [x, y, z, vx, vy, vz]

    过程模型矩阵 F（匀速）：
    [[1, 0, 0, dt, 0, 0],
     [0, 1, 0, 0, dt, 0],
     [0, 0, 1, 0,  0, dt],
     [0, 0, 0, 1,  0, 0],
     [0, 0, 0, 0,  1, 0],
     [0, 0, 0, 0,  0, 1]]

    观测矩阵 H（观测 x, y, z, z_global）：
    [[1, 0, 0, 0, 0, 0],
     [0, 1, 0, 0, 0, 0],
     [0, 0, 1, 0, 0, 0],
     [0, 0, 1, 0, 0, 0]]   ← 同时观测本地 z 和全局 altitude
    """
    kf = KalmanFilter(dim_x=STATE_DIM, dim_z=OBS_DIM)

    # 状态转移矩阵（匀速模型）
    kf.F = np.array([
        [1, 0, 0, dt, 0, 0],
        [0, 1, 0, 0, dt, 0],
        [0, 0, 1, 0, 0, dt],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ], dtype=float)

    # 观测矩阵：观测 [x, y, z_local, z_global（近似 z_local）]
    kf.H = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
    ], dtype=float)

    # 过程噪声协方差
    kf.Q = Q.copy()
    # 观测噪声协方差
    kf.R = R.copy()
    # 初始状态协方差（较大，表示不确定）
    kf.P = np.eye(STATE_DIM) * 100.0
    # 初始状态（全零）
    kf.x = np.zeros((STATE_DIM, 1))

    return kf


def run_ekf_on_sequence(seq, Q: np.ndarray, R: np.ndarray,
                        sigma_threshold: float = 3.0) -> dict:
    """
    在单条序列上运行 EKF，返回检测结果。

    使用 GPS_local（位置 xyz + 速度 xyz）和 GPS_global（altitude）。
    检测策略：马哈拉诺比斯距离 > sigma_threshold × 训练集估计标准差 → 故障

    返回：{
        'seq_id': str,
        'timestamps': np.ndarray,
        'distances': np.ndarray,   # 马哈拉诺比斯距离序列
        'probs': np.ndarray,       # 归一化到 [0,1] 的检测概率
        'labels': np.ndarray,      # 真实标签
        'fault_type': str,
    }
    """
    if seq.sync_data is None:
        return None

    # 提取观测量（使用同步数据）
    T = len(seq.sync_data)
    timestamps = seq.sync_timestamps
    labels = seq.sync_labels

    # GPS_local 位置 xyz（槽位 6-8）
    gps_local_pos = seq.sync_data[:, 6:9]  # (T, 3)
    # GPS_global altitude（槽位 21）
    gps_global_alt = seq.sync_data[:, 21:22]  # (T, 1)
    # 拼接观测向量（4 维）
    observations = np.concatenate([gps_local_pos, gps_global_alt], axis=1)  # (T, 4)

    # 初始化 EKF
    dt = 0.04  # 25Hz 同步时间步
    kf = build_ekf(dt, Q, R)

    # 初始化状态（用第一个观测值）
    kf.x[:3, 0] = observations[0, :3]  # 初始位置

    # 运行 EKF，收集创新（innovation = z - H @ x_pred）
    innovations = np.zeros((T, OBS_DIM), dtype=np.float64)
    S_matrices = np.zeros((T, OBS_DIM, OBS_DIM), dtype=np.float64)

    for t in range(T):
        # 更新状态转移矩阵（使用实际时间间隔）
        if t > 0 and timestamps is not None:
            actual_dt = float(timestamps[t] - timestamps[t - 1])
            if actual_dt > 0:
                kf.F[0, 3] = actual_dt
                kf.F[1, 4] = actual_dt
                kf.F[2, 5] = actual_dt

        # 预测步
        kf.predict()

        # 计算创新
        z = observations[t].reshape(-1, 1)
        innov = z - kf.H @ kf.x
        innovations[t] = innov.flatten()

        # 创新协方差 S = H @ P @ H^T + R
        S = kf.H @ kf.P @ kf.H.T + kf.R
        S_matrices[t] = S

        # 更新步
        kf.update(z)

    # 使用全局平均 S 计算 Mahalanobis 距离（简化，实际中可用时变 S）
    S_mean = S_matrices.mean(axis=0)
    try:
        S_inv = np.linalg.inv(S_mean)
    except np.linalg.LinAlgError:
        S_inv = np.linalg.pinv(S_mean)

    # Numba JIT 加速的批量 Mahalanobis 距离计算
    distances = mahalanobis_batch_numba(
        innovations.astype(np.float64), S_inv.astype(np.float64)
    )

    # 将距离转换为检测概率（用 sigma 阈值归一化）
    # 超过 3σ（sigma_threshold）时视为故障
    dist_std = float(np.std(distances))
    if dist_std < 1e-8:
        probs = np.zeros(T)
    else:
        # 用 sigmoid 将距离归一化到 [0,1]，以 sigma_threshold × dist_std 为中点
        center = sigma_threshold * float(np.mean(distances[:max(10, T // 10)]))
        probs = 1.0 / (1.0 + np.exp(-(distances - center) / (dist_std + 1e-8)))

    return {
        'seq_id': seq.seq_id,
        'timestamps': timestamps,
        'distances': distances,
        'probs': probs.astype(np.float32),
        'labels': labels,
        'fault_type': seq.fault_type,
    }


def estimate_ekf_params_from_normal(sequences) -> tuple:
    """
    从训练集的正常飞行段估计 EKF 过程噪声 Q 和观测噪声 R。
    策略：在正常段运行 EKF，收集残差序列，取样本方差构建对角矩阵。
    """
    all_innovations = []

    for seq in sequences:
        if seq.sync_data is None:
            continue

        # 只使用正常飞行段（label=0）
        normal_mask = (seq.sync_labels == 0)
        if normal_mask.sum() < 10:
            continue

        T = len(seq.sync_data)
        normal_indices = np.where(normal_mask)[0]

        # 提取观测量
        gps_local_pos = seq.sync_data[:, 6:9]
        gps_global_alt = seq.sync_data[:, 21:22]
        observations = np.concatenate([gps_local_pos, gps_global_alt], axis=1)

        # 使用默认参数初始化 EKF（Q=I×0.01，R=I×1.0）
        dt = 0.04
        Q_init = np.eye(STATE_DIM) * 0.01
        R_init = np.eye(OBS_DIM) * 1.0
        kf = build_ekf(dt, Q_init, R_init)
        kf.x[:3, 0] = observations[0, :3]

        seq_innovations = []
        for t in range(min(T, len(observations))):
            kf.predict()
            z = observations[t].reshape(-1, 1)
            innov = (z - kf.H @ kf.x).flatten()
            seq_innovations.append(innov)
            kf.update(z)

        if seq_innovations:
            all_innovations.extend(seq_innovations)

    if not all_innovations:
        print("  ⚠ 无法从训练集估计 EKF 参数，使用默认值")
        Q = np.eye(STATE_DIM) * 0.01
        R = np.eye(OBS_DIM) * 1.0
        return Q, R

    all_innov_arr = np.array(all_innovations)  # (N, OBS_DIM)
    innov_var = np.var(all_innov_arr, axis=0)  # (OBS_DIM,)

    # R 对角矩阵（观测噪声方差）
    R = np.diag(innov_var.clip(1e-6, None))

    # Q：过程噪声，设为观测噪声的 1%
    Q = np.eye(STATE_DIM) * (innov_var.mean() * 0.01)
    Q = Q.clip(1e-8, None)

    return Q, R


def estimate_fold_ekf(fold_k: int, sequences, fold_split, config) -> dict:
    """
    单折 EKF 参数估计和评估。
    返回该折的评估指标。
    """
    train_idx, val_idx = fold_split
    train_seqs = [sequences[i] for i in train_idx]
    val_seqs = [sequences[i] for i in val_idx]

    # 从训练集正常段估计参数
    Q, R = estimate_ekf_params_from_normal(train_seqs)

    # 保存 EKF 参数
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    override_root = getattr(config, 'model_root_override', None)
    _ekf_dir = Path(override_root) if override_root else (MODELS_EKF_SEAD if config.dataset == 'uav_sead' else MODELS_EKF)
    _ekf_dir.mkdir(parents=True, exist_ok=True)
    params_path = _ekf_dir / f"ekf_params_{config.dataset}_fold{fold_k}_{ts}.pkl"
    with open(params_path, 'wb') as f:
        pickle.dump({'Q': Q, 'R': R, 'fold_k': fold_k}, f)

    # 在验证集上评估
    norm_params = compute_normalization(train_seqs)
    # EKF 只使用 sync_data，无需复制 events。
    # 直接在 run_ekf_on_sequence 调用时原位传入 norm_params。
    mean = norm_params['mean'].astype(np.float32)
    std  = norm_params['std'].astype(np.float32)

    all_probs, all_labels, all_ts = [], [], []

    for seq in val_seqs:
        # 仅归一化 sync_data（numpy 操作，不创建序列副本）
        if seq.sync_data is not None:
            import copy as _copy
            seq_n = _copy.copy(seq)          # 浅拷贝：共享 events 引用
            seq_n.sync_data = ((seq.sync_data - mean) / std).astype(np.float32)
        else:
            seq_n = seq
        result = run_ekf_on_sequence(seq_n, Q, R, sigma_threshold=config.ekf_sigma)
        if result is None:
            continue
        all_probs.append(result['probs'])
        all_labels.append(result['labels'])
        all_ts.append(result['timestamps'])

    if not all_probs:
        return {'fold_k': fold_k, 'f1': 0.0, 'far_pct': 100.0, 'detection_latency_ms': 9999.0}

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_ts = np.concatenate(all_ts)

    metrics = compute_all_metrics(
        all_labels.astype(int), all_probs, all_ts,
        threshold=0.5
    )
    metrics['fold_k'] = fold_k

    return metrics


def save_ekf_params(params: dict, fold_k: int, config):
    """保存单折 EKF 参数到文件"""
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    _ekf_dir = MODELS_EKF_SEAD if config.dataset == 'uav_sead' else MODELS_EKF
    path = _ekf_dir / f"ekf_params_{config.dataset}_fold{fold_k}_{ts}.pkl"
    with open(path, 'wb') as f:
        pickle.dump(params, f)


# ====================== 主函数 ======================

def main():
    parser = argparse.ArgumentParser(description='EKF 故障检测（F 组）')
    parser.add_argument('--fold', type=int, default=None,
                        help='只处理指定折（0-4）')
    parser.add_argument('--dataset', default=None,
                        help='数据集名称')
    parser.add_argument('--config', default=None,
                        help='配置文件路径')
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else None
    config = load_config(config_path, dataset_hint=args.dataset)
    if args.dataset:
        config.dataset = args.dataset

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    print(f"\n{'=' * 60}")
    print(f"EKF 故障检测（F 组）· 数据集：{config.dataset} · 时间：{ts}")
    print(f"{'=' * 60}\n")

    # 加载数据集
    print("正在加载数据集...")
    sequences = load_dataset(config.dataset, config.parse_workers)
    print(f"✓ 加载完成：{len(sequences)} 条序列")

    fold_splits = get_fold_splits(sequences, n_splits=5, seed=config.seed)

    folds_to_run = [args.fold] if args.fold is not None else list(range(5))

    all_results = {}

    # 使用进程池并行估计各折（5 折相互独立）
    if len(folds_to_run) > 1:
        print(f"使用进程池并行估计 {len(folds_to_run)} 折...")
        max_workers = min(len(folds_to_run), os.cpu_count() or 4)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    estimate_fold_ekf, k, sequences, fold_splits[k], config
                ): k
                for k in folds_to_run
            }
            for future in tqdm(
                    as_completed(futures), total=len(futures), desc="EKF 参数估计"
            ):
                k = futures[future]
                try:
                    result = future.result()
                    all_results[k] = result
                    print(
                        f"  Fold {k}: F1={result['f1']:.4f}, "
                        f"FAR={result['far_pct']:.2f}%, "
                        f"Latency={result['detection_latency_ms']:.1f}ms"
                    )
                except Exception as e:
                    print(f"  Fold {k} 失败：{e}")
    else:
        # 单折
        k = folds_to_run[0]
        result = estimate_fold_ekf(k, sequences, fold_splits[k], config)
        all_results[k] = result

    # 汇总输出
    if all_results:
        f1_list = [v['f1'] for v in all_results.values()]
        far_list = [v['far_pct'] for v in all_results.values()]
        lat_list = [v['detection_latency_ms'] for v in all_results.values()]

        print(f"\n{'=' * 60}")
        print(f"EKF（F 组）5 折汇总结果：")
        print(f"  F1 Score:          {np.mean(f1_list):.4f} ± {np.std(f1_list):.4f}")
        print(f"  False Alarm Rate:  {np.mean(far_list):.2f}% ± {np.std(far_list):.2f}%")
        print(f"  Detection Latency: {np.mean(lat_list):.1f} ± {np.std(lat_list):.1f} ms")
        print(f"{'=' * 60}\n")

        # 保存汇总结果
        _ekf_dir = Path(getattr(config, 'model_root_override', '')) if getattr(config, 'model_root_override', None) else (MODELS_EKF_SEAD if config.dataset == 'uav_sead' else MODELS_EKF)
        _ekf_dir.mkdir(parents=True, exist_ok=True)
        result_path = _ekf_dir / f"ekf_results_summary_{ts}.pkl"
        with open(result_path, 'wb') as f:
            pickle.dump(all_results, f)
        print(f"✓ 汇总结果已保存：{result_path.name}")


if __name__ == '__main__':
    main()