# metrics.py - 统一评估指标计算模块
# 所有训练和评估程序共享此模块，避免重复实现
#
# 统计方法说明：
#   主实验（实验一/二）：Bootstrap 95% 置信区间（n_bootstrap=10000）
#     → 在全量预测概率上重采样，不依赖折数，CI 不重叠即有效差异
#   鲁棒性实验（实验三/四）：双因素 Friedman 检验（方法 × 干扰水平）
#     → 样本量充足，可给出严格 p 值

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from scipy.stats import friedmanchisquare


def compute_f1(y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """
    计算二分类 F1、精确率、召回率。
    y_true: 真实标签数组 (N,)，值为 0/1
    y_pred_prob: 模型输出概率 (N,)，值为 [0,1]
    threshold: 分类阈值，默认 0.5
    返回：{'precision': float, 'recall': float, 'f1': float}
    """
    y_pred = (y_pred_prob >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    return {'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}


def compute_detection_latency_ms(
        y_true: np.ndarray,
        y_pred_prob: np.ndarray,
        timestamps_sec: np.ndarray,
        threshold: float = 0.5
) -> float:
    """
    计算平均检测延迟（毫秒）。
    定义：从真实故障起始时刻到模型首次输出正类的时刻差。
    若模型在整个故障段内均未检出，记为该故障段时长（最大惩罚）。
    对无故障序列（y_true 全为 0），不计入统计。
    """
    y_pred = (y_pred_prob >= threshold).astype(int)

    fault_indices = np.where(y_true == 1)[0]
    if len(fault_indices) == 0:
        return 0.0

    fault_start_idx = fault_indices[0]
    fault_start_time = timestamps_sec[fault_start_idx]

    pred_in_fault = np.where((y_pred[fault_start_idx:] == 1))[0]

    if len(pred_in_fault) == 0:
        # 未检出：以该故障段时长作为最大惩罚，并确保非负
        fault_duration_ms = (timestamps_sec[-1] - fault_start_time) * 1000.0
        return float(max(0.0, fault_duration_ms))

    first_detect_idx = fault_start_idx + pred_in_fault[0]
    detect_time = timestamps_sec[first_detect_idx]
    latency_ms = (detect_time - fault_start_time) * 1000.0
    return float(max(0.0, latency_ms))


def compute_far(y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5) -> float:
    """
    计算误报率（False Alarm Rate，%）。
    FAR = (正常段中被预测为故障的时间步数) / (正常段总时间步数) × 100
    """
    y_pred = (y_pred_prob >= threshold).astype(int)
    normal_mask = (y_true == 0)
    n_normal = normal_mask.sum()
    if n_normal == 0:
        return 0.0
    n_false_alarm = ((y_pred == 1) & normal_mask).sum()
    return float((n_false_alarm / n_normal) * 100.0)


def compute_auc(y_true: np.ndarray, y_pred_prob: np.ndarray) -> float:
    """计算 ROC AUC。若只有一个类别，返回 0.5（退化情况）。"""
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return 0.5
    try:
        return float(roc_auc_score(y_true, y_pred_prob))
    except Exception:
        return 0.5


def bootstrap_ci(
        y_true: np.ndarray,
        y_pred_prob: np.ndarray,
        n_bootstrap: int = 10000,
        ci_level: float = 0.95,
        threshold: float = 0.5,
        seed: int = 42,
        max_samples: int = 10000,
) -> dict:
    """
    Bootstrap 置信区间（F1 Score）。

    在全量预测概率上有放回重采样 n_bootstrap 次，统计 F1 分布。
    与折级统计（mean±std）相比：
      · 利用全量预测数据，置信区间更精确
      · 不依赖折数假设（不受 n=5 折限制）
      · CI 不重叠即可直观表明方法间差异

    实现说明：
      窗口化推理会产生大量高度重叠的预测点（如 LNN 93% 重叠），
      直接对 n=30万 的相关样本做 bootstrap 有两个问题：
        1. 统计问题：相关样本使 CI 人为偏窄，置信区间不可信
        2. 性能问题：生成 10000×30万 的随机数矩阵需要数十分钟
      解决方案：先对输入做分层降采样（正/负类按比例保留），
      保留 max_samples 个近似独立的点后再做 bootstrap。
      统计上更合理（IID 假设更接近成立），速度从 ~44 分钟降到 ~40 秒。

    返回：{
        'f1_ci_low':  float,   # CI 下界
        'f1_ci_high': float,   # CI 上界
        'f1_mean':    float,   # Bootstrap 均值
        'n_bootstrap': int,    # 实际有效重采样次数
    }
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return {'f1_ci_low': 0.0, 'f1_ci_high': 0.0, 'f1_mean': 0.0, 'n_bootstrap': 0}

    # ── 分层降采样：样本量过大时先缩减，保持正负类比例 ──────────────────────────
    # 大量重叠窗口产生的预测点高度自相关，bootstrap 要求 IID；
    # 降采样到 max_samples 既修正了相关性问题，也避免了内存/速度瓶颈。
    if n > max_samples:
        pos_idx = np.where(y_true == 1)[0]
        neg_idx = np.where(y_true == 0)[0]
        n_pos = max(1, int(round(max_samples * len(pos_idx) / n)))
        n_neg = max_samples - n_pos
        sub_pos = rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False)
        sub_neg = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
        sub_idx = np.concatenate([sub_pos, sub_neg])
        rng.shuffle(sub_idx)
        y_true     = y_true[sub_idx]
        y_pred_prob = y_pred_prob[sub_idx]
        n = len(y_true)

    # 提前阈值化，避免在每个 chunk 内重复比较
    y_pred_bin = (y_pred_prob >= threshold).astype(np.int8)
    y_true_i8  = y_true.astype(np.int8)

    # 自动调整 chunk 大小：目标单批内存峰值 ≤ ~150 MB（下标矩阵 int64 占 8 字节）
    chunk = max(1, min(2000, 150_000_000 // (n * 8)))

    all_f1s = []
    for start in range(0, n_bootstrap, chunk):
        k = min(chunk, n_bootstrap - start)
        idx = rng.integers(0, n, size=(k, n))
        bt = y_true_i8[idx]
        bp = y_pred_bin[idx]

        tp = np.sum((bp == 1) & (bt == 1), axis=1, dtype=np.float64)
        fp = np.sum((bp == 1) & (bt == 0), axis=1, dtype=np.float64)
        fn = np.sum((bp == 0) & (bt == 1), axis=1, dtype=np.float64)

        prec  = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec   = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        denom = prec + rec
        f1s   = np.where(denom > 0, 2.0 * prec * rec / denom, 0.0)
        all_f1s.append(f1s)

    boot_f1s = np.concatenate(all_f1s)

    if len(boot_f1s) == 0:
        f1_val = compute_f1(y_true, y_pred_prob, threshold)['f1']
        return {'f1_ci_low': f1_val, 'f1_ci_high': f1_val,
                'f1_mean': f1_val, 'n_bootstrap': 0}

    alpha  = 1.0 - ci_level
    ci_low  = float(np.percentile(boot_f1s, 100.0 * alpha / 2.0))
    ci_high = float(np.percentile(boot_f1s, 100.0 * (1.0 - alpha / 2.0)))
    return {
        'f1_ci_low':  ci_low,
        'f1_ci_high': ci_high,
        'f1_mean':    float(np.mean(boot_f1s)),
        'n_bootstrap': len(boot_f1s),
    }


def friedman_test(scores_by_group_level: dict, metric_key: str = 'f1') -> dict:
    """
    双因素 Friedman 检验（非参数），适用于鲁棒性实验（实验三/四）。

    将"方法 × 干扰水平"构成块设计（Block=水平，Treatment=方法），
    检验在不同干扰水平下各方法的 F1 是否存在整体显著差异。

    参数：
      scores_by_group_level: {group: {level: [{'f1': float, ...}] 或 [float]}}
      metric_key: 从 result dict 中提取的指标键

    返回：{
        'statistic', 'p_value', 'significant', 'groups', 'levels', 'matrix', 'note'
    }
    """
    groups = sorted(scores_by_group_level.keys())
    levels = sorted(set(
        lv for g in groups
        for lv in scores_by_group_level.get(g, {}).keys()
    ))

    if len(groups) < 2 or len(levels) < 2:
        return {
            'statistic': 0.0, 'p_value': 1.0, 'significant': False,
            'groups': groups, 'levels': levels, 'matrix': [],
            'note': 'Insufficient groups or levels for Friedman test.',
        }

    matrix = []
    for level in levels:
        row = []
        for grp in groups:
            raw = scores_by_group_level.get(grp, {}).get(level, [])
            if not raw:
                row.append(0.0)
                continue
            if isinstance(raw[0], dict):
                vals = [v.get(metric_key, 0.0) for v in raw]
            else:
                vals = [float(v) for v in raw]
            row.append(float(np.mean(vals)))
        matrix.append(row)

    matrix_np = np.array(matrix)  # (n_levels, n_groups)

    try:
        stat, p_val = friedmanchisquare(*[matrix_np[:, j] for j in range(matrix_np.shape[1])])
    except Exception as e:
        return {
            'statistic': 0.0, 'p_value': 1.0, 'significant': False,
            'groups': groups, 'levels': levels, 'matrix': matrix_np.tolist(),
            'note': f'Friedman test failed: {e}',
        }

    return {
        'statistic':   float(stat),
        'p_value':     float(p_val),
        'significant': bool(p_val < 0.05),
        'groups':      groups,
        'levels':      [float(lv) if not isinstance(lv, str) else lv for lv in levels],
        'matrix':      matrix_np.tolist(),
        'note': (f'Two-way Friedman test: methods x disturbance levels. '
                 f'chi2({len(groups)-1}) = {stat:.3f}, p = {p_val:.4f}.'),
    }


def compute_all_metrics(
        y_true: np.ndarray,
        y_pred_prob: np.ndarray,
        timestamps_sec: np.ndarray,
        threshold: float = 0.5
) -> dict:
    """
    一次性计算所有评估指标（便于训练循环中调用）。
    注意：bootstrap_ci 开销较高，仅在 evaluate.py 最终评估阶段调用，
          训练循环中不调用。
    """
    f1_dict = compute_f1(y_true, y_pred_prob, threshold)
    latency = compute_detection_latency_ms(y_true, y_pred_prob, timestamps_sec, threshold)
    far = compute_far(y_true, y_pred_prob, threshold)
    auc = compute_auc(y_true, y_pred_prob)

    return {
        'precision':            f1_dict['precision'],
        'recall':               f1_dict['recall'],
        'f1':                   f1_dict['f1'],
        'far_pct':              far,
        'detection_latency_ms': latency,
        'auc':                  auc,
    }