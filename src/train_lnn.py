# train_lnn.py - LNN（CfC）模型训练脚本，对应 A 组（LNN-Raw）和 C 组（LNN-UniformΔt）
#
# 依赖：pip install torch ncps pandas numpy scikit-learn
#              matplotlib tensorboard openpyxl tqdm pyyaml scipy
#
# 使用方式：
#   python src/train_lnn.py                      # A + C，全部 5 折（默认）
#   python src/train_lnn.py --group A            # 只训练 A 组
#   python src/train_lnn.py --fold 0             # 只跑第 0 折（快速验证）
#   python src/train_lnn.py --resume             # 断点续训
#   python src/train_lnn.py --dataset uav_sead   # 阶段二
#
# ── 修改说明（v2）────────────────────────────────────────────────────────────
# 1. 损失函数：weighted_bce → focal_loss
#      原因：加权 BCE 在小验证集 + 高不平衡比场景下诱导"预测全正常"退化解；
#            Focal Loss 通过 (1-pt)^gamma 自动降低易分类样本的权重，
#            迫使模型持续关注少数故障样本，避免 F1 在 epoch 10 后坍塌。
# 2. 最优模型评定：单一 val_f1 → 综合评分 composite_score
#      composite = F1 − far_weight × (FAR/100)
#      附加硬条件：recall < min_recall_threshold 时直接拒绝（退化解检测）
# 3. 早停机制：patience on F1 → 滑动窗口平均 composite + Warmup + 最小改善阈值
#      - es_warmup_epochs：前 N 个 epoch 不触发早停（给模型足够预热时间）
#      - es_smoothing_window：对近 N 个 epoch 的 composite 取均值，过滤噪声
#      - es_min_delta：平滑分必须提升至少 delta 才算有效改善
#      - 发现新最优模型时自动重置 patience
# 4. TensorBoard：新增 Recall / AUC / Composite 曲线
# 5. Excel 日志：新增 Val_AUC / Composite_Score 列
# ────────────────────────────────────────────────────────────────────────────

# ── TensorFlow / Keras 警告抑制（必须在所有 import 之前）────────────────────
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_KERAS'] = '1'
import warnings

warnings.filterwarnings('ignore', category=DeprecationWarning)
import logging as _logging

for _n in ('tensorflow', 'tensorflow_core', 'absl', 'absl-py', 'keras'):
    _logging.getLogger(_n).setLevel(_logging.FATAL)
    _logging.getLogger(_n).propagate = False
# ────────────────────────────────────────────────────────────────────────────
import sys
import argparse
import json
import pickle
import random
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml
import openpyxl
from openpyxl.styles import PatternFill, Font

sys.path.insert(0, str(Path(__file__).parent))

from config_paths import (
    PROJECT_ROOT, PROCESSED_DIR, MODELS_LNN, MODELS_LNN_SEAD, RESULTS_LOG
)
from data_loader import (
    load_dataset, get_fold_splits, compute_normalization, apply_normalization,
    TOTAL_FEATURE_DIM, SENSOR_OFFSETS, SENSOR_DIMS,
)
from metrics import compute_all_metrics

try:
    from ncps.torch import CfC
except ImportError:
    raise ImportError("ncps 包未安装，请运行：pip install ncps")


# ====================== 损失函数 ======================

def focal_loss(pred: torch.Tensor, target: torch.Tensor,
               alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """
    Focal Loss，适用于已过 sigmoid 的概率输出（如 LNN / GRU-D / Time2Vec Transformer）。

    设计原理：
      - 标准 BCE：对所有样本平等惩罚，在极不平衡数据中梯度被多数类主导
      - Focal：通过 (1-pt)^gamma 因子，让"容易预测正确"的样本贡献极小梯度，
               把训练注意力集中在"难样本"（通常即少数故障帧）上
      - alpha_t：额外的类别平衡权重，独立于 (1-pt)^gamma 之外

    参数：
      pred   : [B, W] 或 [N]，已 sigmoid 的概率值 ∈ (0, 1)
      target : 同形状，0/1 标签
      alpha  : 正类（故障）平衡权重，典型值 0.25；
               注意 alpha 对 正类，1-alpha 对 负类
      gamma  : 聚焦指数，gamma=0 退化为加权 BCE，典型值 2.0

    返回：标量 loss
    """
    pred = pred.clamp(1e-7, 1.0 - 1e-7)                          # 数值稳定
    bce  = -(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred))
    pt   = torch.where(target == 1, pred, 1.0 - pred)            # 预测正确的概率
    alpha_t = torch.where(target == 1,
                          torch.full_like(target, alpha),
                          torch.full_like(target, 1.0 - alpha))
    loss = alpha_t * (1.0 - pt) ** gamma * bce
    return loss.mean()


def focal_loss_with_logits(logits: torch.Tensor, target: torch.Tensor,
                            alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """
    Focal Loss，适用于输出 logits（未过 sigmoid）的模型（如 LSTM / GRU / Transformer）。

    与 focal_loss 的唯一区别是用 binary_cross_entropy_with_logits 计算 BCE，
    数值更稳定（log-sum-exp trick 避免下溢/上溢）。

    参数：
      logits : [B, W] 或 [N]，模型原始输出（无 sigmoid）
      target : 同形状，0/1 标签
      alpha  : 正类平衡权重，同 focal_loss
      gamma  : 聚焦指数，同 focal_loss
    """
    p    = torch.sigmoid(logits).clamp(1e-7, 1.0 - 1e-7)
    bce  = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
    pt   = torch.where(target == 1, p, 1.0 - p)
    alpha_t = torch.where(target == 1,
                          torch.full_like(target, alpha),
                          torch.full_like(target, 1.0 - alpha))
    loss = alpha_t * (1.0 - pt) ** gamma * bce
    return loss.mean()


# ====================== 综合评分 ======================

def compute_composite_score(f1: float, recall: float, far_pct: float,
                             far_weight: float = 0.3,
                             min_recall: float = 0.15,
                             max_far: float = None) -> float:
    """
    综合评分，同时惩罚高 FAR，并拒绝 Recall 极低或 FAR 超限的退化解。

    公式：
      composite = F1 - far_weight × (FAR / 100)

    退化解检测：
      - recall < min_recall：返回 -1.0
      - max_far 不为 None 且 FAR > max_far：返回 -1.0

    参数：
      f1          : val F1，∈ [0,1]
      recall      : val Recall，∈ [0,1]
      far_pct     : val FAR，百分比形式，∈ [0,100]
      far_weight  : FAR 惩罚系数
      min_recall  : 低于此值视为低召回退化解
      max_far     : FAR 硬门槛；None 表示不启用

    返回：综合评分，越高越好；退化解返回 -1.0
    """
    if recall < min_recall:
        return -1.0
    if max_far is not None and far_pct > max_far:
        return -1.0
    return float(f1 - far_weight * (far_pct / 100.0))


# ====================== 配置加载 ======================

def load_config(config_path: Path = None, dataset_hint: str = None) -> SimpleNamespace:
    """
    加载并解析配置文件，返回命名空间对象。

    自动选择逻辑（当 config_path 未指定时）：
      --dataset uav_sead → 优先使用 config_sead.yaml
      --dataset alfa     → 优先使用 config_alfa.yaml
      以上文件不存在时  → 回退到 config.yaml
    """
    if config_path is None:
        root = PROJECT_ROOT
        if dataset_hint == 'uav_sead':
            candidate = root / 'config_sead.yaml'
        else:
            candidate = root / 'config_alfa.yaml'
        config_path = candidate if candidate.exists() else root / 'config.yaml'

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    config = SimpleNamespace(**cfg)

    defaults = {
        'use_compile':            True,
        'grad_accum_steps':       1,
        'parse_workers':          0,
        'multi_gpu_folds':        True,
        'num_workers':            4,
        'pin_memory':             True,
        # ── Focal Loss 参数 ──────────────────────────────
        'focal_alpha':            0.25,   # 正类（故障）平衡权重
        'focal_gamma':            2.0,    # 聚焦指数
        # ── 综合评分参数 ─────────────────────────────────
        'composite_far_weight':   0.3,    # FAR 惩罚系数
        'min_recall_threshold':   0.15,   # 低于此 recall 视为退化解
        'max_far_threshold':      None,   # FAR 硬门槛；None 表示关闭
        'smooth_only_valid_scores': True, # 平滑早停只统计有效 epoch
        # ── A/C 组 LNN 稳健化参数 ─────────────────────────
        'lnn_units':              64,
        'lnn_dropout':            0.0,
        'learning_rate_lnn':      None,
        'focal_alpha_lnn':        None,
        'lnn_use_time_window':    False,  # 按真实时间秒数切窗，而不是固定事件数切窗
        'lnn_window_sec':         None,
        'lnn_time_stride_sec':    None,
        'lnn_max_events_per_window': None,
        'lnn_min_events_per_window': 8,
        'lnn_add_observed_mask':  False,  # 给 LNN 显式输入 22 维观测 mask
        'lnn_add_sensor_id':      False,  # 给 LNN 显式输入传感器 one-hot
        'lnn_dt_clip_sec':        None,   # 裁剪极端 Δt，避免 CfC 状态被长间隔冲坏
        'lnn_dt_scale':           1.0,
        'lnn_gps_aug_dropout_rate': 0.0, # 训练时随机丢弃 GPS 包（0=关闭；0.3=A+aug 变体）
        'lnn_gps_sensor_id':      1,     # GPS sensor_id（ALFA/SEAD 均为 1）
        'enable_threshold_sweep': False,
        'threshold_sweep_min':    0.10,
        'threshold_sweep_max':    0.90,
        'threshold_sweep_steps':  17,
        # ── 早停参数 ─────────────────────────────────────
        'es_smoothing_window':    5,      # 滑动均值窗口大小（epoch 数）
        'es_warmup_epochs':       15,     # 前 N 个 epoch 不触发早停
        'es_min_delta':           0.001,  # 平滑分必须提升至少此值才算有效改善
    }
    for k, v in defaults.items():
        if not hasattr(config, k):
            setattr(config, k, v)

    return config


# ====================== 性能初始化 ======================

def setup_performance(config, device_id: int = None) -> torch.device:
    """统一设置随机种子与性能相关全局参数。"""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    if device_id is not None:
        device = torch.device(f'cuda:{device_id}')
    elif config.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if not torch.cuda.is_available():
            print("⚠ 未检测到 GPU，已切换至 CPU。预计训练耗时约 3-5 小时。")
    else:
        device = torch.device(config.device)

    if device.type == 'cuda':
        n_gpu = torch.cuda.device_count()
        for i in range(n_gpu):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}（显存 {props.total_memory // 1024 ** 2} MB）")

    return device


def setup_performance_for_process(seed: int) -> None:
    """多进程子进程中设置随机种子（fold 偏移保证折间随机性）"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def maybe_compile_model(model: nn.Module, config, is_lnn: bool = False) -> nn.Module:
    """
    若 PyTorch 版本支持且 GPU 可用，编译模型以加速推理与训练。

    注意：ncps CfC 内部使用 Python 级 for 循环遍历时间步，
    torch.compile 在追踪该循环时会因形状不兼容而崩溃，
    因此 LNN 模型（is_lnn=True）跳过编译。
    """
    if is_lnn:
        return model

    if config.use_compile and hasattr(torch, 'compile') and torch.cuda.is_available():
        try:
            compiled = torch.compile(model, mode='reduce-overhead', dynamic=True)
            print("  ✓ torch.compile 已启用（dynamic=True）")
            return compiled
        except Exception as e:
            print(f"  ⚠ torch.compile 失败（{e}），使用原始模型继续")
    return model



def unwrap_compiled_model(model: nn.Module) -> nn.Module:
    """
    返回 torch.compile 包装前的原始模型。

    PyTorch 2.x 的 torch.compile 可能把模型包装成 OptimizedModule，
    其 state_dict 键名会带 `_orig_mod.` 前缀。评估脚本通常创建的是未编译
    的普通模型；保存时统一取原始模型，可避免 evaluate.py 加载时报
    Missing key / Unexpected key。
    """
    return getattr(model, '_orig_mod', model)


def get_model_state_dict(model: nn.Module) -> dict:
    """保存 checkpoint 时使用：始终导出未编译模型的 state_dict。"""
    return unwrap_compiled_model(model).state_dict()


def load_model_state_dict_safely(model: nn.Module, state_dict: dict, strict: bool = True):
    """
    断点续训时使用：兼容普通模型 state_dict 与 torch.compile 包装模型。
    新 checkpoint 保存的是未编译模型键名；若当前 model 已被 compile 包装，
    直接 load 可能失败，因此回退到 model._orig_mod.load_state_dict。
    """
    try:
        return model.load_state_dict(state_dict, strict=strict)
    except RuntimeError:
        if hasattr(model, '_orig_mod'):
            return model._orig_mod.load_state_dict(state_dict, strict=strict)
        raise


def _worker_init_fn(worker_id: int) -> None:
    """DataLoader worker 初始化：抑制 TF/Keras 警告。"""
    import os, warnings, logging
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    os.environ['TF_KERAS'] = '1'
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    for name in ('tensorflow', 'tensorflow_core', 'absl', 'absl-py', 'keras'):
        logging.getLogger(name).setLevel(logging.FATAL)
        logging.getLogger(name).propagate = False



# ====================== LNN 输入增强与阈值选择 ======================

def get_lnn_input_dim(config) -> int:
    """
    根据配置计算 A/C 组 LNN 的实际输入维度。

    维度构成（按拼接顺序）：
      22  latest_state / 稀疏特征（始终存在）
      +22 observed_mask     （lnn_add_observed_mask=true）
      +22 age_since_update  （lnn_add_age_since_update=true）
      + 7 sensor_one_hot    （lnn_add_sensor_id=true）
    """
    dim = TOTAL_FEATURE_DIM
    if getattr(config, 'lnn_add_observed_mask', False):
        dim += TOTAL_FEATURE_DIM
    if getattr(config, 'lnn_add_age_since_update', False):
        dim += TOTAL_FEATURE_DIM
    if getattr(config, 'lnn_add_sensor_id', False):
        dim += (max(SENSOR_DIMS.keys()) + 1)
    return dim


def get_lnn_dataset_kwargs(config) -> dict:
    """
    A/C 组专用数据集参数，集中保证训练/验证/评估一致。

    新增参数：
      use_latest_state      → 将稀疏事件特征替换为全传感器累积最新状态
      add_age_since_update  → 追加每个特征维度距上次更新的归一化秒数（22 维）
      age_max_sec           → age 归一化基准（默认等于 lnn_window_sec）
    """
    window_sec = getattr(config, 'lnn_window_sec', 8.0)
    return {
        'use_time_window': bool(getattr(config, 'lnn_use_time_window', False)),
        'time_window_sec': window_sec,
        'time_stride_sec': getattr(config, 'lnn_time_stride_sec', None),
        'max_events_per_window': getattr(config, 'lnn_max_events_per_window', None),
        'min_events_per_window': getattr(config, 'lnn_min_events_per_window', 8),
        'add_observed_mask': bool(getattr(config, 'lnn_add_observed_mask', False)),
        'add_age_since_update': bool(getattr(config, 'lnn_add_age_since_update', False)),
        'age_max_sec': float(getattr(config, 'lnn_age_max_sec', window_sec or 8.0)),
        'use_latest_state': bool(getattr(config, 'lnn_use_latest_state', False)),
        'lookback_events': int(getattr(config, 'lnn_lookback_events', 0)),
        'add_sensor_id': bool(getattr(config, 'lnn_add_sensor_id', False)),
        'dt_clip_sec': getattr(config, 'lnn_dt_clip_sec', None),
        'dt_scale': float(getattr(config, 'lnn_dt_scale', 1.0)),
        'gps_aug_dropout': float(getattr(config, 'lnn_gps_aug_dropout_rate', 0.0)),
        'gps_sensor_id':   int(getattr(config, 'lnn_gps_sensor_id', 1)),
    }


def choose_threshold_by_composite(labels: np.ndarray, probs: np.ndarray, timestamps: np.ndarray,
                                  config, far_weight: float, min_recall: float, max_far):
    """
    在验证集上扫描阈值，选择 composite 最好的阈值。
    只用于 A/C 组训练与评估一致化，防止 LNN 概率校准偏低时被固定 0.5 阈值误伤。
    """
    base_threshold = float(getattr(config, 'fault_threshold', 0.5))
    if not getattr(config, 'enable_threshold_sweep', False):
        metrics = compute_all_metrics(labels.astype(int), probs, timestamps, threshold=base_threshold)
        composite = compute_composite_score(
            metrics['f1'], metrics['recall'], metrics['far_pct'],
            far_weight=far_weight, min_recall=min_recall, max_far=max_far
        )
        return base_threshold, metrics, composite

    t_min = float(getattr(config, 'threshold_sweep_min', 0.10))
    t_max = float(getattr(config, 'threshold_sweep_max', 0.90))
    steps = int(getattr(config, 'threshold_sweep_steps', 17))
    thresholds = np.linspace(t_min, t_max, max(2, steps))

    best = None
    for th in thresholds:
        metrics = compute_all_metrics(labels.astype(int), probs, timestamps, threshold=float(th))
        comp = compute_composite_score(
            metrics['f1'], metrics['recall'], metrics['far_pct'],
            far_weight=far_weight, min_recall=min_recall, max_far=max_far
        )
        # 主排序：composite；并列时倾向更高 recall，再倾向更低 FAR
        key = (comp, metrics.get('recall', 0.0), -metrics.get('far_pct', 0.0))
        if best is None or key > best[0]:
            best = (key, float(th), metrics, comp)
    return best[1], best[2], best[3]

# ====================== LNN 模型定义 ======================

class LNNModel(nn.Module):
    """
    CfC（Closed-form Continuous-time）故障检测模型。

    A 组（LNN-Raw）：timespans 传入真实 Δt（各传感器实际时间间隔，秒）
    C 组（LNN-UniformΔt）：timespans 传入窗口内均匀 Δt（消融真实不规则时间间隔）

    ┌─ ncps 1.0.x timespans bug 说明 ────────────────────────────────────────┐
    │ ncps CfC(batch_first=True) 内部把 timespans[B,W] 转置为 [W,B]，        │
    │ 再用 timespans[t] 切出 [B]（1D）传入 cfc_cell，广播失败。               │
    │ 修复：绕过 CfC 的 timespans 处理，直接调用 rnn_cell，                   │
    │       手动将每步 delta_t 切片为 [B,1] 再传入。                          │
    └────────────────────────────────────────────────────────────────────────┘
    """

    def __init__(self, input_dim: int, units: int = 64, dropout: float = 0.0):
        super().__init__()
        self.units = units
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.cfc = CfC(
            input_size=input_dim,
            units=units,
            proj_size=1,
            return_sequences=True,
            batch_first=True,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        """
        x       : [B, W, C]   特征序列
        delta_t : [B, W]      时间间隔（秒）
        return  : [B, W, 1]   故障概率序列（已过 sigmoid）
        """
        delta_t = delta_t.to(dtype=x.dtype)
        x = self.input_dropout(self.input_norm(x))
        B, W, _ = x.shape
        h = torch.zeros(B, self.units, device=x.device, dtype=x.dtype)

        outputs = []
        for t in range(W):
            x_t  = x[:, t, :]
            ts_t = delta_t[:, t].unsqueeze(-1)      # [B] → [B,1]  ← 核心修复
            h_out, h = self.cfc.rnn_cell(x_t, h, ts_t)
            out_t = self.cfc.fc(h_out)              # [B, 1]
            outputs.append(out_t)

        output = torch.stack(outputs, dim=1)        # [B, W, 1]
        return self.sigmoid(output)


# ====================== 数据集与 DataLoader ======================

class AsyncSensorDataset(Dataset):
    """
    异步传感器事件序列数据集（A/C/H 组）。

    新增两类对 A 组更友好的能力：
      1) time-window mode：按真实秒数切窗，再从窗口内均匀抽样固定数量事件，
         让 LNN 和同步基线看到接近的时间上下文，而不是只看 200 个短时事件。
      2) input augmentation：可追加 observed_mask 与 sensor one-hot，显式告诉 LNN
         哪些槽位是真实观测、当前事件来自哪个传感器。

    默认参数保持旧行为；train_baselines.py 的 H 组未传这些参数时不会被影响。
    """

    def __init__(self, sequences, window_size: int, window_stride: int,
                 group: str = 'A', constant_dt: float = 0.04,
                 norm_params: dict = None,
                 use_time_window: bool = False,
                 time_window_sec: float = None,
                 time_stride_sec: float = None,
                 max_events_per_window: int = None,
                 min_events_per_window: int = 8,
                 add_observed_mask: bool = False,
                 add_age_since_update: bool = False,
                 age_max_sec: float = 8.0,
                 use_latest_state: bool = False,
                 lookback_events: int = 0,
                 add_sensor_id: bool = False,
                 dt_clip_sec: float = None,
                 dt_scale: float = 1.0,
                 gps_aug_dropout: float = 0.0,
                 gps_sensor_id: int = 1):
        self.group       = group
        self.constant_dt = constant_dt
        self.window_size = int(max_events_per_window or window_size)
        self.index_stride = window_stride
        self.sequences   = sequences
        self.use_time_window = bool(use_time_window and time_window_sec is not None and time_window_sec > 0)
        self.time_window_sec = float(time_window_sec) if time_window_sec is not None else None
        self.time_stride_sec = float(time_stride_sec) if time_stride_sec is not None else None
        self.min_events_per_window = int(max(1, min_events_per_window))
        self.add_observed_mask     = add_observed_mask
        self.add_age_since_update  = add_age_since_update
        self.age_max_sec           = float(age_max_sec) if age_max_sec and age_max_sec > 0 else 8.0
        self.use_latest_state      = use_latest_state
        self.lookback_events       = int(max(0, lookback_events))
        self.add_sensor_id         = add_sensor_id
        self.sensor_id_dim         = max(SENSOR_DIMS.keys()) + 1
        self.dt_clip_sec           = dt_clip_sec
        self.dt_scale              = float(dt_scale)
        self.gps_aug_dropout       = float(gps_aug_dropout)  # 训练时 GPS 丢包增强比例
        self.gps_sensor_id         = int(gps_sensor_id)

        if norm_params is not None:
            self.norm_mean = norm_params['mean'].astype(np.float32)
            self.norm_std  = norm_params['std'].astype(np.float32)
        else:
            self.norm_mean = self.norm_std = None

        self.index = []
        for seq_idx, seq in enumerate(sequences):
            timestamps_all = self._timestamps_for_seq(seq)
            N = len(timestamps_all)
            if N < self.min_events_per_window:
                continue

            if self.use_time_window:
                t0 = float(timestamps_all[0])
                t1 = float(timestamps_all[-1])
                if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
                    continue
                stride_sec = self.time_stride_sec or max(self.time_window_sec / 4.0, 1e-3)
                cur = t0
                added = 0
                while cur + self.time_window_sec <= t1 + 1e-6:
                    s = int(np.searchsorted(timestamps_all, cur, side='left'))
                    e = int(np.searchsorted(timestamps_all, cur + self.time_window_sec, side='right'))
                    if e - s >= self.min_events_per_window:
                        self.index.append((seq_idx, s, e))
                        added += 1
                    cur += stride_sec
                # 对极短序列做一次兜底，避免整条序列被完全丢弃。
                if added == 0 and N >= self.min_events_per_window:
                    self.index.append((seq_idx, 0, N))
            else:
                if N < self.window_size:
                    continue
                for start in range(0, N - self.window_size + 1, window_stride):
                    self.index.append((seq_idx, start, start + self.window_size))

    def _timestamps_for_seq(self, seq):
        if seq.has_columnar_events:
            return seq.event_timestamps.astype(np.float64)
        return np.asarray([float(e['timestamp']) for e in seq.events], dtype=np.float64)

    def __len__(self):
        return len(self.index)

    def _select_indices(self, start: int, end: int) -> np.ndarray:
        n = max(0, end - start)
        if n <= 0:
            return np.full(self.window_size, start, dtype=np.int64)
        if n >= self.window_size:
            return np.linspace(start, end - 1, self.window_size).round().astype(np.int64)
        base = np.arange(start, end, dtype=np.int64)
        pad = np.full(self.window_size - n, end - 1, dtype=np.int64)
        return np.concatenate([base, pad])

    def _augment_features(self, features: np.ndarray, sensor_ids: np.ndarray,
                          age: np.ndarray = None) -> np.ndarray:
        """
        拼接可选的辅助特征通道：
          1. observed_mask   (22 dims)  — 当前事件真实更新了哪些槽位
          2. age_since_update(22 dims)  — 各特征距上次更新的归一化秒数 [0,1]
          3. sensor_one_hot  ( 7 dims)  — 当前事件来自哪个传感器
        """
        pieces = [features.astype(np.float32, copy=False)]
        W = features.shape[0]
        if self.add_observed_mask:
            obs = np.zeros((W, TOTAL_FEATURE_DIM), dtype=np.float32)
            for i, sid in enumerate(sensor_ids.astype(int)):
                if sid in SENSOR_OFFSETS:
                    off = SENSOR_OFFSETS[sid]
                    dim = SENSOR_DIMS[sid]
                    obs[i, off:off + dim] = 1.0
            pieces.append(obs)
        if self.add_age_since_update and age is not None:
            pieces.append(age.astype(np.float32))
        if self.add_sensor_id:
            onehot = np.zeros((W, self.sensor_id_dim), dtype=np.float32)
            valid  = (sensor_ids >= 0) & (sensor_ids < self.sensor_id_dim)
            onehot[np.arange(W)[valid], sensor_ids[valid].astype(int)] = 1.0
            pieces.append(onehot)
        return np.concatenate(pieces, axis=1).astype(np.float32)

    def __getitem__(self, idx):
        seq_idx, start, end = self.index[idx]
        seq = self.sequences[seq_idx]
        sel = self._select_indices(start, end)
        W   = self.window_size

        if seq.has_columnar_events:
            features   = seq.event_features[sel].copy().astype(np.float32)
            labels     = seq.event_labels[sel].astype(np.float32)
            timestamps = seq.event_timestamps[sel].astype(np.float32)
            sensor_ids = seq.event_sensor_ids[sel].astype(np.int64)
            if self.norm_mean is not None:
                features = (features - self.norm_mean) / self.norm_std
        else:
            evs        = [seq.events[int(i)] for i in sel]
            features   = np.zeros((W, TOTAL_FEATURE_DIM), dtype=np.float32)
            labels     = np.zeros(W, dtype=np.float32)
            timestamps = np.zeros(W, dtype=np.float32)
            sensor_ids = np.zeros(W, dtype=np.int64)
            for i, event in enumerate(evs):
                sid    = int(event['sensor_id'])
                offset = SENSOR_OFFSETS[sid]
                dim    = SENSOR_DIMS[sid]
                feat   = event['features'].astype(np.float32)
                if self.norm_mean is not None:
                    feat = (feat - self.norm_mean[offset:offset + dim]) / self.norm_std[offset:offset + dim]
                features[i, offset:offset + dim] = feat
                labels[i]      = float(event.get('label', 0))
                timestamps[i]  = float(event['timestamp'])
                sensor_ids[i]  = sid

        # ── GPS 丢包增强（仅训练时启用）────────────────────────────────────────
        # 随机屏蔽 GPS 事件：将被丢弃的 GPS 步的 features 清零、sensor_id 改为 -1
        # 效果等同于 GPS 包未到达，让 CfC 学会在 GPS 缺失时依赖其他传感器的 Δt 节律。
        # 验证/推理时 gps_aug_dropout=0.0，此块不执行，保证评估公平性。
        if self.gps_aug_dropout > 0.0:
            gps_mask = (sensor_ids == self.gps_sensor_id)
            drop_mask = gps_mask & (np.random.random(W) < self.gps_aug_dropout)
            if drop_mask.any():
                features[drop_mask] = 0.0
                sensor_ids[drop_mask] = -1   # 标记为"已丢弃"，age/mask 特征会体现空缺

        # ── latest_state：将稀疏事件特征转为全传感器累积最新状态 ─────────────────
        # 每步 i 的特征 = 截至步 i 所有传感器的最新已知读数。
        # lookback 预热：在窗口正式开始前回溯若干事件，避免窗口头部因传感器尚未出现
        # 而产生全零冷启动——8 秒窗口内前 1-2 秒的状态会因此从 0 → 真实值。
        if self.use_latest_state:
            accumulated = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
            lb_last_ts  = np.full(TOTAL_FEATURE_DIM, -np.inf, dtype=np.float32)
            lookback_n  = int(getattr(self, 'lookback_events', 0))

            if lookback_n > 0:
                # ── SEAD（列式）──────────────────────────────────────────────
                if seq.has_columnar_events and int(start) > 0:
                    lb_s  = max(0, int(start) - lookback_n)
                    lb_fs = seq.event_features[lb_s:int(start)].copy().astype(np.float32)
                    lb_si = seq.event_sensor_ids[lb_s:int(start)].astype(np.int64)
                    lb_ts_arr = seq.event_timestamps[lb_s:int(start)].astype(np.float32)
                    if self.norm_mean is not None:
                        lb_fs = (lb_fs - self.norm_mean) / self.norm_std
                    for lb_f, lb_sid, lb_t in zip(lb_fs, lb_si, lb_ts_arr):
                        sid = int(lb_sid)
                        if sid in SENSOR_OFFSETS:
                            off = SENSOR_OFFSETS[sid]; dim = SENSOR_DIMS[sid]
                            accumulated[off:off + dim] = lb_f[off:off + dim]
                            lb_last_ts[off:off + dim]  = float(lb_t)
                # ── ALFA（字典事件列表）──────────────────────────────────────
                elif not seq.has_columnar_events and int(start) > 0:
                    lb_s = max(0, int(start) - lookback_n)
                    for lb_ev in [seq.events[k] for k in range(lb_s, int(start))]:
                        sid = int(lb_ev['sensor_id'])
                        if sid in SENSOR_OFFSETS:
                            off  = SENSOR_OFFSETS[sid]; dim = SENSOR_DIMS[sid]
                            feat = lb_ev['features'].astype(np.float32)
                            if self.norm_mean is not None:
                                feat = (feat - self.norm_mean[off:off+dim]) / self.norm_std[off:off+dim]
                                lb_f_full = np.zeros(TOTAL_FEATURE_DIM, np.float32)
                                lb_f_full[off:off+dim] = feat
                            else:
                                lb_f_full = np.zeros(TOTAL_FEATURE_DIM, np.float32)
                                lb_f_full[off:off+dim] = feat
                            accumulated[off:off + dim] = lb_f_full[off:off + dim]
                            lb_last_ts[off:off + dim]  = float(lb_ev['timestamp'])

            new_features = np.zeros_like(features)
            for i in range(W):
                sid = int(sensor_ids[i])
                if sid in SENSOR_OFFSETS:
                    off = SENSOR_OFFSETS[sid]
                    dim = SENSOR_DIMS[sid]
                    accumulated[off:off + dim] = features[i, off:off + dim]
                new_features[i] = accumulated
            features = new_features

        # ── age_since_update：各特征维度距上次更新的归一化秒数 ────────────────────
        # 初始值设为 age_max_sec（代表"从未观测"），每次传感器更新后重置为 0，
        # 归一化到 [0, 1]，让 LNN 感知每个特征有多"新鲜"。
        # lookback 预热同步更新 last_ts，使窗口头部的 age 值准确反映上次观测距今时长，
        # 而非误以为"从未观测过"（age=1.0）。
        age = None
        if self.add_age_since_update:
            age     = np.full((W, TOTAL_FEATURE_DIM), self.age_max_sec, dtype=np.float32)
            # 若已做 lookback 预热，用 lb_last_ts 作为各维度上次更新时间的初始值，
            # 这样窗口头部的 age 能正确反映上次观测距今多久，而非误报 age_max。
            if self.use_latest_state and lookback_n > 0:
                last_ts = lb_last_ts.copy()
            else:
                last_ts = np.full(TOTAL_FEATURE_DIM, -np.inf, dtype=np.float32)
            for i in range(W):
                ts_i    = float(timestamps[i])
                elapsed = ts_i - last_ts                              # (TOTAL_FEATURE_DIM,)
                elapsed = np.where(last_ts == -np.inf,
                                   self.age_max_sec,
                                   np.clip(elapsed, 0.0, self.age_max_sec))
                age[i]  = elapsed
                sid     = int(sensor_ids[i])
                if sid in SENSOR_OFFSETS:
                    off = SENSOR_OFFSETS[sid]
                    dim = SENSOR_DIMS[sid]
                    last_ts[off:off + dim] = ts_i
            age /= max(self.age_max_sec, 1e-6)                       # 归一化到 [0, 1]

        # ── 重新计算 Δt（基于抽样后时间戳，原 event_delta_ts 可能不再连续）──────
        delta_ts = np.zeros(W, dtype=np.float32)
        if len(timestamps) > 1:
            delta_ts[1:] = np.maximum(0.0, np.diff(timestamps).astype(np.float32))

        if self.group == 'C':
            duration = float(max(0.0, timestamps[-1] - timestamps[0])) if len(timestamps) > 1 else 0.0
            if duration > 0 and np.isfinite(duration):
                uniform_dt = duration / max(W - 1, 1)
            else:
                uniform_dt = self.constant_dt
            delta_ts    = np.full(W, uniform_dt, dtype=np.float32)
            delta_ts[0] = 0.0

        if self.dt_clip_sec is not None:
            delta_ts = np.clip(delta_ts, 0.0, float(self.dt_clip_sec)).astype(np.float32)
        if self.dt_scale != 1.0:
            delta_ts = (delta_ts * self.dt_scale).astype(np.float32)

        features = self._augment_features(features, sensor_ids, age=age)

        return (
            torch.from_numpy(features.astype(np.float32)),
            torch.from_numpy(delta_ts.astype(np.float32)),
            torch.from_numpy(labels.astype(np.float32)),
            torch.from_numpy(timestamps.astype(np.float32)),
        )


def build_dataloader(dataset, batch_size: int, shuffle: bool, config, device: torch.device):
    """构建性能优化的 DataLoader。"""
    use_cuda    = (device.type == 'cuda')
    num_workers = config.num_workers if config.num_workers > 0 else 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_cuda and config.pin_memory,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        drop_last=False,
    )


def compute_pos_weight(sequences) -> float:
    """
    从训练序列统计正负样本比（n_normal / n_fault），仅用于信息日志。
    注意：切换为 Focal Loss 后此值不再用于损失函数，保留供参考。
    """
    n_normal = 0
    n_fault  = 0
    for seq in sequences:
        if seq.sync_labels is not None:
            n_normal += int((seq.sync_labels == 0).sum())
            n_fault  += int((seq.sync_labels == 1).sum())
    if n_fault == 0:
        return 5.1
    return n_normal / n_fault


# ====================== Excel 日志 ======================

class ExcelLogger:
    """Excel 训练日志记录器，每折追加写入，支持多 Sheet"""

    def __init__(self, save_path: Path):
        self.save_path = save_path
        if save_path.exists():
            self.wb = openpyxl.load_workbook(save_path)
        else:
            self.wb = openpyxl.Workbook()
            if 'Sheet' in self.wb.sheetnames:
                del self.wb['Sheet']

    def _get_or_create_sheet(self, sheet_name: str):
        """获取或创建指定 Sheet，并写入表头"""
        if sheet_name in self.wb.sheetnames:
            return self.wb[sheet_name]
        ws = self.wb.create_sheet(title=sheet_name)
        headers = [
            'Epoch', 'Train_Loss', 'Val_Loss', 'Val_F1',
            'Val_Precision', 'Val_Recall', 'Val_FAR_pct',
            'Val_AUC', 'Composite_Score',
            'Val_Detection_Latency_ms', 'LR', 'Timestamp_UTC', 'Best_Updated'
        ]
        ws.append(headers)
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        for cell in ws[1]:
            cell.fill  = header_fill
            cell.font  = Font(color="FFFFFF", bold=True)
        return ws

    def log_epoch(self, sheet_name: str, epoch: int, train_loss: float,
                  val_loss: float, val_metrics: dict, lr: float,
                  best_updated: bool, composite_score: float = None):
        """记录一个 epoch 的训练结果"""
        ws  = self._get_or_create_sheet(sheet_name)
        row = [
            epoch,
            round(train_loss, 6),
            round(val_loss, 6),
            round(val_metrics.get('f1', 0), 6),
            round(val_metrics.get('precision', 0), 6),
            round(val_metrics.get('recall', 0), 6),
            round(val_metrics.get('far_pct', 0), 4),
            round(val_metrics.get('auc', 0), 6),
            round(composite_score, 6) if composite_score is not None else '',
            round(val_metrics.get('detection_latency_ms', 0), 2),
            round(lr, 8),
            datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            '✓' if best_updated else '',
        ]
        ws.append(row)
        self.wb.save(self.save_path)

    def close(self):
        self.wb.save(self.save_path)


# ====================== 训练单折 ======================

def train_one_fold(fold_k: int, group: str, config, sequences, fold_splits,
                   device: torch.device, excel_logger: ExcelLogger,
                   writer: SummaryWriter, ts: str):
    """
    在指定设备上训练单折（fold_k）的指定组（group）模型。

    核心改动（v2）：
      · 损失函数：Focal Loss（alpha/gamma 由 config 控制）
      · 最优评定：composite_score = F1 − far_weight×(FAR/100)，recall<min_recall 拒绝
      · 早停：滑动窗口平均 composite + Warmup + 最小改善阈值 + 新最优时重置 patience
    """
    train_idx, val_idx = fold_splits[fold_k]
    train_seqs = [sequences[i] for i in train_idx]
    if getattr(config, '_cross_domain', False):
        val_seqs = config._eval_sequences
    else:
        val_seqs = [sequences[i] for i in val_idx]

    print(f"\n  [Fold {fold_k}] 训练集：{len(train_seqs)} 条，验证集：{len(val_seqs)} 条")

    # 归一化（仅从训练集统计）
    norm_params   = compute_normalization(train_seqs, fold_k)
    dataset_tag   = getattr(config, 'dataset', 'alfa')
    norm_save_path = PROCESSED_DIR / f"norm_params_lnn_{dataset_tag}_fold{fold_k}_{ts}.pkl"
    with open(norm_save_path, 'wb') as f:
        pickle.dump(norm_params, f)

    constant_dt   = getattr(config, 'sync_step_ms', 40) / 1000.0
    lnn_ds_kwargs = get_lnn_dataset_kwargs(config)
    # 验证集不做 GPS 丢包增强，确保评估公平
    val_ds_kwargs = {**lnn_ds_kwargs, 'gps_aug_dropout': 0.0}
    train_dataset = AsyncSensorDataset(
        train_seqs, config.window_size, config.window_stride,
        group=group, constant_dt=constant_dt, norm_params=norm_params,
        **lnn_ds_kwargs,
    )
    val_dataset   = AsyncSensorDataset(
        val_seqs, config.window_size, config.window_stride,
        group=group, constant_dt=constant_dt, norm_params=norm_params,
        **val_ds_kwargs,
    )

    if len(train_dataset) == 0:
        print(f"  ⚠ Fold {fold_k} 训练集为空，跳过")
        return None

    train_loader = build_dataloader(train_dataset, config.batch_size, True,  config, device)
    val_loader   = build_dataloader(val_dataset,   config.batch_size, False, config, device)

    # ── 类别比（信息用途，不再直接注入损失函数）────────────────────────────────
    pos_weight_val = compute_pos_weight(train_seqs)
    print(f"  [Fold {fold_k}] 类别比 = {pos_weight_val:.2f}（正常:故障 ≈ {pos_weight_val:.1f}:1）")

    # ── 模型初始化 ─────────────────────────────────────────────────────────────
    lnn_input_dim = get_lnn_input_dim(config)
    model   = LNNModel(
        input_dim=lnn_input_dim,
        units=config.lnn_units,
        dropout=getattr(config, 'lnn_dropout', 0.0),
    ).to(device)
    params_k = round(sum(p.numel() for p in model.parameters()) / 1000, 1)
    print(f"  [Fold {fold_k}] 模型参数量：{params_k}K")
    model   = maybe_compile_model(model, config, is_lnn=True)

    # ── 优化器与调度器 ──────────────────────────────────────────────────────────
    lnn_lr = getattr(config, 'learning_rate_lnn', None) or config.learning_rate
    lnn_wd = float(getattr(config, 'weight_decay_lnn', config.weight_decay))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lnn_lr, weight_decay=lnn_wd
    )
    _lnn_sched = getattr(config, 'lr_scheduler_lnn', 'cosine')
    if _lnn_sched == 'cosine_warmrestart':
        _T0    = int(getattr(config, 'lr_warmrestart_T0',   60))
        _Tmult = int(getattr(config, 'lr_warmrestart_Tmult', 2))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=_T0, T_mult=_Tmult, eta_min=1e-6
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs, eta_min=1e-6
        )

    # ── Focal Loss（取代原 weighted_bce）────────────────────────────────────────
    # 模型输出已过 sigmoid，使用 focal_loss（非 with_logits 版本）
    focal_alpha = getattr(config, 'focal_alpha_lnn', None)
    if focal_alpha is None:
        focal_alpha = getattr(config, 'focal_alpha', 0.25)
    focal_gamma = getattr(config, 'focal_gamma', 2.0)

    def loss_fn(pred, target):
        return focal_loss(pred, target, alpha=focal_alpha, gamma=focal_gamma)

    # ── 综合评分参数 ────────────────────────────────────────────────────────────
    far_weight   = getattr(config, 'composite_far_weight',  0.3)
    min_recall   = getattr(config, 'min_recall_threshold',  0.15)
    max_far      = getattr(config, 'max_far_threshold', None)

    # ── 早停参数 ────────────────────────────────────────────────────────────────
    es_window    = getattr(config, 'es_smoothing_window',  5)
    es_warmup    = getattr(config, 'es_warmup_epochs',     15)
    es_min_delta = getattr(config, 'es_min_delta',         0.001)
    smooth_only_valid = getattr(config, 'smooth_only_valid_scores', True)

    # ── 模型保存路径 ────────────────────────────────────────────────────────────
    # PRE 单一训练脚本会通过 config.model_root_override 指定独立输出目录；
    # 普通 5 折训练则使用数据集默认目录。
    override_root = getattr(config, 'model_root_override', None)
    if override_root:
        _model_root = Path(override_root)
    else:
        from config_paths import MODELS_LNN_SEAD as _MODELS_LNN_SEAD
        _model_root = _MODELS_LNN_SEAD if dataset_tag == 'uav_sead' else MODELS_LNN

    # ── 断点续训 ────────────────────────────────────────────────────────────────
    start_epoch = 0
    ckpt_dir    = _model_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (_model_root / "best").mkdir(parents=True, exist_ok=True)
    existing_ckpts = sorted(
        ckpt_dir.glob(f"group{group}_fold{fold_k}_epoch*_{ts}.pth")
    )
    if existing_ckpts:
        latest_ckpt = existing_ckpts[-1]
        print(f"  [Fold {fold_k}] 加载断点检查点：{latest_ckpt.name}")
        ckpt_data = torch.load(latest_ckpt, map_location=device)
        load_model_state_dict_safely(model, ckpt_data['model_state_dict'])
        optimizer.load_state_dict(ckpt_data['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt_data['scheduler_state_dict'])
        start_epoch = ckpt_data['epoch'] + 1

    # ── 训练状态初始化 ──────────────────────────────────────────────────────────
    best_composite = -float('inf')          # 最优单 epoch 综合分（用于模型保存）
    best_snapshot  = {                      # 最优模型对应的指标快照
        'f1': 0.0, 'far': float('inf'),
        'recall': 0.0, 'composite': -float('inf'),
        'epoch': None,
    }
    score_history  = deque(maxlen=es_window)  # 近 N epoch 综合分（用于早停平滑）
    best_smooth    = -float('inf')            # 历史最佳平滑分
    patience_counter = 0
    sheet_name     = f"Group_{group}_Fold_{fold_k}"

    model_config = {
        'group':        group,
        'fold_k':       fold_k,
        'input_dim':    lnn_input_dim,
        'lnn_units':    config.lnn_units,
        'lnn_dropout':  getattr(config, 'lnn_dropout', 0.0),
        'lnn_ds_kwargs': lnn_ds_kwargs,
        'params_k':     params_k,
        'pos_weight':   pos_weight_val,   # 仅信息，不用于 focal loss
        'focal_alpha':  focal_alpha,
        'focal_gamma':  focal_gamma,
        'dataset':      config.dataset,
        'timestamp':    ts,
        'constant_dt':  constant_dt if group == 'C' else None,
    }

    print(f"  [Fold {fold_k}] 开始训练，共 {config.epochs} 个 epoch")
    print(f"  [Fold {fold_k}] Focal Loss: alpha={focal_alpha}, gamma={focal_gamma}")
    print(f"  [Fold {fold_k}] 早停: warmup={es_warmup}, window={es_window}, "
          f"patience={config.early_stopping_patience}, min_delta={es_min_delta}, "
          f"smooth_only_valid={smooth_only_valid}, max_far={max_far}")

    for epoch in range(start_epoch, config.epochs):

        # ===== 训练阶段 =====
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for batch_idx, batch in enumerate(train_loader):
            x, delta_t, labels, _ = [t.to(device, non_blocking=True) for t in batch]

            pred = model(x, delta_t).squeeze(-1)    # (B, W)
            loss = loss_fn(pred, labels)
            loss.backward()
            total_loss += loss.item()
            n_batches  += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_loss = total_loss / max(n_batches, 1)

        # ===== 验证阶段 =====
        model.eval()
        val_loss = 0.0
        all_probs, all_labels, all_ts = [], [], []

        with torch.no_grad():
            for batch in val_loader:
                x, delta_t, labels, timestamps = [
                    t.to(device, non_blocking=True) for t in batch
                ]
                pred     = model(x, delta_t).squeeze(-1)
                val_loss += loss_fn(pred, labels).item()

                all_probs.append(pred.cpu().float().numpy().ravel())
                all_labels.append(labels.cpu().numpy().ravel())
                all_ts.append(timestamps.cpu().numpy().ravel())

        val_loss  /= max(len(val_loader), 1)
        all_probs  = np.concatenate(all_probs)
        all_labels = np.concatenate(all_labels)
        all_ts     = np.concatenate(all_ts)

        # 可选阈值扫描：LNN/CfC 概率校准常常比 LSTM/GRU 更保守，
        # 用验证集 composite 选择阈值，避免固定 0.5 阈值误伤 A 组。
        threshold_used, val_metrics, composite = choose_threshold_by_composite(
            all_labels.astype(int), all_probs, all_ts,
            config, far_weight=far_weight, min_recall=min_recall, max_far=max_far,
        )
        val_metrics['threshold'] = threshold_used

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # ── 综合评分已由阈值扫描/固定阈值逻辑计算 ─────────────────────────────

        # 最优模型硬约束：低 Recall 或超过 max_far 的 epoch 不能保存为 best；
        # 同时可选择不让这些无效 epoch 进入平滑早停窗口，避免 -1.0 把 smooth 曲线拉坏。
        is_valid_for_best = (
            np.isfinite(composite) and
            val_metrics['recall'] >= min_recall and
            composite > -1.0 and
            (max_far is None or val_metrics['far_pct'] <= max_far)
        )
        if (not smooth_only_valid) or is_valid_for_best:
            score_history.append(composite)
        smooth_composite = float(np.mean(score_history)) if len(score_history) > 0 else float(composite)

        # ── TensorBoard ─────────────────────────────────────────────────────────
        writer.add_scalar(f'Loss/train_{group}_fold{fold_k}',     train_loss,              epoch)
        writer.add_scalar(f'Loss/val_{group}_fold{fold_k}',       val_loss,                epoch)
        writer.add_scalar(f'F1/val_{group}_fold{fold_k}',         val_metrics['f1'],       epoch)
        writer.add_scalar(f'FAR/val_{group}_fold{fold_k}',        val_metrics['far_pct'],  epoch)
        writer.add_scalar(f'Recall/val_{group}_fold{fold_k}',     val_metrics['recall'],   epoch)
        writer.add_scalar(f'AUC/val_{group}_fold{fold_k}',        val_metrics['auc'],      epoch)
        writer.add_scalar(f'Composite/val_{group}_fold{fold_k}',  composite,               epoch)
        writer.add_scalar(f'Threshold/val_{group}_fold{fold_k}',    threshold_used,          epoch)
        writer.add_scalar(f'Composite_smooth/{group}_fold{fold_k}', smooth_composite,      epoch)

        # ── 最优模型判断（基于单 epoch composite）──────────────────────────────
        # is_valid_for_best 已在综合评分处计算：低 Recall / 高 FAR 退化 epoch 不允许保存。
        is_best = is_valid_for_best and (composite > best_composite + es_min_delta)
        if is_best:
            best_composite = composite
            best_snapshot  = {
                'f1':        val_metrics['f1'],
                'far':       val_metrics['far_pct'],
                'recall':    val_metrics['recall'],
                'composite': composite,
                'epoch':     epoch,
                'threshold': threshold_used,
            }
            patience_counter = 0   # 新最优 → 重置 patience

            best_path = _model_root / "best" / f"group{group}_fold{fold_k}_best_{ts}.pth"
            torch.save({
                'epoch':               epoch,
                'model_state_dict':    get_model_state_dict(model),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics':         val_metrics,
                'composite_score':     composite,
                'best_threshold':      threshold_used,
                'norm_params':         norm_params,
                'model_config':        model_config,
            }, best_path)

            config_json_path = (
                _model_root / "best" /
                f"group{group}_fold{fold_k}_best_{ts}_config.json"
            )
            with open(config_json_path, 'w', encoding='utf-8') as f:
                json.dump({
                    **model_config,
                    'best_composite':  best_composite,
                    'best_val_f1':     best_snapshot['f1'],
                    'best_val_far':    best_snapshot['far'],
                    'best_val_recall': best_snapshot['recall'],
                    'best_threshold':  threshold_used,
                    'epoch':           epoch,
                }, f, indent=2)

        # ── 早停判断（基于平滑 composite，带 Warmup）───────────────────────────
        # Warmup 期内不触发早停。低 Recall 退化 epoch 不允许刷新 best，
        # 也不允许作为 early stopping 的有效改善信号，只能消耗 patience。
        if epoch >= es_warmup and is_best:
            if smooth_composite > best_smooth:
                best_smooth = smooth_composite
        elif epoch >= es_warmup:
            if is_valid_for_best and smooth_composite > best_smooth + es_min_delta:
                best_smooth      = smooth_composite
                patience_counter = 0
            else:
                patience_counter += 1

        # ── 检查点保存（每 10% epoch）──────────────────────────────────────────
        if (epoch + 1) % max(1, config.epochs // 10) == 0:
            ckpt_path = ckpt_dir / f"group{group}_fold{fold_k}_epoch{epoch + 1:03d}_{ts}.pth"
            torch.save({
                'epoch':               epoch,
                'model_state_dict':    get_model_state_dict(model),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_metrics':         val_metrics,
                'composite_score':     composite,
            }, ckpt_path)

        # ── Excel 日志 ──────────────────────────────────────────────────────────
        excel_logger.log_epoch(
            sheet_name, epoch + 1, train_loss, val_loss,
            val_metrics, current_lr, is_best, composite_score=composite
        )

        # ── 进度打印 ────────────────────────────────────────────────────────────
        if (epoch + 1) % 10 == 0 or epoch == 0:
            warmup_tag = " [warmup]" if epoch < es_warmup else ""
            if val_metrics['recall'] < min_recall:
                invalid_tag = " [invalid_recall]"
            elif max_far is not None and val_metrics['far_pct'] > max_far:
                invalid_tag = " [invalid_far]"
            else:
                invalid_tag = ""
            print(
                f"  [Fold {fold_k}] Epoch {epoch + 1:03d}/{config.epochs} | "
                f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                f"F1: {val_metrics['f1']:.4f} | Recall: {val_metrics['recall']:.4f} | "
                f"FAR: {val_metrics['far_pct']:.2f}% | "
                f"Thr: {threshold_used:.2f} | "
                f"Comp: {composite:.4f} (smooth: {smooth_composite:.4f}) | "
                f"LR: {current_lr:.2e}{warmup_tag}{invalid_tag}"
                + (" ★" if is_best else "")
            )

        # ── 早停触发 ────────────────────────────────────────────────────────────
        if patience_counter >= config.early_stopping_patience:
            print(
                f"  [Fold {fold_k}] Early stopping 触发 "
                f"（patience={config.early_stopping_patience}，epoch={epoch + 1}）"
            )
            break

    # 释放显存
    torch.cuda.empty_cache()

    if best_snapshot.get('epoch') is None:
        print(
            f"  [Fold {fold_k}] 训练完成 | 未找到满足 Recall >= {min_recall:.4f} "
            f"的有效 best 模型，未保存 best checkpoint。请调高 focal_alpha、"
            f"降低 min_recall_threshold 或检查阈值 fault_threshold。"
        )
        return 0.0

    print(
        f"  [Fold {fold_k}] 训练完成 | "
        f"最优 Composite={best_snapshot['composite']:.4f} "
        f"(F1={best_snapshot['f1']:.4f}, "
        f"FAR={best_snapshot['far']:.2f}%, "
        f"Recall={best_snapshot['recall']:.4f}, "
        f"Thr={best_snapshot.get('threshold', getattr(config, 'fault_threshold', 0.5)):.2f}, "
        f"Epoch={best_snapshot.get('epoch', '?')})"
    )
    return best_snapshot['f1']


# ====================== 多 GPU 并行折训练 ======================

def train_fold_on_device(fold_k: int, device_id: int, group: str, config,
                         sequences, fold_splits, excel_logger, writer, ts: str):
    """在指定 GPU 上训练单折。由 spawn 调用，每个进程独立。"""
    setup_performance_for_process(config.seed + fold_k)
    device = torch.device(f'cuda:{device_id}')
    return train_one_fold(
        fold_k, group, config, sequences, fold_splits,
        device, excel_logger, writer, ts
    )


def train_all_folds(group: str, config, sequences, fold_splits, device,
                    excel_logger, writer, ts: str, specific_fold: int = None):
    """训练指定组的全部 5 折（或指定单折）。"""
    n_folds    = len(fold_splits)
    folds_to_run = [specific_fold] if specific_fold is not None else list(range(n_folds))
    n_gpu      = torch.cuda.device_count()

    if config.multi_gpu_folds and n_gpu >= 2 and specific_fold is None:
        print(f"  检测到 {n_gpu} 块 GPU，启动并行折训练")
        gpu_assignments = [i % n_gpu for i in range(n_folds)]
        processes = []
        for fold_k, device_id in enumerate(gpu_assignments):
            p = mp.Process(
                target=train_fold_on_device,
                args=(fold_k, device_id, group, config, sequences, fold_splits,
                      excel_logger, writer, ts)
            )
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
        print("  全部折训练完成（并行模式）")
    else:
        for fold_k in folds_to_run:
            train_one_fold(
                fold_k, group, config, sequences, fold_splits,
                device, excel_logger, writer, ts
            )


# ====================== 主函数 ======================

def main():
    parser = argparse.ArgumentParser(description='训练 LNN（A/C 组）')
    parser.add_argument('--group',    choices=['A', 'C'], default=None)
    parser.add_argument('--fold',     type=int, default=None)
    parser.add_argument('--resume',   action='store_true')
    parser.add_argument('--dataset',  default=None)
    parser.add_argument('--config',   default=None)
    parser.add_argument('--eval_dataset', default=None)
    parser.add_argument('--subsample_ratio', type=float, default=None,
                        help='每折训练集比例采样（如 0.4），SEAD 推荐 0.4；验证集不采样')
    parser.add_argument('--subsample_min_per_type', type=int, default=10,
                        help='每种故障类型最少保留条数（默认 10）；与 --subsample_ratio 配合使用')
    parser.add_argument('--launch_tb', action='store_true',
                        help='训练开始时后台启动 TensorBoard（localhost:6006）')
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else None
    config      = load_config(config_path, dataset_hint=args.dataset)
    if args.dataset:
        config.dataset = args.dataset
    config.eval_dataset = args.eval_dataset

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    print(f"\n{'=' * 60}")
    print(f"LNN 训练程序 · 数据集：{config.dataset} · 时间：{ts}")
    print(f"{'=' * 60}\n")

    device = setup_performance(config)

    print("正在加载数据集...")
    sequences = load_dataset(config.dataset, config.parse_workers)
    print(f"✓ 加载完成：{len(sequences)} 条序列")

    _cross = config.eval_dataset and config.eval_dataset != config.dataset
    if _cross:
        eval_sequences     = load_dataset(config.eval_dataset, config.parse_workers)
        print(f"✓ 跨域验证集（{config.eval_dataset}）：{len(eval_sequences)} 条")
        config._eval_sequences = eval_sequences
        config._cross_domain   = True
    else:
        config._eval_sequences = None
        config._cross_domain   = False

    fold_splits = get_fold_splits(sequences, n_splits=5, seed=config.seed)
    print(f"✓ 5 折划分完成（按二分类分层）")

    # ── 训练集比例采样（每折独立采样，验证集不变）────────────────────────────
    if args.subsample_ratio and 0.0 < args.subsample_ratio < 1.0:
        import collections
        min_pt = args.subsample_min_per_type
        new_splits = []
        for train_idx, val_idx in fold_splits:
            rng = np.random.default_rng(config.seed)
            buckets: dict = collections.defaultdict(list)
            for i in train_idx:
                ft = getattr(sequences[i], 'fault_type', 'unknown')
                buckets[ft].append(int(i))
            sampled = []
            for ft, idxs in buckets.items():
                n_by_ratio = round(len(idxs) * args.subsample_ratio)
                n_take = min(max(min_pt, n_by_ratio), len(idxs))
                chosen = rng.choice(idxs, size=n_take, replace=False)
                sampled.extend(chosen.tolist())
            new_splits.append((np.array(sorted(sampled), dtype=int), val_idx))
        fold_splits = new_splits
        print(f"✓ 训练集分层采样：每折约 {len(fold_splits[0][0])} 条"
              f"（{args.subsample_ratio:.0%}，每类最少 {min_pt} 条，验证集不变）")

    groups_to_train = [args.group] if args.group else ['A', 'C']
    groups_str = ''.join(groups_to_train)   # "A", "C", "AC"

    # log 命名：包含组名
    # 示例：lnn_training_log_A_20260515_...xlsx
    #        lnn_training_log_AC_20260515_...xlsx
    excel_path  = RESULTS_LOG / f"lnn_training_log_{groups_str}_{ts}.xlsx"
    excel_logger = ExcelLogger(excel_path)
    tb_logdir    = RESULTS_LOG
    writer       = SummaryWriter(log_dir=str(tb_logdir / f"tb_lnn_{groups_str}_{ts}"))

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

    for group in groups_to_train:
        print(f"\n{'=' * 40}")
        print(f"训练 Group {group}（"
              f"{'LNN-Raw（真实 Δt）' if group == 'A' else 'LNN-UniformΔt（均匀 Δt 消融）'}）")
        print(f"{'=' * 40}")

        folds_to_skip = set()
        if args.resume:
            _mroot = MODELS_LNN_SEAD if config.dataset == "uav_sead" else MODELS_LNN
            for fold_k in range(5):
                existing = list((_mroot / "best").glob(
                    f"group{group}_fold{fold_k}_best_*.pth"
                ))
                if existing:
                    print(f"  ↳ Fold {fold_k} 已有最优模型，跳过（--resume 模式）")
                    folds_to_skip.add(fold_k)

        if args.fold is not None:
            if args.fold not in folds_to_skip:
                train_all_folds(group, config, sequences, fold_splits, device,
                                excel_logger, writer, ts, specific_fold=args.fold)
        else:
            for fold_k in range(5):
                if fold_k not in folds_to_skip:
                    train_one_fold(fold_k, group, config, sequences, fold_splits,
                                   device, excel_logger, writer, ts)

    excel_logger.close()
    writer.close()

    print(f"\n{'=' * 60}")
    print(f"✓ 训练完成！Excel 日志：{excel_path.name}")
    _print_root = MODELS_LNN_SEAD if config.dataset == "uav_sead" else MODELS_LNN
    print(f"  最优模型：{_print_root / 'best'}/")
    print(f"{'=' * 60}\n")


if __name__ == '__main__':
    main()