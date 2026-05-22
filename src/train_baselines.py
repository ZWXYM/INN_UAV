# train_baselines.py - 基线模型训练脚本（B/D/E/G/H 组）
#
# 使用方式：
#   python src/train_baselines.py           # 训练 B/D/E/G 全部
#   python src/train_baselines.py --group G # 只训练 G 组
#   python src/train_baselines.py --fold 0  # 只跑第 0 折（快速验证）
#   python src/train_baselines.py --resume  # 断点续训
#   python src/train_baselines.py --dataset uav_sead  # 阶段二

# ── TensorFlow / Keras 警告抑制（必须在所有 import 之前）────────────────────
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_KERAS'] = '1'
import warnings

warnings.filterwarnings('ignore', category=DeprecationWarning)
# TF 的 Keras 在 import 时就触发 logging.warning，必须在 ncps import 之前设置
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
import math
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml
from tqdm import tqdm
import openpyxl
from openpyxl.styles import PatternFill, Font

sys.path.insert(0, str(Path(__file__).parent))

from config_paths import PROJECT_ROOT, PROCESSED_DIR, MODELS_BASE, MODELS_BASE_SEAD, RESULTS_LOG
from data_loader import (
    load_dataset, get_fold_splits, compute_normalization, apply_normalization,
    TOTAL_FEATURE_DIM
)
from metrics import compute_all_metrics
from train_lnn import (
    load_config, setup_performance, maybe_compile_model,
    build_dataloader, compute_pos_weight, ExcelLogger,
    focal_loss, focal_loss_with_logits, compute_composite_score,
    get_model_state_dict, load_model_state_dict_safely
)


# ====================== 基线模型定义 ======================

class LSTMModel(nn.Module):
    """
    B 组：LSTM + Interpolation（标准基线）
    D 组：LSTM + Masking（消融，不插值，补零+掩码）
    输入：插值对齐的等间隔序列
    """

    def __init__(self, input_dim: int, hidden: int = 128, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden, layers,
            batch_first=True, dropout=dropout if layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x:    (batch, seq_len, input_dim) 插值对齐序列
        mask: (batch, seq_len) D 组使用，True=补零掩码位置
        返回：(batch, seq_len, 1) 故障概率
        """
        out, _ = self.lstm(x)
        return self.fc(out)


class GRUDModel(nn.Module):
    """
    D 组：GRU-D（Che et al. 2018, AAAI）
    "Recurrent Neural Networks for Multivariate Time Series with Missing Values"

    相比原 D 组（LSTM+Masking 补零），GRU-D 通过指数衰减机制
    显式建模"缺失时长"对特征值的影响：缺失越久，历史观测的可信度越低。

    核心公式：
      m_t = 1 - interp_mask_t          # 观测指示（1=真实, 0=插值/缺失）
      δ_t = 距上次观测的时间（秒）
      γ_x = exp(-max(0, W_γx @ δ_t + b_γx))  # 输入衰减
      γ_h = exp(-max(0, W_γh @ δ̄_t + b_γh))  # 隐状态衰减（用平均δ）
      x̂_t = m_t ⊙ x_t + (1-m_t) ⊙ (γ_x ⊙ x_last_t + (1-γ_x) ⊙ x_mean)
      h̃_t = γ_h ⊙ h_{t-1}
      h_t = GRU(x̂_t, h̃_t)

    输入：sync_data（25Hz）+ interp_mask（True=插值位置）
    使用 SyncSensorDataset（与 B/E/G 相同数据格式）。
    输出经 sigmoid，直接输出故障概率（与 LNN 一致，使用 BCELoss 训练）。
    """

    SYNC_DT = 0.04  # 25Hz 插值步长（秒）

    def __init__(self, input_dim: int, hidden: int = 128, layers: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden = hidden
        self.layers = layers

        # GRU 核心（单层，GRU-D 原文使用单层）
        self.gru_cell = nn.GRUCell(input_dim, hidden)

        # 输入衰减参数：γ_x = exp(-max(0, W_γx * δ + b_γx))，逐特征
        self.W_gamma_x = nn.Parameter(torch.zeros(input_dim))  # (D,)
        self.b_gamma_x = nn.Parameter(torch.zeros(input_dim))  # (D,)

        # 隐状态衰减参数：γ_h = exp(-max(0, W_γh * δ_mean + b_γh))，逐隐单元
        self.W_gamma_h = nn.Parameter(torch.zeros(hidden))     # (H,)
        self.b_gamma_h = nn.Parameter(torch.zeros(hidden))     # (H,)

        # 经验均值（z-norm 后约为 0，设为可学习参数以适应微小偏移）
        self.x_mean = nn.Parameter(torch.zeros(input_dim), requires_grad=False)

        # 多层堆叠（layers > 1 时在单层 GRU-D 上叠加标准 GRU）
        if layers > 1:
            self.extra_gru = nn.GRU(
                hidden, hidden, layers - 1,
                batch_first=True,
                dropout=dropout if layers > 2 else 0.0
            )
        else:
            self.extra_gru = None

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)
        self.sigmoid = nn.Sigmoid()

    def _compute_delta(self, mask: torch.Tensor) -> torch.Tensor:
        """
        从 interp_mask 计算每个特征距上次真实观测的时间间隔 δ（秒）。
        mask: (B, W, D)，True = 插值/缺失（未直接观测）
        δ[b, 0, d] = 0
        δ[b, t, d] = dt       若 t-1 步被直接观测（m_{t-1,d}=1）
                   = δ[b,t-1,d] + dt  若 t-1 步为插值
        返回：(B, W, D) float，单位秒
        """
        m = (~mask).float()  # 1=observed, 0=missing
        B, W, D = m.shape
        dt = self.SYNC_DT
        delta_list = [torch.zeros(B, D, device=m.device, dtype=m.dtype)]
        for t in range(1, W):
            # 若上一步被观测，δ 重置为 dt；否则累积
            prev_obs = m[:, t - 1, :]           # (B, D) 上一步是否观测
            new_delta = torch.where(
                prev_obs > 0.5,
                torch.full_like(delta_list[-1], dt),
                delta_list[-1] + dt
            )
            delta_list.append(new_delta)
        return torch.stack(delta_list, dim=1)  # (B, W, D)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x:    (B, W, D) 25Hz 插值序列（z-norm 后）
        mask: (B, W, D) True=插值填充位置（SyncSensorDataset.interp_mask）
        返回：(B, W, 1) 故障概率（已过 sigmoid）
        """
        if mask is None:
            mask = torch.zeros_like(x, dtype=torch.bool)

        B, W, D = x.shape
        m = (~mask).float()            # (B, W, D) 1=observed
        delta = self._compute_delta(mask)  # (B, W, D)

        h = torch.zeros(B, self.hidden, device=x.device, dtype=x.dtype)
        x_last = torch.zeros(B, D, device=x.device, dtype=x.dtype)  # 上次观测值
        outputs = []

        for t in range(W):
            xt = x[:, t, :]     # (B, D)
            mt = m[:, t, :]     # (B, D)
            dt = delta[:, t, :]  # (B, D)

            # 输入衰减：γ_x = exp(-max(0, W*δ + b))
            gamma_x = torch.exp(-torch.clamp(
                self.W_gamma_x * dt + self.b_gamma_x, min=0.0
            ))  # (B, D)

            # 插值补全：x̂ = m ⊙ x + (1-m) ⊙ (γ_x ⊙ x_last + (1-γ_x) ⊙ x_mean)
            x_hat = mt * xt + (1.0 - mt) * (gamma_x * x_last + (1.0 - gamma_x) * self.x_mean)

            # 更新 x_last（只更新被观测的位置）
            x_last = mt * xt + (1.0 - mt) * x_last

            # 隐状态衰减：γ_h = exp(-max(0, W_h * mean(δ) + b_h))
            delta_mean = dt.mean(dim=-1, keepdim=True)  # (B, 1)
            gamma_h = torch.exp(-torch.clamp(
                self.W_gamma_h * delta_mean + self.b_gamma_h, min=0.0
            ))  # (B, H)
            h_decayed = gamma_h * h

            # GRU 更新
            h = self.gru_cell(x_hat, h_decayed)  # (B, H)
            outputs.append(h.unsqueeze(1))       # (B, 1, H)

        out = torch.cat(outputs, dim=1)  # (B, W, H)

        if self.extra_gru is not None:
            out, _ = self.extra_gru(out)

        out = self.dropout(out)
        return self.sigmoid(self.fc(out))  # (B, W, 1)


class GRUModel(nn.Module):
    """
    E 组：GRU + Interpolation（与 B 组结构相同，LSTM→GRU）
    """

    def __init__(self, input_dim: int, hidden: int = 128, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden, layers,
            batch_first=True, dropout=dropout if layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.fc(out)


class Time2VecEmbedding(nn.Module):
    """
    Time2Vec 时间嵌入（Kazemi et al. 2019）。
    t → [w₀t + b₀,  sin(w₁t + b₁), ..., sin(wₖt + bₖ)]
    第 0 维为线性分量（捕捉趋势），后 k-1 维为可学习正弦（捕捉周期性）。
    ω 和 φ 均可学习，使模型自动发现传感器事件流中的时间周期。
    """

    def __init__(self, k: int = 32, d_model: int = 64):
        super().__init__()
        self.k = k
        # 线性分量
        self.w0 = nn.Parameter(torch.randn(1) * 0.01)
        self.b0 = nn.Parameter(torch.zeros(1))
        # 周期分量（k-1 个）
        self.W = nn.Parameter(torch.randn(k - 1) * 0.01)
        self.B = nn.Parameter(torch.zeros(k - 1))
        # 投影到 d_model
        self.proj = nn.Linear(k, d_model)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (B, W) 真实时间戳（秒，绝对值）
        返回: (B, W, d_model)
        时间戳在前向传播时做减首值归一化（消除绝对偏移），保留相对时序。
        """
        # 相对时间归一化：以窗口起点为零点，减少数值尺度问题
        t = t - t[:, :1]            # (B, W)，变为窗口内相对时间
        t = t.unsqueeze(-1)         # (B, W, 1)
        v0 = self.w0 * t + self.b0  # (B, W, 1) 线性分量
        v_sin = torch.sin(t * self.W + self.B)  # (B, W, k-1)
        v = torch.cat([v0, v_sin], dim=-1)      # (B, W, k)
        return self.proj(v)                     # (B, W, d_model)


class Time2VecTransformerModel(nn.Module):
    """
    H 组：Transformer Encoder + Time2Vec 时间嵌入

    与 G 组（Transformer + Sinusoidal PE）的核心差异：
      · G 组 PE 基于离散位置索引（等间隔假设），适用于插值后的 25Hz 序列
      · H 组 PE 基于真实时间戳（Time2Vec），使用同步窗口中的 sync_timestamps
        可学习的 ω/φ 使模型自动发现传感器更新的时间模式

    输入：SyncSensorDataset（与 B/D/E/G 共用），使用 sync_timestamps
    输出经 sigmoid，直接输出故障概率（使用 BCELoss 训练）。
    """

    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.1, time2vec_k: int = 32):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.time_embed = Time2VecEmbedding(k=time2vec_k, d_model=d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout,
            batch_first=True, dim_feedforward=d_model * 4
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, timestamps: torch.Tensor = None,
                mask: torch.Tensor = None) -> torch.Tensor:
        """
        x:          (B, W, input_dim) 异步特征序列
        timestamps: (B, W) 真实时间戳（秒），由 AsyncSensorDataset 提供
                    若为 None，退化为等间隔（与 G 组等效）
        mask:       忽略（接口兼容用）
        返回：(B, W, 1) 故障概率（已过 sigmoid）
        """
        seq_len = x.size(1)
        feat_emb = self.input_proj(x)  # (B, W, d_model)

        if timestamps is not None:
            time_emb = self.time_embed(timestamps.float())  # (B, W, d_model)
        else:
            # 退化情况：使用等间隔时间戳（0, 0.04, 0.08, ...）
            t_fake = torch.arange(seq_len, device=x.device, dtype=x.dtype) * 0.04
            t_fake = t_fake.unsqueeze(0).expand(x.size(0), -1)  # (B, W)
            time_emb = self.time_embed(t_fake)

        h = feat_emb + time_emb        # (B, W, d_model) 特征+时间融合
        out = self.transformer(h)      # (B, W, d_model)
        return self.sigmoid(self.fc(out))  # (B, W, 1)


class TransformerModel(nn.Module):
    """
    G 组：Transformer Encoder + Interpolation
    标准 Transformer Encoder，sinusoidal 位置编码，参数量与其他模型近似。
    """

    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True,
            dim_feedforward=d_model * 4
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)
        # 注册位置编码缓冲（不参与梯度计算）
        self.register_buffer('pe', self._build_sinusoidal_pe(2000, d_model))

    def _build_sinusoidal_pe(self, max_len: int, d_model: int) -> torch.Tensor:
        """
        标准 sinusoidal 位置编码：
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        返回：(max_len, d_model)
        """
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe  # (max_len, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x: (batch, seq_len, input_dim)
        加入位置编码后通过 Transformer Encoder，输出故障概率。
        """
        seq_len = x.size(1)
        x = self.input_proj(x) + self.pe[:seq_len].unsqueeze(0)  # (batch, seq_len, d_model)
        out = self.transformer(x)
        return self.fc(out)


# 各组模型工厂函数
def _cfg(config, name: str, fallback_name: str = None, default=None):
    """读取 baseline 专用配置；不存在时回退到通用配置。"""
    if hasattr(config, name):
        return getattr(config, name)
    if fallback_name and hasattr(config, fallback_name):
        return getattr(config, fallback_name)
    return default


def build_model(group: str, config) -> nn.Module:
    """
    根据组别创建 baseline 模型。

    说明：
    - 优先读取 baseline_* 专用参数，避免 baseline 继承为 LNN 或强模型调过的参数。
    - 默认仍回退到原 lstm_hidden / transformer_d_model，保证旧配置兼容。
    - D 组默认建议保持单层 GRU-D；若要额外堆叠，显式设置 baseline_grud_layers。
    """
    rnn_hidden = int(_cfg(config, 'baseline_lstm_hidden', 'lstm_hidden', 128))
    rnn_layers = int(_cfg(config, 'baseline_lstm_layers', 'lstm_layers', 2))
    dropout = float(_cfg(config, 'baseline_dropout', 'lstm_dropout', 0.1))
    grud_layers = int(_cfg(config, 'baseline_grud_layers', None, 1))
    tr_d_model = int(_cfg(config, 'baseline_transformer_d_model', 'transformer_d_model', 64))
    tr_nhead = int(_cfg(config, 'baseline_transformer_nhead', 'transformer_nhead', 4))
    tr_layers = int(_cfg(config, 'baseline_transformer_layers', 'transformer_layers', 2))
    t2v_k = int(_cfg(config, 'baseline_time2vec_k', 'time2vec_k', 32))

    if group == 'B':
        return LSTMModel(
            input_dim=TOTAL_FEATURE_DIM,
            hidden=rnn_hidden,
            layers=rnn_layers,
            dropout=dropout
        )
    elif group == 'D':
        return GRUDModel(
            input_dim=TOTAL_FEATURE_DIM,
            hidden=rnn_hidden,
            layers=grud_layers,
            dropout=dropout
        )
    elif group == 'E':
        return GRUModel(
            input_dim=TOTAL_FEATURE_DIM,
            hidden=rnn_hidden,
            layers=rnn_layers,
            dropout=dropout
        )
    elif group == 'G':
        return TransformerModel(
            input_dim=TOTAL_FEATURE_DIM,
            d_model=tr_d_model,
            nhead=tr_nhead,
            num_layers=tr_layers,
            dropout=dropout
        )
    elif group == 'H':
        return Time2VecTransformerModel(
            input_dim=TOTAL_FEATURE_DIM,
            d_model=tr_d_model,
            nhead=tr_nhead,
            num_layers=tr_layers,
            dropout=dropout,
            time2vec_k=t2v_k,
        )
    else:
        raise ValueError(f"未知组别：{group}")


# ====================== 同步序列数据集（B/D/E/G/H 组） ======================

class SyncSensorDataset(Dataset):
    """
    同步插值序列数据集（B/D/E/G/H 组）。
    使用 FlightSequence.sync_data（25Hz 等间隔插值序列）。
    D 组额外提供 interp_mask（True=插值填充，用于补零+掩码）。

    【内存优化】接受可选的 norm_params，在构建窗口时直接归一化 sync_data，
    避免在外部调用 apply_normalization 为 1001 条序列各创建一份事件 dict 副本。
    对 UAV-SEAD（1001 条 × ~10 万事件）可节省约 30 GB 峰值内存。
    """

    def __init__(self, sequences, window_size: int, window_stride: int,
                 group: str = 'B', norm_params: dict = None):
        self.group = group
        self.window_size = window_size
        self.windows = []

        # 预提取归一化参数（避免循环内每次查 dict）
        if norm_params is not None:
            norm_mean = norm_params['mean'].astype(np.float32)  # (22,)
            norm_std  = norm_params['std'].astype(np.float32)   # (22,)
        else:
            norm_mean = norm_std = None

        for seq in sequences:
            if seq.sync_data is None:
                continue

            T = len(seq.sync_data)
            if T < window_size:
                continue

            # 归一化整条序列的 sync_data（numpy 广播，无 Python 循环）
            if norm_mean is not None:
                sd = ((seq.sync_data - norm_mean) / norm_std).astype(np.float32)
            else:
                sd = seq.sync_data

            for start in range(0, T - window_size + 1, window_stride):
                end = start + window_size
                feat       = sd[start:end]                          # (W, 22)
                labels     = seq.sync_labels[start:end]             # (W,)
                timestamps = seq.sync_timestamps[start:end]         # (W,)

                if group == 'D' and seq.interp_mask is not None:
                    mask = seq.interp_mask[start:end]               # (W, 22)
                else:
                    mask = np.zeros((window_size, TOTAL_FEATURE_DIM), dtype=bool)

                self.windows.append((feat.copy(), mask.copy(),
                                     labels.copy(), timestamps.copy()))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        feat, mask, labels, timestamps = self.windows[idx]
        return (
            torch.from_numpy(feat.astype(np.float32)),  # (W, 22)
            torch.from_numpy(mask),  # (W, 22) bool
            torch.from_numpy(labels.astype(np.float32)),  # (W,)
            torch.from_numpy(timestamps.astype(np.float32)),  # (W,)
        )


# ====================== 训练单折 ======================

def train_one_fold(fold_k: int, group: str, config, sequences, fold_splits,
                   device: torch.device, excel_logger: ExcelLogger,
                   writer: SummaryWriter, ts: str):
    """训练基线模型单折。
    B/E/G 组：SyncSensorDataset + BCEWithLogitsLoss（输出 logits）
    D 组（GRU-D）：SyncSensorDataset + BCELoss（模型内部有 sigmoid，输出概率）
    H 组（Time2Vec Transformer）：SyncSensorDataset + BCELoss（模型内部有 sigmoid，输出概率）
    """
    train_idx, val_idx = fold_splits[fold_k]
    train_seqs = [sequences[i] for i in train_idx]
    if getattr(config, '_cross_domain', False):
        val_seqs = config._eval_sequences
    else:
        val_seqs = [sequences[i] for i in val_idx]

    print(f"\n  [Fold {fold_k}] 训练集：{len(train_seqs)} 条，验证集：{len(val_seqs)} 条")

    # 归一化
    norm_params = compute_normalization(train_seqs, fold_k)
    norm_save_path = PROCESSED_DIR / f"norm_params_baseline_{group}_fold{fold_k}_{ts}.pkl"
    with open(norm_save_path, 'wb') as f:
        pickle.dump(norm_params, f)

    # ── 数据集构建 ───────────────────────────────────────────────────────────
    # H 组原先使用 AsyncSensorDataset（事件流格式），在 SEAD 长序列上每个窗口需要
    # 实时做事件查找、lookback 截取、delta_t 计算等复杂操作，比 SyncSensorDataset
    # 慢数十倍。改用 SyncSensorDataset：Time2Vec 仍然拿到真实绝对时间戳
    # （sync_timestamps，单位秒），只是时间戳变为 25Hz 等间隔而非事件驱动不规则；
    # 对 Time2Vec 学习时间周期模式的能力没有本质影响，训练速度与 G 组持平。
    if group == 'H':
        train_dataset = SyncSensorDataset(
            train_seqs, config.window_size, config.window_stride,
            group='H', norm_params=norm_params
        )
        val_dataset = SyncSensorDataset(
            val_seqs, config.window_size, config.window_stride,
            group='H', norm_params=norm_params
        )
    else:
        train_dataset = SyncSensorDataset(
            train_seqs, config.window_size, config.window_stride,
            group=group, norm_params=norm_params
        )
        val_dataset = SyncSensorDataset(
            val_seqs, config.window_size, config.window_stride,
            group=group, norm_params=norm_params
        )

    if len(train_dataset) == 0:
        print(f"  ⚠ Fold {fold_k} Group {group} 训练集为空，跳过")
        return None

    train_loader = build_dataloader(train_dataset, config.batch_size, True, config, device)
    val_loader = build_dataloader(val_dataset, config.batch_size, False, config, device)

    # 类别比（信息用途；Focal Loss 不再直接使用 pos_weight）
    pos_weight_val = compute_pos_weight(train_seqs)
    print(f"  [Fold {fold_k}] Group {group} 类别比 = {pos_weight_val:.2f}（正常:故障 ≈ {pos_weight_val:.1f}:1）")

    # 初始化模型
    model = build_model(group, config).to(device)

    params_k = round(sum(p.numel() for p in model.parameters()) / 1000, 1)
    print(f"  [Fold {fold_k}] Group {group} 参数量：{params_k}K")

    model = maybe_compile_model(model, config)

    baseline_lr = getattr(config, 'learning_rate_baselines', config.learning_rate)
    baseline_weight_decay = getattr(config, 'weight_decay_baselines', config.weight_decay)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=baseline_lr, weight_decay=baseline_weight_decay
    )

    # B/E/G 输出 logits；D/H 模型内部已有 sigmoid，输出概率。
    # 统一改为 Focal Loss，使基线与 LNN 的训练目标和最优选择逻辑一致。
    _logits_mode = group not in ('D', 'H')
    # Baseline 不继承 LNN 专用 alpha，避免把为了救 LNN Recall 的设置同时加给 baseline。
    focal_alpha = getattr(config, 'focal_alpha_baselines', getattr(config, 'focal_alpha', 0.25))
    focal_gamma = getattr(config, 'focal_gamma_baselines', getattr(config, 'focal_gamma', 2.0))

    def _loss_fn(pred, target):
        # 在 autocast 环境下显式转 float32，避免 log/exp 类运算在 fp16 下数值不稳。
        pred_f = pred.float()
        target_f = target.float()
        if _logits_mode:
            return focal_loss_with_logits(
                pred_f, target_f, alpha=focal_alpha, gamma=focal_gamma
            )
        return focal_loss(
            pred_f, target_f, alpha=focal_alpha, gamma=focal_gamma
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=1e-6
    )
    scaler = GradScaler('cuda', enabled=(device.type == 'cuda'))

    # 根据数据集选择正确的模型保存目录。PRE 单一训练脚本通过
    # config.model_root_override 指定独立输出目录，避免污染 5 折正式模型。
    override_root = getattr(config, 'model_root_override', None)
    if override_root:
        _model_root = Path(override_root)
    else:
        from config_paths import MODELS_BASE_SEAD as _MODELS_BASE_SEAD
        _model_root = _MODELS_BASE_SEAD if getattr(config, 'dataset', 'alfa') == 'uav_sead' \
                      else MODELS_BASE
    ckpt_dir = _model_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (_model_root / "best").mkdir(parents=True, exist_ok=True)

    # 断点续训
    start_epoch = 0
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

    # 综合评分与早停参数
    far_weight = getattr(config, 'composite_far_weight', 0.3)
    min_recall = getattr(config, 'min_recall_threshold', 0.15)
    max_far = getattr(config, 'max_far_threshold', None)
    es_window = getattr(config, 'es_smoothing_window', 5)
    es_warmup = getattr(config, 'es_warmup_epochs', 15)
    es_min_delta = getattr(config, 'es_min_delta', 0.001)
    smooth_only_valid = getattr(config, 'smooth_only_valid_scores', True)

    best_composite = -float('inf')
    best_snapshot = {
        'f1': 0.0,
        'far': float('inf'),
        'recall': 0.0,
        'auc': 0.5,
        'composite': -float('inf'),
        'epoch': None,
    }
    score_history = deque(maxlen=es_window)
    best_smooth = -float('inf')
    patience_counter = 0
    sheet_name = f"Group_{group}_Fold_{fold_k}"

    model_config = {
        'group': group,
        'fold_k': fold_k,
        'input_dim': TOTAL_FEATURE_DIM,
        'params_k': params_k,
        'pos_weight': pos_weight_val,   # 仅保留信息，不再作为损失权重
        'focal_alpha': focal_alpha,
        'focal_gamma': focal_gamma,
        'dataset': config.dataset,
        'timestamp': ts,
    }

    print(f"  [Fold {fold_k}] Group {group} Focal Loss: alpha={focal_alpha}, gamma={focal_gamma}")
    print(f"  [Fold {fold_k}] Group {group} 早停: warmup={es_warmup}, window={es_window}, "
          f"patience={config.early_stopping_patience}, min_delta={es_min_delta}, "
          f"smooth_only_valid={smooth_only_valid}, max_far={max_far}")

    for epoch in range(start_epoch, config.epochs):
        # ===== 训练阶段 =====
        model.train()
        total_loss = 0.0
        n_batches = 0

        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            batch = [t.to(device, non_blocking=True) for t in batch]

            with autocast('cuda', enabled=(device.type == 'cuda')):
                # SyncSensorDataset 统一返回 (feat, mask, labels, timestamps)
                feat, mask, labels, timestamps = batch
                if group == 'D':
                    pred = model(feat, mask).squeeze(-1)
                elif group == 'H':
                    # H 组：Time2Vec 用 sync_timestamps（真实绝对时间，25Hz等间隔）
                    pred = model(feat, timestamps).squeeze(-1)
                else:
                    pred = model(feat).squeeze(-1)
                loss = _loss_fn(pred, labels)
                loss_scaled = loss / config.grad_accum_steps

            scaler.scale(loss_scaled).backward()
            total_loss += loss.item()
            n_batches += 1

            if (batch_idx + 1) % config.grad_accum_steps == 0 or \
                    (batch_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        train_loss = total_loss / max(n_batches, 1)

        # ===== 验证阶段 =====
        model.eval()
        val_loss = 0.0
        all_probs, all_labels, all_ts = [], [], []

        with torch.no_grad():
            with autocast('cuda', enabled=(device.type == 'cuda')):
                for batch in val_loader:
                    batch = [t.to(device, non_blocking=True) for t in batch]
                    feat, mask, labels, timestamps = batch
                    if group == 'D':
                        pred = model(feat, mask).squeeze(-1)
                    elif group == 'H':
                        pred = model(feat, timestamps).squeeze(-1)
                    else:
                        pred = model(feat).squeeze(-1)
                    loss = _loss_fn(pred, labels)
                    val_loss += loss.item()

                    if _logits_mode:
                        probs = torch.sigmoid(pred)
                    else:
                        probs = pred  # already sigmoid
                    all_probs.append(probs.cpu().float().numpy().ravel())
                    all_labels.append(labels.cpu().numpy().ravel())
                    all_ts.append(timestamps.cpu().numpy().ravel())

        val_loss /= max(len(val_loader), 1)
        all_probs = np.concatenate(all_probs)
        all_labels = np.concatenate(all_labels)
        all_ts = np.concatenate(all_ts)

        val_metrics = compute_all_metrics(
            all_labels.astype(int), all_probs, all_ts,
            threshold=config.fault_threshold
        )

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        composite = compute_composite_score(
            val_metrics['f1'], val_metrics['recall'], val_metrics['far_pct'],
            far_weight=far_weight, min_recall=min_recall, max_far=max_far
        )
        is_valid_for_best = (
            np.isfinite(composite) and
            val_metrics['recall'] >= min_recall and
            composite > -1.0 and
            (max_far is None or val_metrics['far_pct'] <= max_far)
        )
        if (not smooth_only_valid) or is_valid_for_best:
            score_history.append(composite)
        smooth_composite = float(np.mean(score_history)) if len(score_history) > 0 else float(composite)

        writer.add_scalar(f'Loss/train_{group}_fold{fold_k}', train_loss, epoch)
        writer.add_scalar(f'Loss/val_{group}_fold{fold_k}', val_loss, epoch)
        writer.add_scalar(f'F1/val_{group}_fold{fold_k}', val_metrics['f1'], epoch)
        writer.add_scalar(f'FAR/val_{group}_fold{fold_k}', val_metrics['far_pct'], epoch)
        writer.add_scalar(f'Recall/val_{group}_fold{fold_k}', val_metrics['recall'], epoch)
        writer.add_scalar(f'AUC/val_{group}_fold{fold_k}', val_metrics['auc'], epoch)
        writer.add_scalar(f'Composite/val_{group}_fold{fold_k}', composite, epoch)
        writer.add_scalar(f'Composite_smooth/{group}_fold{fold_k}', smooth_composite, epoch)

        # compute_composite_score 在低 Recall 或可选高 FAR 时返回 -1.0。
        # is_valid_for_best 已在综合评分处计算，退化 epoch 不允许保存为 best。
        is_best = False
        if is_valid_for_best and composite > best_composite + es_min_delta:
            best_composite = composite
            best_snapshot = {
                'f1': val_metrics['f1'],
                'far': val_metrics['far_pct'],
                'recall': val_metrics['recall'],
                'auc': val_metrics['auc'],
                'composite': composite,
                'epoch': epoch,
            }
            is_best = True
            patience_counter = 0

            best_path = _model_root / "best" / f"group{group}_fold{fold_k}_best_{ts}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': get_model_state_dict(model),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'composite_score': composite,
                'norm_params': norm_params,
                'model_config': model_config,
            }, best_path)

            config_json_path = _model_root / "best" / f"group{group}_fold{fold_k}_best_{ts}_config.json"
            with open(config_json_path, 'w', encoding='utf-8') as f:
                json.dump({
                    **model_config,
                    'best_composite': best_composite,
                    'best_val_f1': best_snapshot['f1'],
                    'best_val_far': best_snapshot['far'],
                    'best_val_recall': best_snapshot['recall'],
                    'best_val_auc': best_snapshot['auc'],
                    'epoch': epoch,
                }, f, indent=2)

        # 低 Recall 退化 epoch 不允许刷新 best，也不允许作为 early stopping 的有效改善信号。
        if epoch >= es_warmup and is_best:
            if smooth_composite > best_smooth:
                best_smooth = smooth_composite
        elif epoch >= es_warmup:
            if is_valid_for_best and smooth_composite > best_smooth + es_min_delta:
                best_smooth = smooth_composite
                patience_counter = 0
            else:
                patience_counter += 1

        if (epoch + 1) % max(1, config.epochs // 10) == 0:
            ckpt_path = ckpt_dir / f"group{group}_fold{fold_k}_epoch{epoch + 1:03d}_{ts}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': get_model_state_dict(model),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_metrics': val_metrics,
                'composite_score': composite,
            }, ckpt_path)

        excel_logger.log_epoch(
            sheet_name, epoch + 1, train_loss, val_loss,
            val_metrics, current_lr, is_best, composite_score=composite
        )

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
                f"FAR: {val_metrics['far_pct']:.2f}% | AUC: {val_metrics['auc']:.4f} | "
                f"Comp: {composite:.4f} (smooth: {smooth_composite:.4f}) | "
                f"LR: {current_lr:.2e}{warmup_tag}{invalid_tag}"
                + (" ★" if is_best else "")
            )

        if patience_counter >= config.early_stopping_patience:
            print(
                f"  [Fold {fold_k}] Early stopping 触发 "
                f"（patience={config.early_stopping_patience}，epoch={epoch + 1}）"
            )
            break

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
        f"AUC={best_snapshot['auc']:.4f}, "
        f"Epoch={best_snapshot.get('epoch', '?')})"
    )
    return best_snapshot['f1']

# ====================== 主函数 ======================

def main():
    parser = argparse.ArgumentParser(description='训练基线模型（B/D/E/G/H 组）')
    parser.add_argument('--group', choices=['B', 'D', 'E', 'G', 'H'], default=None,
                        help='只训练指定组（默认 B/D/E/G/H 全部）')
    parser.add_argument('--fold', type=int, default=None,
                        help='只训练指定折（0-4）')
    parser.add_argument('--resume', action='store_true',
                        help='断点续训')
    parser.add_argument('--dataset', default=None,
                        help='数据集名称（覆盖 config.yaml）')
    parser.add_argument('--config', default=None,
                        help='配置文件路径')
    parser.add_argument('--eval_dataset', default=None,
                        help='跨域评估：验证集数据集，默认与训练集相同')
    parser.add_argument('--subsample_ratio', type=float, default=None,
                        help='每折训练集比例采样（如 0.4），SEAD 推荐 0.4；验证集不采样')
    parser.add_argument('--subsample_min_per_type', type=int, default=10,
                        help='每种故障类型最少保留条数（默认 10）；与 --subsample_ratio 配合使用')
    parser.add_argument('--launch_tb', action='store_true',
                        help='训练开始时后台启动 TensorBoard（localhost:6006）')
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else None
    config = load_config(config_path, dataset_hint=args.dataset)
    if args.dataset:
        config.dataset = args.dataset
    config.eval_dataset = args.eval_dataset

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    print(f"\n{'=' * 60}")
    print(f"基线模型训练程序 · 数据集：{config.dataset} · 时间：{ts}")
    print(f"{'=' * 60}\n")

    device = setup_performance(config)

    print("正在加载数据集...")
    sequences = load_dataset(config.dataset, config.parse_workers)
    print(f"✓ 加载完成：{len(sequences)} 条序列")
    _cross = config.eval_dataset and config.eval_dataset != config.dataset
    if _cross:
        eval_sequences = load_dataset(config.eval_dataset, config.parse_workers)
        print(f"✓ 跨域验证集（{config.eval_dataset}）：{len(eval_sequences)} 条")
        config._eval_sequences = eval_sequences
        config._cross_domain = True
    else:
        config._eval_sequences = None
        config._cross_domain = False

    fold_splits = get_fold_splits(sequences, n_splits=5, seed=config.seed)

    # ── 训练集比例采样 ────────────────────────────────────────────────────────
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

    groups_to_train = [args.group] if args.group else ['B', 'D', 'E', 'G', 'H']
    groups_str = ''.join(groups_to_train)

    # log 命名：包含组名
    excel_path = RESULTS_LOG / f"baselines_training_log_{groups_str}_{ts}.xlsx"
    excel_logger = ExcelLogger(excel_path)
    tb_logdir = RESULTS_LOG
    writer = SummaryWriter(log_dir=str(tb_logdir / f"tb_baselines_{groups_str}_{ts}"))

    print(f"\n  📊 TensorBoard 命令：tensorboard --logdir \"{tb_logdir}\" --port 6006\n")
    if args.launch_tb:
        import subprocess as _sp
        try:
            _sp.Popen(['tensorboard', '--logdir', str(tb_logdir), '--port', '6006'],
                      stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
            print("  ✓ TensorBoard 已在后台启动\n")
        except FileNotFoundError:
            print("  ⚠ tensorboard 未找到\n")

    for group in groups_to_train:
        group_names = {
            'B': 'LSTM+Interp（标准基线）',
            'D': 'GRU-D（Che et al. 2018，缺失值时间衰减）',
            'E': 'GRU+Interp（标准基线）',
            'G': 'Transformer+Sinusoidal PE（标准基线）',
            'H': 'Time2Vec Transformer（时间感知 Transformer）',
        }
        print(f"\n{'=' * 40}")
        print(f"训练 Group {group}（{group_names[group]}）")
        print(f"{'=' * 40}")

        folds_to_skip = set()
        if args.resume:
            _resume_root = MODELS_BASE_SEAD if config.dataset == 'uav_sead' else MODELS_BASE
            for fold_k in range(5):
                existing = list((_resume_root / "best").glob(
                    f"group{group}_fold{fold_k}_best_*.pth"
                ))
                if existing:
                    print(f"  ↳ Fold {fold_k} 已有最优模型，跳过（--resume 模式）")
                    folds_to_skip.add(fold_k)

        folds_to_run = [args.fold] if args.fold is not None else list(range(5))

        for fold_k in folds_to_run:
            if fold_k not in folds_to_skip:
                train_one_fold(fold_k, group, config, sequences, fold_splits,
                               device, excel_logger, writer, ts)

    excel_logger.close()
    writer.close()

    print(f"\n{'=' * 60}")
    print(f"✓ 基线训练完成！Excel 日志：{excel_path.name}")
    print(f"{'=' * 60}\n")


if __name__ == '__main__':
    main()