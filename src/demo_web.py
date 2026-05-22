#!/usr/bin/env python3
"""
demo_web.py — Unified Web Demo for UAV/LNN Fault Detection
===========================================================

This Streamlit app replaces the old split demo.py / pre_demo.py / demo_excel.py workflow.
It lets you:
  1. choose dataset and sequence from the project cache/data,
  2. choose one primary model and optionally one comparison model,
  3. run inference on the selected sequence,
  4. preview a full timeline and an animation-like sliding window,
  5. export demo_excel-compatible Excel, PNG/PDF timeline figures, metrics, and a ZIP bundle,
  6. export demo_excel-style monitor snapshots, GIF, and MP4 directly inside this app.

Recommended run command from project root:
  streamlit run src/demo_web.py

Required packages:
  pip install streamlit plotly openpyxl

Notes:
  - This app is intentionally written as a self-contained integration layer. It imports the
    project modules in src/ and does not require modifying train/evaluate code.
  - It scans both five-fold and PRE model directories; therefore demo.py and pre_demo.py are
    no longer separated in the UI.
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
# Streamlit / PyTorch compatibility switches must be set before importing streamlit.
# 1) Disable Streamlit source watcher to avoid torch.classes.__path__ inspection noise.
# 2) Keep project-local Streamlit runs quiet without touching user-level config.
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
import re
import shutil
import sys
import tempfile
import zipfile
import subprocess
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
# Work around Streamlit watcher trying to inspect torch.classes.__path__._path on some PyTorch builds.
try:
    torch.classes.__path__ = []  # type: ignore[attr-defined]
except Exception:
    pass
import yaml

# Matplotlib must use a non-interactive backend inside Streamlit.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def configure_cjk_font() -> Tuple[Optional[str], Optional[font_manager.FontProperties]]:
    """Configure Matplotlib to render Chinese labels on Windows/macOS/Linux.

    The demo annotates exported figures/videos with Chinese labels such as
    "真实故障发生" and "报警". Matplotlib's default DejaVu Sans does not contain
    CJK glyphs, so we explicitly register common system fonts when available.
    No font file is bundled or distributed; this only uses fonts already present
    on the user's machine.
    """
    preferred_names = [
        "Microsoft YaHei", "SimHei", "SimSun",
        "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC",
        "Source Han Sans SC", "Source Han Sans CN", "WenQuanYi Micro Hei",
        "PingFang SC", "Heiti SC", "Hiragino Sans GB", "Arial Unicode MS",
    ]

    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    local_appdata = Path(os.environ.get("LOCALAPPDATA", "")) if os.environ.get("LOCALAPPDATA") else None
    candidate_paths = [
        # Windows Simplified Chinese fonts
        system_root / "Fonts" / "msyh.ttc",
        system_root / "Fonts" / "msyhbd.ttc",
        system_root / "Fonts" / "simhei.ttf",
        system_root / "Fonts" / "simsun.ttc",
        system_root / "Fonts" / "Deng.ttf",
        system_root / "Fonts" / "Dengb.ttf",
        # macOS fonts
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
        # Linux/Noto/Source Han common locations
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    ]
    if local_appdata is not None:
        candidate_paths.extend([
            local_appdata / "Microsoft" / "Windows" / "Fonts" / "msyh.ttc",
            local_appdata / "Microsoft" / "Windows" / "Fonts" / "simhei.ttf",
        ])

    chosen_name: Optional[str] = None
    chosen_prop: Optional[font_manager.FontProperties] = None

    for font_path in candidate_paths:
        try:
            if font_path.exists():
                font_manager.fontManager.addfont(str(font_path))
                prop = font_manager.FontProperties(fname=str(font_path))
                chosen_name = prop.get_name()
                chosen_prop = prop
                break
        except Exception:
            continue

    if chosen_name is None:
        installed = {f.name for f in font_manager.fontManager.ttflist}
        for name in preferred_names:
            if name in installed:
                chosen_name = name
                chosen_prop = font_manager.FontProperties(family=name)
                break

    if chosen_name:
        # Put the CJK font first, then keep DejaVu for Latin/math fallback.
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = [chosen_name, "DejaVu Sans", "Arial", "Liberation Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return chosen_name, chosen_prop


CJK_FONT_NAME, CJK_FONT_PROP = configure_cjk_font()


def cjk_font_kwargs() -> dict:
    return {"fontproperties": CJK_FONT_PROP} if CJK_FONT_PROP is not None else {}

try:
    import streamlit as st
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "demo_web.py requires Streamlit. Install it with: pip install streamlit plotly openpyxl"
    ) from exc

try:
    import plotly.graph_objects as go
except Exception as exc:  # pragma: no cover
    raise RuntimeError("demo_web.py requires Plotly. Install it with: pip install plotly") from exc


# ──────────────────────────────────────────────────────────────────────────────
# Project path bootstrap
# ──────────────────────────────────────────────────────────────────────────────

THIS_FILE = Path(__file__).resolve()
if THIS_FILE.parent.name == "src":
    SRC_DIR = THIS_FILE.parent
    PROJECT_ROOT = SRC_DIR.parent
else:
    PROJECT_ROOT = THIS_FILE.parent
    SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Project imports. Keep them after sys.path setup.
from data_loader import (  # type: ignore
    TOTAL_FEATURE_DIM,
    apply_normalization,
    compute_normalization,
    load_dataset,
)
from metrics import compute_detection_latency_ms, compute_f1, compute_far  # type: ignore
from train_lnn import (  # type: ignore
    AsyncSensorDataset,
    LNNModel,
    get_lnn_dataset_kwargs,
    get_lnn_input_dim,
)
from train_baselines import (  # type: ignore
    GRUModel,
    LSTMModel,
    SyncSensorDataset,
    TransformerModel,
    Time2VecTransformerModel,
)

try:
    from train_baselines import GRUDModel  # type: ignore
except Exception:  # older project versions
    GRUDModel = None  # type: ignore

try:
    from train_baselines import LSTMMaskingModel  # type: ignore
except Exception:
    LSTMMaskingModel = None  # type: ignore


# ──────────────────────────────────────────────────────────────────────────────
# Constants / labels
# ──────────────────────────────────────────────────────────────────────────────

GROUP_NAMES = {
    "A": "LNN-Raw",
    "B": "LSTM+Interp",
    "C": "LNN-UniformΔt",
    "D": "GRU-D",
    "E": "GRU+Interp",
    "G": "Transformer",
    "H": "Time2Vec-T",
    "F": "EKF",
}

MODEL_SCAN_DIRS = [
    ("PRE-LNN-SEAD", PROJECT_ROOT / "models" / "pre_lnn_sead" / "best"),
    ("PRE-Base-SEAD", PROJECT_ROOT / "models" / "pre_baselines_sead" / "best"),
    ("PRE-LNN-ALFA", PROJECT_ROOT / "models" / "pre_lnn" / "best"),
    ("PRE-Base-ALFA", PROJECT_ROOT / "models" / "pre_baselines" / "best"),
    ("LNN-SEAD", PROJECT_ROOT / "models" / "lnn_sead" / "best"),
    ("Base-SEAD", PROJECT_ROOT / "models" / "baselines_sead" / "best"),
    ("LNN-ALFA", PROJECT_ROOT / "models" / "lnn" / "best"),
    ("Base-ALFA", PROJECT_ROOT / "models" / "baselines" / "best"),
]


@dataclass
class ModelInfo:
    path: Path
    source: str
    group: str
    fold: int
    val_f1: float
    params_k: float
    train_ts: str
    norm_params: Optional[dict]
    dataset_hint: str

    @property
    def group_name(self) -> str:
        return GROUP_NAMES.get(self.group, self.group)

    @property
    def label(self) -> str:
        return (
            f"{self.source} | {self.group}:{self.group_name} | fold {self.fold} | "
            f"F1={self.val_f1:.4f} | {self.path.name}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Config / model loading helpers
# ──────────────────────────────────────────────────────────────────────────────


def load_config(config_path: Optional[Path] = None, dataset_hint: Optional[str] = None) -> SimpleNamespace:
    if config_path is None:
        candidate = PROJECT_ROOT / ("config_sead.yaml" if dataset_hint == "uav_sead" else "config_alfa.yaml")
        config_path = candidate if candidate.exists() else PROJECT_ROOT / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)


def _cfg(config: SimpleNamespace, name: str, fallback_name: Optional[str] = None, default=None):
    if hasattr(config, name):
        return getattr(config, name)
    if fallback_name and hasattr(config, fallback_name):
        return getattr(config, fallback_name)
    return default


def _baseline_dims(config: SimpleNamespace) -> dict:
    return {
        "rnn_hidden": int(_cfg(config, "baseline_lstm_hidden", "lstm_hidden", 128)),
        "rnn_layers": int(_cfg(config, "baseline_lstm_layers", "lstm_layers", 2)),
        "grud_layers": int(_cfg(config, "baseline_grud_layers", None, 1)),
        "dropout": float(_cfg(config, "baseline_dropout", "lstm_dropout", 0.1)),
        "tr_d_model": int(_cfg(config, "baseline_transformer_d_model", "transformer_d_model", 64)),
        "tr_nhead": int(_cfg(config, "baseline_transformer_nhead", "transformer_nhead", 4)),
        "tr_layers": int(_cfg(config, "baseline_transformer_layers", "transformer_layers", 2)),
        "t2v_k": int(_cfg(config, "baseline_time2vec_k", "time2vec_k", 32)),
    }


def normalize_state_dict_for_eval(state_dict: dict) -> dict:
    if state_dict and all(str(k).startswith("_orig_mod.") for k in state_dict.keys()):
        return {str(k)[len("_orig_mod."):]: v for k, v in state_dict.items()}
    return state_dict


def infer_dataset_hint_from_source(source: str) -> str:
    return "uav_sead" if "SEAD" in source.upper() else "alfa"


def parse_group_and_fold(path: Path) -> Tuple[str, int]:
    # Expected: groupA_fold0_best_xxx.pth
    group_match = re.search(r"group([A-Z])", path.name)
    fold_match = re.search(r"fold(\d+)", path.name)
    group = group_match.group(1) if group_match else "?"
    fold = int(fold_match.group(1)) if fold_match else 0
    return group, fold


@st.cache_data(show_spinner=False)
def discover_models_cached() -> List[dict]:
    models: List[dict] = []
    seen = set()
    for source, best_dir in MODEL_SCAN_DIRS:
        if not best_dir.exists():
            continue
        for pth in sorted(best_dir.glob("group*_fold*_best_*.pth")):
            key = str(pth.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                ckpt = torch.load(pth, map_location="cpu", weights_only=False)
                group, fold = parse_group_and_fold(pth)
                train_ts = pth.name.split("best_")[-1].replace(".pth", "") if "best_" in pth.name else "?"
                models.append({
                    "path": str(pth),
                    "source": source,
                    "group": group,
                    "fold": fold,
                    "val_f1": float(ckpt.get("val_f1", 0.0) or 0.0),
                    "params_k": float(ckpt.get("params_k", 0.0) or 0.0),
                    "train_ts": train_ts,
                    "norm_params": ckpt.get("norm_params"),
                    "dataset_hint": infer_dataset_hint_from_source(source),
                })
            except Exception:
                # Keep scanning even if one checkpoint is incompatible/corrupt.
                continue
    return models


def model_dict_to_info(d: dict) -> ModelInfo:
    return ModelInfo(
        path=Path(d["path"]),
        source=d["source"],
        group=d["group"],
        fold=int(d["fold"]),
        val_f1=float(d["val_f1"]),
        params_k=float(d["params_k"]),
        train_ts=d.get("train_ts", "?"),
        norm_params=d.get("norm_params"),
        dataset_hint=d.get("dataset_hint", "alfa"),
    )


@st.cache_resource(show_spinner=False)
def load_model_cached(path_str: str, config_dict_json: str, device_name: str):
    # Streamlit cache args must be hashable; config is passed as JSON.
    cfg = SimpleNamespace(**json.loads(config_dict_json))
    device = torch.device(device_name)
    path = Path(path_str)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    group, _ = parse_group_and_fold(path)
    bd = _baseline_dims(cfg)

    if group in ("A", "C"):
        mc = ckpt.get("model_config", {}) or {}
        input_dim = int(mc.get("input_dim", get_lnn_input_dim(cfg)))
        model = LNNModel(input_dim, int(cfg.lnn_units), dropout=getattr(cfg, "lnn_dropout", 0.0))
    elif group == "B":
        model = LSTMModel(TOTAL_FEATURE_DIM, bd["rnn_hidden"], bd["rnn_layers"], bd["dropout"])
    elif group == "D":
        if GRUDModel is not None:
            model = GRUDModel(TOTAL_FEATURE_DIM, bd["rnn_hidden"], bd["grud_layers"], bd["dropout"])
        elif LSTMMaskingModel is not None:
            model = LSTMMaskingModel(TOTAL_FEATURE_DIM, bd["rnn_hidden"], bd["rnn_layers"], bd["dropout"])
        else:
            raise RuntimeError("Group D requested, but neither GRUDModel nor LSTMMaskingModel is available.")
    elif group == "E":
        model = GRUModel(TOTAL_FEATURE_DIM, bd["rnn_hidden"], bd["rnn_layers"], bd["dropout"])
    elif group == "G":
        model = TransformerModel(TOTAL_FEATURE_DIM, bd["tr_d_model"], bd["tr_nhead"], bd["tr_layers"], bd["dropout"])
    elif group == "H":
        model = Time2VecTransformerModel(
            TOTAL_FEATURE_DIM,
            bd["tr_d_model"],
            bd["tr_nhead"],
            bd["tr_layers"],
            bd["dropout"],
            time2vec_k=bd["t2v_k"],
        )
    else:
        raise ValueError(f"Unsupported model group: {group}")

    model.load_state_dict(normalize_state_dict_for_eval(ckpt["model_state_dict"]))
    model.to(device).eval()
    return model


def config_to_json(config: SimpleNamespace) -> str:
    # Only simple yaml fields are needed for model construction/datasets.
    return json.dumps(vars(config), ensure_ascii=False, sort_keys=True, default=str)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset helpers
# ──────────────────────────────────────────────────────────────────────────────


@st.cache_resource(show_spinner=True)
def load_sequences_cached(dataset: str, parse_workers: int) -> list:
    return load_dataset(dataset, parse_workers=parse_workers)


def sequence_summary_df(sequences: list) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(sequences):
        ts = getattr(s, "sync_timestamps", None)
        if ts is not None and len(ts) > 0:
            duration = float(ts[-1] - ts[0])
            n_steps = len(ts)
        else:
            duration = np.nan
            n_steps = 0
        rows.append({
            "idx": i,
            "seq_id": getattr(s, "seq_id", f"seq_{i}"),
            "fault_type": getattr(s, "fault_type", "?"),
            "duration_s": duration,
            "sync_steps": n_steps,
        })
    return pd.DataFrame(rows)



# ──────────────────────────────────────────────────────────────────────────────
# Evaluate / pre_evaluate PKL helpers
# ──────────────────────────────────────────────────────────────────────────────

BASELINE_GROUPS_FOR_RANKING = ["B", "D", "E", "G", "H"]
PKL_METRIC_COLUMNS = ["f1", "precision", "recall", "far", "latency_ms", "auc", "params_k"]


def _safe_float(x, default=np.nan) -> float:
    try:
        if x is None:
            return float(default)
        v = float(x)
        return v if np.isfinite(v) else float(default)
    except Exception:
        return float(default)


def _flatten_numeric_values(value) -> List[float]:
    """Return a flat list of finite floats from nested list/tuple/ndarray/scalar values."""
    out: List[float] = []
    if value is None:
        return out
    if isinstance(value, np.ndarray):
        value = value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        for item in value:
            out.extend(_flatten_numeric_values(item))
        return out
    if isinstance(value, dict):
        # Some future/modified PKLs may store {'f1': value, ...} instead of raw numbers.
        for key in ("f1", "F1", "f1_mean", "F1_mean"):
            if key in value:
                return _flatten_numeric_values(value.get(key))
        return out
    v = _safe_float(value)
    if np.isfinite(v):
        out.append(v)
    return out


def _normalise_group_key(group) -> str:
    g = str(group).strip()
    if g in GROUP_NAMES:
        return g
    reverse = {v: k for k, v in GROUP_NAMES.items()}
    return reverse.get(g, g)


@st.cache_data(show_spinner=False)
def load_evaluate_pkl_from_path_cached(path_str: str, mtime_ns: int) -> dict:
    """Load an evaluate/pre_evaluate pickle file. mtime_ns is part of the cache key."""
    del mtime_ns
    with open(path_str, "rb") as f:
        return pickle.load(f)


def load_evaluate_pkl(uploaded_file, path_str: str) -> Tuple[Optional[dict], str, Optional[str]]:
    """Load PKL from Streamlit uploader first, otherwise from local path."""
    if uploaded_file is not None:
        try:
            return pickle.loads(uploaded_file.getvalue()), uploaded_file.name, None
        except Exception as exc:
            return None, getattr(uploaded_file, "name", "uploaded pkl"), f"上传的 PKL 读取失败：{exc}"

    path_str = (path_str or "").strip().strip('"').strip("'")
    if not path_str:
        return None, "", None
    p = Path(path_str)
    if not p.exists():
        return None, str(p), f"PKL 文件不存在：{p}"
    try:
        return load_evaluate_pkl_from_path_cached(str(p), p.stat().st_mtime_ns), str(p), None
    except Exception as exc:
        return None, str(p), f"PKL 文件读取失败：{exc}"


def extract_pkl_fault_f1_rows(data: dict) -> pd.DataFrame:
    """
    Extract per-fault-type F1 rows from evaluate/pre_evaluate PKL.

    Expected structure:
      data['all_results'][group][fold_entry]['fault_f1'][fault_type] = [f1, ...]
    """
    rows = []
    all_results = data.get("all_results", {}) if isinstance(data, dict) else {}
    if not isinstance(all_results, dict):
        return pd.DataFrame(rows)

    for group, fold_entries in all_results.items():
        group = _normalise_group_key(group)
        if group not in GROUP_NAMES:
            continue
        if isinstance(fold_entries, dict):
            fold_entries = [fold_entries]
        if not isinstance(fold_entries, (list, tuple)):
            continue
        for fold_entry in fold_entries:
            if not isinstance(fold_entry, dict):
                continue
            fold_k = fold_entry.get("fold_k", fold_entry.get("fold", np.nan))
            fault_f1 = fold_entry.get("fault_f1", {}) or {}
            if not isinstance(fault_f1, dict):
                continue
            for fault_type, values in fault_f1.items():
                for v in _flatten_numeric_values(values):
                    rows.append({
                        "group": group,
                        "model": GROUP_NAMES.get(group, group),
                        "fold": fold_k,
                        "fault_type": str(fault_type),
                        "f1": float(v),
                    })
    return pd.DataFrame(rows)


def extract_pkl_overall_rows(data: dict) -> pd.DataFrame:
    """Extract fold-level overall metrics from data['all_results']."""
    rows = []
    all_results = data.get("all_results", {}) if isinstance(data, dict) else {}
    if not isinstance(all_results, dict):
        return pd.DataFrame(rows)

    for group, fold_entries in all_results.items():
        group = _normalise_group_key(group)
        if group not in GROUP_NAMES:
            continue
        if isinstance(fold_entries, dict):
            fold_entries = [fold_entries]
        if not isinstance(fold_entries, (list, tuple)):
            continue
        for fold_entry in fold_entries:
            if not isinstance(fold_entry, dict):
                continue
            row = {
                "group": group,
                "model": GROUP_NAMES.get(group, group),
                "fold": fold_entry.get("fold_k", fold_entry.get("fold", np.nan)),
            }
            for col in PKL_METRIC_COLUMNS:
                row[col] = _safe_float(fold_entry.get(col))
            rows.append(row)
    return pd.DataFrame(rows)


def build_pkl_fault_type_ranking(fault_rows: pd.DataFrame) -> pd.DataFrame:
    """Build fault-type ranking focused on LNN-Raw (group A)."""
    if fault_rows.empty:
        return pd.DataFrame()

    summary = (
        fault_rows.groupby(["fault_type", "group", "model"], dropna=False)
        .agg(n=("f1", "count"), mean_f1=("f1", "mean"), median_f1=("f1", "median"), min_f1=("f1", "min"), max_f1=("f1", "max"))
        .reset_index()
    )
    mean_pivot = summary.pivot_table(index="fault_type", columns="group", values="mean_f1", aggfunc="mean")
    n_pivot = summary.pivot_table(index="fault_type", columns="group", values="n", aggfunc="sum")

    rows = []
    for fault_type in mean_pivot.index:
        lnn_a = _safe_float(mean_pivot.loc[fault_type, "A"] if "A" in mean_pivot.columns else np.nan)
        lnn_c = _safe_float(mean_pivot.loc[fault_type, "C"] if "C" in mean_pivot.columns else np.nan)
        baseline_vals = {}
        for g in BASELINE_GROUPS_FOR_RANKING:
            if g in mean_pivot.columns:
                v = _safe_float(mean_pivot.loc[fault_type, g])
                if np.isfinite(v):
                    baseline_vals[g] = v
        if baseline_vals:
            best_base_group = max(baseline_vals, key=baseline_vals.get)
            best_base = baseline_vals[best_base_group]
            advantage = lnn_a - best_base if np.isfinite(lnn_a) else np.nan
        else:
            best_base_group, best_base, advantage = "", np.nan, np.nan

        row = {
            "fault_type": fault_type,
            "A_LNN_Raw_mean_f1": lnn_a,
            "A_n": int(n_pivot.loc[fault_type, "A"]) if "A" in n_pivot.columns and pd.notna(n_pivot.loc[fault_type, "A"]) else 0,
            "C_LNN_UniformDt_mean_f1": lnn_c,
            "best_baseline_group": best_base_group,
            "best_baseline_model": GROUP_NAMES.get(best_base_group, best_base_group),
            "best_baseline_mean_f1": best_base,
            "LNN_advantage_vs_best_baseline": advantage,
            "rank_score": (lnn_a if np.isfinite(lnn_a) else -1.0) + 0.5 * (advantage if np.isfinite(advantage) else 0.0),
        }
        for g in ["B", "D", "E", "G", "H"]:
            row[f"{g}_{GROUP_NAMES.get(g, g)}_mean_f1"] = _safe_float(mean_pivot.loc[fault_type, g]) if g in mean_pivot.columns else np.nan
        rows.append(row)

    ranking = pd.DataFrame(rows)
    if ranking.empty:
        return ranking
    return ranking.sort_values(["A_LNN_Raw_mean_f1", "LNN_advantage_vs_best_baseline", "A_n"], ascending=[False, False, False]).reset_index(drop=True)


def build_pkl_overall_summary(overall_rows: pd.DataFrame) -> pd.DataFrame:
    if overall_rows.empty:
        return pd.DataFrame()
    agg_map = {}
    for col in PKL_METRIC_COLUMNS:
        if col in overall_rows.columns:
            agg_map[f"{col}_mean"] = (col, "mean")
            agg_map[f"{col}_std"] = (col, "std")
    return (
        overall_rows.groupby(["group", "model"], dropna=False)
        .agg(**agg_map)
        .reset_index()
        .sort_values("f1_mean", ascending=False if "f1_mean" in agg_map else True)
    )


def extract_pkl_sequence_metrics(data: dict) -> pd.DataFrame:
    """
    Optional future-compatible reader for single-sequence metrics.

    The current evaluate/pre_evaluate PKL usually does not contain seq_id-level metrics.
    If a modified PKL contains 'sequence_metrics' / 'per_sequence' / 'seq_metrics', this
    function enables demo-level filtering without needing another code change.
    """
    if not isinstance(data, dict):
        return pd.DataFrame()
    raw = None
    for key in ("sequence_metrics", "per_sequence", "seq_metrics", "demo_candidates"):
        if key in data:
            raw = data.get(key)
            break
    if raw is None:
        return pd.DataFrame()

    rows = []
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    elif isinstance(raw, list):
        df = pd.DataFrame([r for r in raw if isinstance(r, dict)])
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        r = dict(item)
                        r.setdefault("source_key", k)
                        rows.append(r)
            elif isinstance(v, dict):
                r = dict(v)
                r.setdefault("source_key", k)
                rows.append(r)
        df = pd.DataFrame(rows)
    else:
        return pd.DataFrame()

    if df.empty:
        return df
    rename_map = {
        "seq": "seq_id",
        "sequence_id": "seq_id",
        "fault": "fault_type",
        "group_name": "model",
        "alarm_time": "alarm_time_s",
        "latency": "latency_ms",
        "far_pct": "far",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    if "group" in df.columns:
        df["group"] = df["group"].map(_normalise_group_key)
    elif "model" in df.columns:
        reverse = {v: k for k, v in GROUP_NAMES.items()}
        df["group"] = df["model"].map(lambda x: reverse.get(str(x), str(x)))
    return df


def dataframe_sheets_to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, df in sheets.items():
            safe_name = re.sub(r"[\\/*?:\[\]]", "_", str(name))[:31] or "Sheet"
            df.to_excel(writer, index=False, sheet_name=safe_name)
    return output.getvalue()


# ──────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ──────────────────────────────────────────────────────────────────────────────


def inference_autocast(device: torch.device):
    """Version-safe autocast wrapper; avoids deprecated torch.cuda.amp.autocast warnings."""
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return nullcontext()



@torch.no_grad()
def infer_lnn_sequence(model, seq, norm_params, config: SimpleNamespace, device: torch.device, is_constant_dt: bool = False) -> np.ndarray:
    from torch.utils.data import DataLoader
    seq_norm = apply_normalization([seq], norm_params)[0]
    group = "C" if is_constant_dt else "A"
    ds = AsyncSensorDataset(
        [seq_norm],
        int(config.window_size),
        int(config.window_stride),
        group=group,
        constant_dt=getattr(config, "sync_step_ms", 40) / 1000.0,
        **get_lnn_dataset_kwargs(config),
    )
    if len(ds) == 0:
        return np.zeros(len(seq.sync_timestamps), dtype=float)
    loader = DataLoader(ds, batch_size=int(config.batch_size), shuffle=False, num_workers=0)
    all_probs = []
    for x, delta_t, labels, timestamps in loader:
        x = x.to(device)
        delta_t = delta_t.to(device)
        with inference_autocast(device):
            p = model(x, delta_t).squeeze(-1).detach().cpu().float().numpy()
        all_probs.append(p.reshape(-1))
    raw = np.concatenate(all_probs) if all_probs else np.array([0.0])
    T = len(seq.sync_timestamps)
    return np.interp(np.arange(T), np.linspace(0, T - 1, len(raw)), raw).astype(float)


@torch.no_grad()
def infer_sync_sequence(model, seq, norm_params, group: str, config: SimpleNamespace, device: torch.device) -> np.ndarray:
    from torch.utils.data import DataLoader
    seq_norm = apply_normalization([seq], norm_params)[0]
    ds = SyncSensorDataset([seq_norm], int(config.window_size), int(config.window_stride), group=group)
    if len(ds) == 0:
        return np.zeros(len(seq.sync_timestamps), dtype=float)
    loader = DataLoader(ds, batch_size=int(config.batch_size), shuffle=False, num_workers=0)
    all_probs = []
    for feat, mask, labels, timestamps in loader:
        feat = feat.to(device)
        mask = mask.to(device)
        with inference_autocast(device):
            if group == "D":
                pred = model(feat, mask).squeeze(-1)
                p = pred
            else:
                pred = model(feat).squeeze(-1)
                p = torch.sigmoid(pred)
        all_probs.append(p.detach().cpu().float().numpy().reshape(-1))
    raw = np.concatenate(all_probs) if all_probs else np.array([0.0])
    T = len(seq.sync_timestamps)
    return np.interp(np.arange(T), np.linspace(0, T - 1, len(raw)), raw).astype(float)


@torch.no_grad()
def infer_h_sequence(model, seq, norm_params, config: SimpleNamespace, device: torch.device) -> np.ndarray:
    from torch.utils.data import DataLoader
    seq_norm = apply_normalization([seq], norm_params)[0]
    ds = AsyncSensorDataset([seq_norm], int(config.window_size), int(config.window_stride), group="A")
    if len(ds) == 0:
        return np.zeros(len(seq.sync_timestamps), dtype=float)
    loader = DataLoader(ds, batch_size=int(config.batch_size), shuffle=False, num_workers=0)
    all_probs = []
    for x, delta_t, labels, timestamps in loader:
        x = x.to(device)
        timestamps = timestamps.to(device)
        with inference_autocast(device):
            p = model(x, timestamps).squeeze(-1).detach().cpu().float().numpy()
        all_probs.append(p.reshape(-1))
    raw = np.concatenate(all_probs) if all_probs else np.array([0.0])
    T = len(seq.sync_timestamps)
    return np.interp(np.arange(T), np.linspace(0, T - 1, len(raw)), raw).astype(float)


def infer_model_on_sequence(model_info: ModelInfo, seq, config: SimpleNamespace, device: torch.device) -> np.ndarray:
    model = load_model_cached(str(model_info.path), config_to_json(config), device.type)
    norm_params = model_info.norm_params if model_info.norm_params is not None else compute_normalization([seq])
    if model_info.group in ("A", "C"):
        return infer_lnn_sequence(model, seq, norm_params, config, device, is_constant_dt=(model_info.group == "C"))
    if model_info.group == "H":
        return infer_h_sequence(model, seq, norm_params, config, device)
    return infer_sync_sequence(model, seq, norm_params, model_info.group, config, device)


# ──────────────────────────────────────────────────────────────────────────────
# Metrics / export helpers
# ──────────────────────────────────────────────────────────────────────────────


def safe_col(arr: np.ndarray, idx: int, default: float = 0.0) -> np.ndarray:
    if arr is None or arr.ndim != 2 or arr.shape[1] <= idx:
        return np.full((arr.shape[0],), default) if arr is not None and arr.ndim == 2 else np.array([])
    return arr[:, idx]


def fault_onset_relative(seq, t_rel: np.ndarray, labels: np.ndarray) -> float:
    try:
        t0 = float(seq.sync_timestamps[0])
        ft = float(seq.fault_time_sec)
        if math.isfinite(ft):
            return ft - t0
    except Exception:
        pass
    if len(labels) and np.any(labels == 1):
        return float(t_rel[np.where(labels == 1)[0][0]])
    return float("inf")


def first_alarm_time(t_rel: np.ndarray, probs: np.ndarray, threshold: float) -> Optional[float]:
    idx = np.where(probs >= threshold)[0]
    return float(t_rel[idx[0]]) if len(idx) else None


def signed_alarm_delay_ms(alarm_t: Optional[float], fault_onset: float) -> Optional[float]:
    """Delay from fault onset to first alarm; early alarms are negative.

    This is intentionally different from metrics.compute_detection_latency_ms(),
    which only measures the first detection after the true fault starts and is
    therefore non-negative. For demo visualization, the signed value is clearer:
      alarm before fault onset  -> negative ms
      alarm exactly at onset    -> 0 ms
      alarm after onset         -> positive ms
    """
    if alarm_t is None or not math.isfinite(fault_onset):
        return None
    return float((alarm_t - fault_onset) * 1000.0)


def format_signed_ms(value: Optional[float]) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:+.0f} ms"


def compute_metrics_for_probs(seq, probs: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(seq.sync_labels).astype(int)
    t_rel = np.asarray(seq.sync_timestamps, dtype=float) - float(seq.sync_timestamps[0])
    f1d = compute_f1(labels, probs, threshold)
    far = compute_far(labels, probs, threshold)
    post_fault_lat = compute_detection_latency_ms(labels, probs, t_rel, threshold)
    alarm_t = first_alarm_time(t_rel, probs, threshold)
    fault_t = fault_onset_relative(seq, t_rel, labels)
    signed_delay = signed_alarm_delay_ms(alarm_t, fault_t)
    return {
        "f1": float(f1d.get("f1", 0.0)),
        "precision": float(f1d.get("precision", 0.0)),
        "recall": float(f1d.get("recall", 0.0)),
        "far_pct": float(far),
        # In the demo table, latency_ms means first-alarm delay relative to
        # fault onset, so early alarms are shown as negative values.
        "latency_ms": signed_delay,
        # Keep the official post-fault latency for reference/export.
        "post_fault_latency_ms": float(post_fault_lat),
        "alarm_time_s": alarm_t,
    }


def make_demo_dataframe(seq, primary_info: ModelInfo, primary_probs: np.ndarray,
                        compare_info: Optional[ModelInfo] = None,
                        compare_probs: Optional[np.ndarray] = None) -> pd.DataFrame:
    t_rel = np.asarray(seq.sync_timestamps, dtype=float) - float(seq.sync_timestamps[0])
    sync = np.asarray(seq.sync_data)
    labels = np.asarray(seq.sync_labels).astype(int)
    df = pd.DataFrame({
        "time_sec": t_rel,
        # Keep demo_excel-compatible names. For UAV-SEAD, column 12 can be baro_alt;
        # the visual role is still a sensor trend line.
        "accel_z": safe_col(sync, 5),
        "airspeed": safe_col(sync, 12),
        "gyro_x": safe_col(sync, 0),
        "true_label": labels,
        "fault_onset": fault_onset_relative(seq, t_rel, labels),
    })

    # demo_excel.py expects prob_lnn and optional prob_baseline.
    if primary_info.group in ("A", "C", "H"):
        df["prob_lnn"] = primary_probs
    else:
        # Ensure demo_excel can still open single baseline exports.
        df["prob_lnn"] = primary_probs
        df["prob_baseline"] = primary_probs

    safe_primary_name = re.sub(r"[^A-Za-z0-9_]+", "_", primary_info.group_name).strip("_")
    df[f"prob_primary_{safe_primary_name}"] = primary_probs

    if compare_info is not None and compare_probs is not None:
        df["prob_baseline"] = compare_probs
        safe_cmp_name = re.sub(r"[^A-Za-z0-9_]+", "_", compare_info.group_name).strip("_")
        df[f"prob_compare_{safe_cmp_name}"] = compare_probs

    return df


def dataframe_to_excel_bytes(df: pd.DataFrame, metrics_df: pd.DataFrame, metadata: dict) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Demo_Data", index=False)
        metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
        pd.DataFrame([metadata]).to_excel(writer, sheet_name="Metadata", index=False)
    return bio.getvalue()


def make_metrics_df(metrics_map: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, m in metrics_map.items():
        row = {"model": name}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)


def build_timeline_figure(seq, probs_map: Dict[str, np.ndarray], threshold: float, window: Optional[Tuple[float, float]] = None):
    t_rel = np.asarray(seq.sync_timestamps, dtype=float) - float(seq.sync_timestamps[0])
    sync = np.asarray(seq.sync_data)
    labels = np.asarray(seq.sync_labels).astype(int)
    fault_t = fault_onset_relative(seq, t_rel, labels)

    if window is not None:
        lo, hi = window
        mask = (t_rel >= lo) & (t_rel <= hi)
    else:
        mask = np.ones_like(t_rel, dtype=bool)

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(t_rel[mask], safe_col(sync, 12)[mask], linewidth=1.0, label="Sensor-12 / Airspeed")
    axes[0].set_ylabel("Sensor-12")
    axes[0].legend(loc="upper left", fontsize=8)

    axes[1].plot(t_rel[mask], safe_col(sync, 5)[mask], linewidth=1.0, label="Accel-Z")
    axes[1].plot(t_rel[mask], safe_col(sync, 0)[mask], linewidth=0.8, alpha=0.8, label="Gyro-X")
    axes[1].set_ylabel("IMU")
    axes[1].legend(loc="upper left", fontsize=8)

    for label, probs in probs_map.items():
        axes[2].plot(t_rel[mask], probs[mask], linewidth=1.3, label=label)
        alarm_t = first_alarm_time(t_rel, probs, threshold)
        if alarm_t is not None and (window is None or (window[0] <= alarm_t <= window[1])):
            lat_ms = signed_alarm_delay_ms(alarm_t, fault_t)
            axes[2].axvline(alarm_t, linestyle=":", alpha=0.6)
            axes[2].annotate(
                f"{label}\n{format_signed_ms(lat_ms)}" if lat_ms is not None else label,
                xy=(alarm_t, threshold),
                xytext=(alarm_t + max(0.4, (t_rel[-1] - t_rel[0]) * 0.03), 0.72),
                arrowprops=dict(arrowstyle="->", linewidth=0.8),
                fontsize=8,
            )
    axes[2].axhline(threshold, color="red", linestyle="--", linewidth=0.8, alpha=0.8, label=f"Threshold={threshold}")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].set_ylabel("P(Fault)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper left", fontsize=8)

    for ax in axes:
        if math.isfinite(fault_t) and (window is None or (window[0] <= fault_t <= window[1])):
            ax.axvline(fault_t, color="red", linestyle="--", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25)

    fig.suptitle(f"Fault Detection Demo | {getattr(seq, 'seq_id', '')} | {getattr(seq, 'fault_type', '')}", fontsize=11)
    fig.subplots_adjust(hspace=0.22, top=0.90, bottom=0.08)
    return fig


def fig_to_bytes(fig, fmt: str = "png", dpi: int = 160) -> bytes:
    bio = io.BytesIO()
    fig.savefig(bio, format=fmt, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return bio.getvalue()


def build_plotly_full(seq, probs_map: Dict[str, np.ndarray], threshold: float) -> go.Figure:
    t_rel = np.asarray(seq.sync_timestamps, dtype=float) - float(seq.sync_timestamps[0])
    sync = np.asarray(seq.sync_data)
    labels = np.asarray(seq.sync_labels).astype(int)
    fault_t = fault_onset_relative(seq, t_rel, labels)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_rel, y=safe_col(sync, 5), mode="lines", name="Accel-Z", yaxis="y1"))
    fig.add_trace(go.Scatter(x=t_rel, y=safe_col(sync, 12), mode="lines", name="Sensor-12/Airspeed", yaxis="y1"))
    for name, probs in probs_map.items():
        fig.add_trace(go.Scatter(x=t_rel, y=probs, mode="lines", name=name, yaxis="y2"))
    fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="threshold", row=None, col=None)
    if math.isfinite(fault_t):
        fig.add_vline(x=fault_t, line_dash="dash", line_color="red", annotation_text="fault onset")
    fig.update_layout(
        title="Full timeline",
        xaxis_title="Time (s)",
        yaxis=dict(title="Sensor", side="left"),
        yaxis2=dict(title="P(Fault)", side="right", overlaying="y", range=[-0.05, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=520,
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig


def build_zip_bytes(files: Dict[str, bytes]) -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return bio.getvalue()


# ──────────────────────────────────────────────────────────────────────────────
# Integrated demo_excel-style monitor / animation helpers
# ──────────────────────────────────────────────────────────────────────────────

DEMO_THRESHOLD_DEFAULT = 0.5
DEMO_WINDOW_SEC = 8.0
DEMO_EXPORT_RESOLUTIONS = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "2K": (2560, 1440),
    "4K": (3840, 2160),
}
DEMO_C = {
    "lnn": "#00C8FF",
    "baseline": "#FF8C42",
    "threshold": "#FF3B3B",
    "fault": "#FF4466",
    "accel": "#7BCFB8",
    "airspeed": "#B0B8FF",
    "gyro": "#FFD166",
    "bg": "#080D18",
    "panel": "#0E1625",
    "grid": "#1A2540",
    "border": "#263354",
    "text": "#D8E4F8",
    "dim": "#4A6080",
    "green": "#00E676",
    "alarm_bg": "#1A0408",
    "alarm": "#FF1744",
}


def validate_demo_excel_df(df: pd.DataFrame) -> None:
    required = ["time_sec", "prob_lnn", "true_label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Demo Excel 缺少必要列：{missing}；当前列：{list(df.columns)}")


def generate_sample_demo_data(
    duration: float = 45.0,
    dt: float = 0.04,
    fault_onset: float = 24.0,
    lnn_tau: float = 0.6,
    base_tau: float = 3.8,
) -> pd.DataFrame:
    """Integrated version of demo_excel.py sample generation; no external call needed."""
    rng = np.random.default_rng(42)
    t = np.arange(0, duration, dt)
    n = len(t)
    fault_mask = (t >= fault_onset).astype(float)
    elapsed = np.maximum(0.0, t - fault_onset)

    accel_z = 9.81 + 0.12 * np.sin(2 * np.pi * 0.4 * t) + 0.06 * rng.standard_normal(n)
    airspeed = 13.5 + 0.4 * np.sin(2 * np.pi * 0.08 * t) + 0.08 * rng.standard_normal(n)
    gyro_x = 0.015 * np.sin(2 * np.pi * 1.1 * t) + 0.008 * rng.standard_normal(n)

    accel_z += (0.7 * np.sin(2 * np.pi * 3.5 * t) + 0.3 * rng.standard_normal(n) + 0.25) * fault_mask
    airspeed += -1.2 * (1 - np.exp(-elapsed * 0.35)) * fault_mask
    gyro_x += (0.18 * np.sin(2 * np.pi * 4.0 * t) + 0.06 * rng.standard_normal(n)) * fault_mask

    def noise(scale: float) -> np.ndarray:
        return scale * np.clip(rng.standard_normal(n), -2, 2)

    prob_lnn = np.where(
        fault_mask,
        np.clip(0.96 * (1 - np.exp(-elapsed / lnn_tau)) + 0.02 + noise(0.015), 0, 1),
        np.clip(0.02 + noise(0.012), 0, 0.15),
    )
    prob_baseline = np.where(
        fault_mask,
        np.clip(0.90 * (1 - np.exp(-elapsed / base_tau)) + 0.03 + noise(0.025), 0, 1),
        np.clip(0.03 + noise(0.015), 0, 0.18),
    )
    return pd.DataFrame({
        "time_sec": t,
        "accel_z": accel_z,
        "airspeed": airspeed,
        "gyro_x": gyro_x,
        "prob_lnn": prob_lnn,
        "prob_baseline": prob_baseline,
        "true_label": fault_mask.astype(int),
        "fault_onset": fault_onset,
    })


def normalize_for_demo(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return arr
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    rng = hi - lo
    if not np.isfinite(rng) or rng < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / rng * 2 - 1


def demo_excel_alarm_summary(df: pd.DataFrame, threshold: float = DEMO_THRESHOLD_DEFAULT) -> pd.DataFrame:
    validate_demo_excel_df(df)
    t = df["time_sec"].to_numpy(dtype=float)
    label = df["true_label"].to_numpy(dtype=int)
    if "fault_onset" in df.columns and len(df):
        fault_onset = float(df["fault_onset"].iloc[0])
    elif np.any(label == 1):
        fault_onset = float(t[np.where(label == 1)[0][0]])
    else:
        fault_onset = float("inf")

    rows = []
    for col, name in [("prob_lnn", "LNN-Raw"), ("prob_baseline", "Baseline")]:
        if col not in df.columns:
            continue
        probs = df[col].to_numpy(dtype=float)
        idx = np.where(probs >= threshold)[0]
        alarm_t = float(t[idx[0]]) if len(idx) else None
        latency_ms = signed_alarm_delay_ms(alarm_t, fault_onset)
        rows.append({"model": name, "alarm_time_s": alarm_t, "latency_ms": latency_ms})
    return pd.DataFrame(rows)


def build_demo_excel_monitor_static(
    df: pd.DataFrame,
    threshold: float = DEMO_THRESHOLD_DEFAULT,
    fault_type: str = "Fault",
    current_t: Optional[float] = None,
    compare: bool = True,
    figsize: Tuple[float, float] = (16, 8),
) -> plt.Figure:
    """Dark demo_excel-style monitor snapshot rendered directly inside the web app.

    The probability panel highlights three kinds of key events for presentation:
      1) true fault onset,
      2) first threshold crossing of LNN,
      3) first threshold crossing of the comparison model.
    """
    validate_demo_excel_df(df)
    t = df["time_sec"].to_numpy(dtype=float)
    label = df["true_label"].to_numpy(dtype=int)
    p_lnn = df["prob_lnn"].to_numpy(dtype=float)
    has_base = compare and "prob_baseline" in df.columns
    p_base = df["prob_baseline"].to_numpy(dtype=float) if has_base else None
    accel = df["accel_z"].to_numpy(dtype=float) if "accel_z" in df.columns else np.zeros_like(t)
    airspeed = df["airspeed"].to_numpy(dtype=float) if "airspeed" in df.columns else np.zeros_like(t)
    gyro = df["gyro_x"].to_numpy(dtype=float) if "gyro_x" in df.columns else np.zeros_like(t)

    if "fault_onset" in df.columns and len(df):
        fault_onset = float(df["fault_onset"].iloc[0])
    elif np.any(label == 1):
        fault_onset = float(t[np.where(label == 1)[0][0]])
    else:
        fault_onset = float("inf")
    if current_t is None:
        current_t = float(t[-1]) if len(t) else 0.0
    idx = int(np.searchsorted(t, current_t, side="right") - 1)
    idx = max(0, min(idx, len(t) - 1))

    lo = max(float(t[0]), current_t - DEMO_WINDOW_SEC * 0.7)
    hi = min(float(t[-1]), lo + DEMO_WINDOW_SEC)
    mask = (t >= lo) & (t <= hi)
    if not mask.any():
        mask[:] = True

    lnn_idx = np.where(p_lnn >= threshold)[0]
    lnn_alarm_t = float(t[lnn_idx[0]]) if len(lnn_idx) else None
    base_alarm_t = None
    if has_base and p_base is not None:
        base_idx = np.where(p_base >= threshold)[0]
        base_alarm_t = float(t[base_idx[0]]) if len(base_idx) else None

    fig = plt.figure(figsize=figsize, facecolor=DEMO_C["bg"])
    gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1], height_ratios=[1, 1.25], hspace=0.08, wspace=0.05)
    ax_sen = fig.add_subplot(gs[0, 0])
    ax_prob = fig.add_subplot(gs[1, 0], sharex=ax_sen)
    ax_stat = fig.add_subplot(gs[:, 1])

    for ax in (ax_sen, ax_prob):
        ax.set_facecolor(DEMO_C["panel"])
        ax.grid(True, color=DEMO_C["grid"], linewidth=0.5, alpha=0.7)
        ax.tick_params(colors=DEMO_C["dim"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(DEMO_C["border"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax_stat.set_facecolor(DEMO_C["panel"])
    for sp in ax_stat.spines.values():
        sp.set_color(DEMO_C["border"])
    ax_stat.axis("off")

    fig.suptitle("UAV-SEAD · Real-Time Fault Detection Monitor · LNN vs Baseline", fontsize=12, color=DEMO_C["lnn"], y=0.97)
    ax_sen.plot(t[mask], normalize_for_demo(accel)[mask], color=DEMO_C["accel"], lw=1.2, label="Accel-Z (norm.)")
    ax_sen.plot(t[mask], normalize_for_demo(airspeed)[mask], color=DEMO_C["airspeed"], lw=1.2, label="Airspeed/Sensor (norm.)", alpha=0.8)
    ax_sen.plot(t[mask], normalize_for_demo(gyro)[mask], color=DEMO_C["gyro"], lw=1.0, label="Gyro-X (norm.)", alpha=0.75)
    ax_sen.set_ylim(-1.6, 1.9)
    ax_sen.set_ylabel("Sensor Channels", color=DEMO_C["dim"], fontsize=8)
    ax_sen.legend(loc="upper left", fontsize=7.5, facecolor=DEMO_C["panel"], edgecolor=DEMO_C["border"], labelcolor=DEMO_C["text"])

    ax_prob.plot(t[mask], p_lnn[mask], color=DEMO_C["lnn"], lw=2.1, label="LNN-Raw (Ours)")
    if has_base and p_base is not None:
        ax_prob.plot(t[mask], p_base[mask], color=DEMO_C["baseline"], lw=1.5, ls="--", label="Baseline")
    ax_prob.axhline(threshold, color=DEMO_C["threshold"], lw=0.9, ls=":", alpha=0.9)
    if math.isfinite(fault_onset):
        ax_sen.axvline(fault_onset, color=DEMO_C["fault"], lw=1.1, ls="--", alpha=0.75)
        ax_prob.axvline(fault_onset, color=DEMO_C["fault"], lw=1.1, ls="--", alpha=0.75, label="Fault onset")
    if lnn_alarm_t is not None:
        ax_prob.axvline(lnn_alarm_t, color=DEMO_C["lnn"], lw=1.6, alpha=0.8)
    if base_alarm_t is not None:
        ax_prob.axvline(base_alarm_t, color=DEMO_C["baseline"], lw=1.3, ls="-.", alpha=0.75)
    ax_prob.set_xlim(lo, hi)
    ax_prob.set_ylim(-0.04, 1.12)
    ax_prob.set_ylabel("P(Fault)", color=DEMO_C["dim"], fontsize=8)
    ax_prob.set_xlabel("Flight Time (s)", color=DEMO_C["dim"], fontsize=8)
    ax_prob.legend(loc="upper left", fontsize=7.5, facecolor=DEMO_C["panel"], edgecolor=DEMO_C["border"], labelcolor=DEMO_C["text"])

    lnn_lat = signed_alarm_delay_ms(lnn_alarm_t, fault_onset)
    base_lat = signed_alarm_delay_ms(base_alarm_t, fault_onset)
    p_now = p_lnn[idx]
    p_base_now = p_base[idx] if has_base and p_base is not None else None

    event_specs = []
    if math.isfinite(fault_onset):
        event_specs.append({
            "name": "真实故障发生",
            "time": fault_onset,
            "color": DEMO_C["fault"],
            "y": 1.02,
            "xshift": -1.2,
        })
    if lnn_alarm_t is not None:
        event_specs.append({
            "name": f"LNN报警\n{format_signed_ms(lnn_lat)}",
            "time": lnn_alarm_t,
            "color": DEMO_C["lnn"],
            "y": 0.86,
            "xshift": 0.25,
        })
    if base_alarm_t is not None:
        event_specs.append({
            "name": f"Baseline报警\n{format_signed_ms(base_lat)}",
            "time": base_alarm_t,
            "color": DEMO_C["baseline"],
            "y": 0.72,
            "xshift": 0.25,
        })

    x_span = max(1e-3, hi - lo)
    for spec in event_specs:
        ev_t = spec["time"]
        if ev_t is None or not (lo <= ev_t <= hi):
            continue
        y_target = threshold if "报警" in spec["name"] else 0.98
        ax_prob.scatter([ev_t], [y_target], color=spec["color"], s=22, zorder=6)
        text_x = min(hi - 0.02 * x_span, max(lo + 0.02 * x_span, ev_t + spec.get("xshift", 0.2)))
        ax_prob.annotate(
            spec["name"],
            xy=(ev_t, y_target),
            xytext=(text_x, spec["y"]),
            color=spec["color"],
            fontsize=8,
            **cjk_font_kwargs(),
            ha="left" if text_x >= ev_t else "right",
            va="center",
            arrowprops=dict(arrowstyle="->", color=spec["color"], lw=1.0, shrinkA=0, shrinkB=2),
            bbox=dict(boxstyle="round,pad=0.20", facecolor=DEMO_C["panel"], edgecolor=spec["color"], linewidth=0.8, alpha=0.95),
        )

    text_lines = [
        ("┌─ DETECTION STATUS ─────────────", DEMO_C["border"], 8),
        ("FLIGHT TIME", DEMO_C["dim"], 7),
        (f"{t[idx]:7.3f} s", DEMO_C["text"], 15),
        ("SCENARIO", DEMO_C["dim"], 7),
        (fault_type, DEMO_C["airspeed"], 9),
        ("── LNN-RAW (OURS) ──────────────", DEMO_C["lnn"], 7),
        (f"P = {p_now:.4f}", DEMO_C["text"], 12),
        ((("⚠ FAULT DETECTED" if p_now >= threshold else "✓ Normal")), DEMO_C["alarm"] if p_now >= threshold else DEMO_C["green"], 9),
        (f"Detection delay: {format_signed_ms(lnn_lat)}", DEMO_C["lnn"], 8),
    ]
    if has_base and p_base_now is not None:
        text_lines.extend([
            ("── BASELINE ───────────────────", DEMO_C["baseline"], 7),
            (f"P = {p_base_now:.4f}", DEMO_C["text"], 12),
            ((("⚠ FAULT DETECTED" if p_base_now >= threshold else "✓ Normal")), DEMO_C["alarm"] if p_base_now >= threshold else DEMO_C["green"], 9),
            (f"Detection delay: {format_signed_ms(base_lat)}", DEMO_C["baseline"], 8),
        ])
    y = 0.98
    for txt, color, size in text_lines:
        ax_stat.text(0.06, y, txt, transform=ax_stat.transAxes, color=color, fontsize=size, fontfamily="monospace", va="top", fontweight="bold" if size >= 12 else "normal")
        y -= 0.055 if size < 10 else 0.075
    if p_now >= threshold:
        ax_stat.text(0.5, 0.08, "FAULT DETECTED", transform=ax_stat.transAxes, color=DEMO_C["alarm"], fontsize=11, fontweight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.45", facecolor=DEMO_C["alarm_bg"], edgecolor=DEMO_C["alarm"], linewidth=1.2))

    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.08, top=0.93, wspace=0.08, hspace=0.12)
    return fig


def _get_demo_export_resolution(label: str) -> Tuple[int, int]:
    return DEMO_EXPORT_RESOLUTIONS.get(label, DEMO_EXPORT_RESOLUTIONS["1080p"])


def _compute_demo_focus_window(df: pd.DataFrame, threshold: float, compare: bool) -> Tuple[float, float, Optional[float], Optional[float]]:
    validate_demo_excel_df(df)
    t = df["time_sec"].to_numpy(dtype=float)
    label = df["true_label"].to_numpy(dtype=int)
    if "fault_onset" in df.columns and len(df):
        fault_onset = float(df["fault_onset"].iloc[0])
    elif np.any(label == 1):
        fault_onset = float(t[np.where(label == 1)[0][0]])
    else:
        fault_onset = float("inf")

    p_lnn = df["prob_lnn"].to_numpy(dtype=float)
    lnn_idx = np.where(p_lnn >= threshold)[0]
    lnn_alarm_t = float(t[lnn_idx[0]]) if len(lnn_idx) else None

    base_alarm_t = None
    if compare and "prob_baseline" in df.columns:
        p_base = df["prob_baseline"].to_numpy(dtype=float)
        base_idx = np.where(p_base >= threshold)[0]
        base_alarm_t = float(t[base_idx[0]]) if len(base_idx) else None

    if math.isfinite(fault_onset):
        alarm_candidates = [x for x in (lnn_alarm_t, base_alarm_t) if x is not None]
        if alarm_candidates:
            focus_end = max(max(alarm_candidates), fault_onset + 1.0)
        else:
            focus_end = min(float(t[-1]), fault_onset + 5.0)
        focus_start = float(fault_onset)
        focus_end = float(min(float(t[-1]), max(focus_start, focus_end)))
    else:
        focus_start = float(t[0])
        focus_end = float(t[-1])
    return focus_start, focus_end, lnn_alarm_t, base_alarm_t


def _build_demo_frame_times(
    t: np.ndarray,
    fps: int,
    normal_speed: float,
    focus_start: float,
    focus_end: float,
    focus_speed: float = 1.25,
    hard_cap: int = 9000,
) -> List[float]:
    start_t = float(t[0])
    end_t = float(t[-1])
    fps = max(1, min(60, int(fps)))
    normal_speed = max(0.1, float(normal_speed))
    focus_speed = max(0.1, float(focus_speed))

    def step_for_time(cur_t: float) -> float:
        if focus_start <= cur_t <= focus_end:
            return focus_speed / fps
        return normal_speed / fps

    frame_times: List[float] = [start_t]
    cur_t = start_t
    guard = 0
    while cur_t < end_t and guard < hard_cap:
        cur_t += step_for_time(cur_t)
        if cur_t > end_t:
            cur_t = end_t
        frame_times.append(float(cur_t))
        guard += 1
        if end_t - cur_t < 1e-9:
            break

    if frame_times[-1] != end_t:
        frame_times.append(end_t)
    return frame_times


def build_demo_excel_animation_bytes(
    df: pd.DataFrame,
    fault_type: str,
    speed: float = 2.0,
    compare: bool = True,
    threshold: float = DEMO_THRESHOLD_DEFAULT,
    fmt: str = "mp4",
    fps: int = 24,
    resolution_label: str = "1080p",
) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Generate MP4/GIF directly with presentation-oriented controls.

    Export behavior:
      - user chooses output FPS in [1, 60]
      - user chooses video resolution (720p / 1080p / 2K / 4K)
      - the critical interval from fault onset to the last shown model alarm is
        always rendered at 1.25x speed for readability, while the rest of the
        timeline uses the user-selected speed.
    """
    validate_demo_excel_df(df)
    if fmt == "mp4" and shutil.which("ffmpeg") is None:
        return None, "未检测到 ffmpeg，无法生成 MP4。可改用 GIF，或安装 ffmpeg 后重试。"

    t = df["time_sec"].to_numpy(dtype=float)
    if len(t) < 2:
        return None, "时间序列太短，无法生成动画。"

    width_px, height_px = _get_demo_export_resolution(resolution_label)
    figsize = (width_px / 100.0, height_px / 100.0)

    focus_start, focus_end, _, _ = _compute_demo_focus_window(df, threshold, compare)
    frame_times = _build_demo_frame_times(
        t,
        fps=int(fps),
        normal_speed=float(speed),
        focus_start=float(focus_start),
        focus_end=float(focus_end),
        focus_speed=1.25,
    )
    if len(frame_times) > 9000:
        return None, f"导出帧数过多（{len(frame_times)} 帧），请降低 FPS、降低分辨率或提高非关键段播放速度后重试。"

    try:
        import imageio.v2 as imageio
    except Exception:
        imageio = None

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        frame_paths: List[Path] = []
        for k, current_t in enumerate(frame_times):
            snap = build_demo_excel_monitor_static(
                df,
                threshold=threshold,
                fault_type=fault_type,
                current_t=float(current_t),
                compare=compare,
                figsize=figsize,
            )
            fp = td_path / f"frame_{k:05d}.png"
            # Fixed pixel output: save at 100 DPI after setting figsize from preset.
            snap.savefig(fp, dpi=100, bbox_inches=None, facecolor=DEMO_C["bg"])
            plt.close(snap)
            frame_paths.append(fp)

        if fmt == "gif":
            if imageio is None:
                return None, "未安装 imageio，无法生成 GIF。"
            out = td_path / "demo.gif"
            frames = [imageio.imread(str(fp)) for fp in frame_paths]
            imageio.mimsave(str(out), frames, duration=1.0 / max(1, min(60, int(fps))))
            return out.read_bytes(), None

        out = td_path / "demo.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(max(1, min(60, int(fps)))),
            "-i", str(td_path / "frame_%05d.png"),
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "28",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out),
        ]
        completed = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if completed.returncode != 0 or not out.exists():
            return None, "ffmpeg 调用失败，可先导出 GIF，或检查 ffmpeg 是否可用。"
        return out.read_bytes(), None

# ──────────────────────────────────────────────────────────────────────────────
# Streamlit UI
# ──────────────────────────────────────────────────────────────────────────────


def main():
    st.set_page_config(page_title="UAV Fault Detection Demo", layout="wide")
    st.title("UAV Fault Detection Unified Demo")
    st.caption("整合 demo.py / pre_demo.py / demo_excel.py：自选模型、自选样本、在线预览、导出 Excel/图像/指标/视频；Demo Excel 动画已内置，不再外部调用。")

    with st.sidebar:
        st.header("1. 数据与运行设置")
        dataset = st.selectbox("数据集", ["uav_sead", "alfa"], index=0)
        default_config = PROJECT_ROOT / ("config_sead.yaml" if dataset == "uav_sead" else "config_alfa.yaml")
        config_path_str = st.text_input("配置文件", value=str(default_config))

        # parse_workers affects data parsing/cache keys. Keep it staged so changing
        # the widget does not immediately trigger a full load_dataset rerun.
        if "applied_parse_workers" not in st.session_state:
            st.session_state["applied_parse_workers"] = 0
        if "pending_parse_workers" not in st.session_state:
            st.session_state["pending_parse_workers"] = int(st.session_state["applied_parse_workers"])
        st.number_input(
            "parse_workers（待应用）",
            min_value=0,
            max_value=16,
            step=1,
            key="pending_parse_workers",
            help="只影响数据解析并行数；点击下方按钮后才重新加载数据，避免每次微调都触发 dataload。",
        )
        if st.button("应用 parse_workers 并重新加载数据"):
            new_workers = int(st.session_state["pending_parse_workers"])
            if new_workers != int(st.session_state["applied_parse_workers"]):
                st.session_state["applied_parse_workers"] = new_workers
                load_sequences_cached.clear()
                st.session_state.pop("last_result", None)
                st.rerun()
        parse_workers = int(st.session_state["applied_parse_workers"])
        st.caption(f"当前生效 parse_workers = {parse_workers}")

        device_choice = st.selectbox("设备", ["cuda" if torch.cuda.is_available() else "cpu", "cpu"], index=0)
        threshold = st.slider("报警阈值", min_value=0.05, max_value=0.95, value=0.50, step=0.01)
        st.divider()
        st.header("2. 模型筛选")
        model_scope = st.multiselect(
            "模型来源",
            [x[0] for x in MODEL_SCAN_DIRS],
            default=["PRE-LNN-SEAD", "PRE-Base-SEAD"] if dataset == "uav_sead" else ["PRE-LNN-ALFA", "PRE-Base-ALFA"],
        )
        group_filter = st.multiselect("组别", list(GROUP_NAMES.keys()), default=["A", "B"])

        st.divider()
        st.header("3. 评估 PKL 筛选（可选）")
        use_eval_pkl = st.checkbox(
            "加载 evaluate / pre_evaluate 生成的 PKL",
            value=False,
            help="用于查看各故障类型上 LNN 的历史表现，并把推荐故障类型带入样本筛选。",
        )
        pkl_data = None
        pkl_source_label = ""
        pkl_fault_rows = pd.DataFrame()
        pkl_fault_ranking = pd.DataFrame()
        pkl_overall_rows = pd.DataFrame()
        pkl_overall_summary = pd.DataFrame()
        pkl_sequence_metrics = pd.DataFrame()
        pkl_default_fault_types: List[str] = []
        pkl_min_lnn_f1 = 0.0
        pkl_min_advantage = -1.0

        if use_eval_pkl:
            default_pkl_dir = PROJECT_ROOT / "results"
            pkl_path_str = st.text_input(
                "本地 PKL 路径",
                value=str(default_pkl_dir),
                help="可以填完整 .pkl 文件路径；也可以用下面上传按钮手动选择文件。",
            )
            uploaded_pkl = st.file_uploader("或上传 PKL 文件", type=["pkl", "pickle"])

            # If the user provides a directory, auto-pick the newest pkl inside it.
            candidate_path = pkl_path_str.strip().strip('"').strip("'")
            if uploaded_pkl is None and candidate_path:
                p = Path(candidate_path)
                if p.is_dir():
                    pkl_candidates = sorted(p.rglob("*.pkl"), key=lambda x: x.stat().st_mtime, reverse=True)
                    if pkl_candidates:
                        candidate_path = str(pkl_candidates[0])

            pkl_data, pkl_source_label, pkl_error = load_evaluate_pkl(uploaded_pkl, candidate_path)
            if pkl_error:
                st.warning(pkl_error)
            elif pkl_data is not None:
                pkl_fault_rows = extract_pkl_fault_f1_rows(pkl_data)
                pkl_fault_ranking = build_pkl_fault_type_ranking(pkl_fault_rows)
                pkl_overall_rows = extract_pkl_overall_rows(pkl_data)
                pkl_overall_summary = build_pkl_overall_summary(pkl_overall_rows)
                pkl_sequence_metrics = extract_pkl_sequence_metrics(pkl_data)
                st.success(f"已加载：{Path(pkl_source_label).name if pkl_source_label else 'PKL'}")

                if not pkl_fault_ranking.empty:
                    pkl_min_lnn_f1 = st.slider("推荐条件：LNN-Raw 平均 F1 ≥", 0.0, 1.0, 0.60, 0.01)
                    pkl_min_advantage = st.slider("推荐条件：相对最佳基线优势 ≥", -0.50, 0.50, 0.00, 0.01)
                    recommend_df = pkl_fault_ranking.copy()
                    recommend_df = recommend_df[
                        (recommend_df["A_LNN_Raw_mean_f1"] >= float(pkl_min_lnn_f1))
                        & (recommend_df["LNN_advantage_vs_best_baseline"] >= float(pkl_min_advantage))
                    ]
                    recommend_options = recommend_df["fault_type"].astype(str).tolist()
                    if not recommend_options:
                        recommend_options = pkl_fault_ranking["fault_type"].astype(str).head(3).tolist()
                    pkl_default_fault_types = st.multiselect(
                        "将这些 PKL 推荐故障类型带入样本筛选",
                        pkl_fault_ranking["fault_type"].astype(str).tolist(),
                        default=recommend_options[:5],
                    )
                else:
                    st.info("这个 PKL 中没有读取到 fault_f1，仍可查看整体指标。")

    try:
        config = load_config(Path(config_path_str), dataset_hint=dataset)
        config.dataset = dataset
    except Exception as exc:
        st.error(f"配置文件加载失败：{exc}")
        st.stop()

    device = torch.device(device_choice if (device_choice == "cpu" or torch.cuda.is_available()) else "cpu")

    context_sig = (dataset, str(Path(config_path_str)), int(parse_workers))
    if st.session_state.get("demo_context_sig") != context_sig:
        st.session_state["demo_context_sig"] = context_sig
        st.session_state.pop("last_result", None)

    # Model list
    all_model_dicts = discover_models_cached()
    models = [model_dict_to_info(d) for d in all_model_dicts]
    models = [m for m in models if (not model_scope or m.source in model_scope) and (not group_filter or m.group in group_filter)]

    if not models:
        st.error("没有发现符合条件的模型。请检查 models/*/best 目录。")
        st.stop()

    # Dataset list
    with st.spinner("加载序列列表/缓存..."):
        try:
            sequences = load_sequences_cached(dataset, int(parse_workers))
        except Exception as exc:
            st.error(f"数据集加载失败：{exc}")
            st.stop()
    seq_df = sequence_summary_df(sequences)

    if use_eval_pkl and pkl_data is not None:
        st.subheader("PKL 结果筛选面板")
        tabs = st.tabs(["故障类型排名", "整体指标", "单条样本指标（若 PKL 包含）"])
        with tabs[0]:
            if pkl_fault_ranking.empty:
                st.info("未在 PKL 中读取到 fault_f1。当前 evaluate/pre_evaluate 若没有逐故障类型统计，就只能看整体指标。")
            else:
                show_df = pkl_fault_ranking.copy()
                c1, c2, c3 = st.columns([1, 1, 1])
                with c1:
                    show_min_lnn = st.slider("显示：LNN-Raw 平均 F1 下限", 0.0, 1.0, float(pkl_min_lnn_f1), 0.01, key="pkl_show_min_lnn")
                with c2:
                    show_min_adv = st.slider("显示：LNN 优势下限", -0.50, 0.50, float(pkl_min_advantage), 0.01, key="pkl_show_min_adv")
                with c3:
                    sort_col = st.selectbox(
                        "排序",
                        ["A_LNN_Raw_mean_f1", "LNN_advantage_vs_best_baseline", "rank_score", "A_n"],
                        index=0,
                    )
                show_df = show_df[
                    (show_df["A_LNN_Raw_mean_f1"] >= float(show_min_lnn))
                    & (show_df["LNN_advantage_vs_best_baseline"] >= float(show_min_adv))
                ].sort_values(sort_col, ascending=False)
                st.dataframe(
                    show_df.style.format({
                        "A_LNN_Raw_mean_f1": "{:.3f}",
                        "C_LNN_UniformDt_mean_f1": "{:.3f}",
                        "best_baseline_mean_f1": "{:.3f}",
                        "LNN_advantage_vs_best_baseline": "{:+.3f}",
                        "rank_score": "{:.3f}",
                    }),
                    use_container_width=True,
                )
                st.download_button(
                    "下载 PKL 故障类型排名 Excel",
                    dataframe_sheets_to_excel_bytes({
                        "FaultType_Ranking": pkl_fault_ranking,
                        "Fault_F1_Raw": pkl_fault_rows,
                    }),
                    file_name="pkl_fault_type_lnn_ranking.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
        with tabs[1]:
            if pkl_overall_summary.empty:
                st.info("未在 PKL 中读取到 all_results 的整体指标。")
            else:
                st.dataframe(
                    pkl_overall_summary.style.format({c: "{:.4f}" for c in pkl_overall_summary.columns if c.endswith(("_mean", "_std"))}),
                    use_container_width=True,
                )
        with tabs[2]:
            if pkl_sequence_metrics.empty:
                st.info("当前 PKL 没有 seq_id 级 sequence_metrics；可以做故障类型级筛选，但不能直接从 PKL 精确挑单条 Demo 样本。")
            else:
                seqm = pkl_sequence_metrics.copy()
                st.dataframe(seqm.head(500), use_container_width=True)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.subheader("选择模型")
        primary_label = st.selectbox("主模型（通常选 A: LNN-Raw）", [m.label for m in models])
        primary_info = models[[m.label for m in models].index(primary_label)]
        compare_enabled = st.checkbox("启用对比模型（用于 prob_baseline / 双曲线演示）", value=True)
        compare_info = None
        if compare_enabled:
            compare_candidates = [m for m in models if m.path != primary_info.path]
            if compare_candidates:
                preferred_idx = next((i for i, m in enumerate(compare_candidates) if m.group == "B"), 0)
                compare_label = st.selectbox("对比模型", [m.label for m in compare_candidates], index=preferred_idx)
                compare_info = compare_candidates[[m.label for m in compare_candidates].index(compare_label)]
            else:
                st.warning("没有可用的第二个模型。")

    with col_b:
        st.subheader("选择样本")
        fault_types = sorted(seq_df["fault_type"].dropna().unique().tolist())
        pkl_defaults_in_dataset = [ft for ft in pkl_default_fault_types if ft in fault_types]
        default_fault_filter = pkl_defaults_in_dataset if pkl_defaults_in_dataset else fault_types
        selected_fault_types = st.multiselect(
            "故障类型筛选",
            fault_types,
            default=default_fault_filter,
            help="若已加载 PKL，可在侧栏把表现较好的故障类型带入这里。",
        )
        search_text = st.text_input("按 seq_id 搜索", value="")
        filtered = seq_df[seq_df["fault_type"].isin(selected_fault_types)] if selected_fault_types else seq_df

        if use_eval_pkl and not pkl_sequence_metrics.empty:
            st.caption("检测到 PKL 内含单条样本指标，可进一步按 seq_id 预筛。")
            use_seq_metric_filter = st.checkbox("按 PKL 单条样本指标筛选当前样本列表", value=False)
            if use_seq_metric_filter:
                seqm = pkl_sequence_metrics.copy()
                if "group" in seqm.columns:
                    seqm = seqm[seqm["group"].astype(str).map(_normalise_group_key) == "A"]
                if "fault_type" in seqm.columns and selected_fault_types:
                    seqm = seqm[seqm["fault_type"].astype(str).isin(selected_fault_types)]
                fcol = "f1" if "f1" in seqm.columns else None
                far_col = "far" if "far" in seqm.columns else ("far_pct" if "far_pct" in seqm.columns else None)
                lat_col = "latency_ms" if "latency_ms" in seqm.columns else None
                sm1, sm2, sm3 = st.columns(3)
                with sm1:
                    min_seq_f1 = st.slider("单条 F1 ≥", 0.0, 1.0, 0.70, 0.01, key="seq_metric_min_f1")
                with sm2:
                    max_seq_far = st.slider("单条 FAR ≤", 0.0, 100.0, 10.0, 1.0, key="seq_metric_max_far")
                with sm3:
                    max_seq_latency = st.slider("单条延迟 ≤ ms", 0.0, 30000.0, 3000.0, 100.0, key="seq_metric_max_latency")
                if fcol:
                    seqm = seqm[pd.to_numeric(seqm[fcol], errors="coerce") >= min_seq_f1]
                if far_col:
                    seqm = seqm[pd.to_numeric(seqm[far_col], errors="coerce") <= max_seq_far]
                if lat_col:
                    seqm = seqm[pd.to_numeric(seqm[lat_col], errors="coerce") <= max_seq_latency]
                if "seq_id" in seqm.columns:
                    allowed_seq_ids = set(seqm["seq_id"].astype(str))
                    filtered = filtered[filtered["seq_id"].astype(str).isin(allowed_seq_ids)]
        if search_text.strip():
            filtered = filtered[filtered["seq_id"].astype(str).str.contains(search_text.strip(), case=False, regex=False)]
        if filtered.empty:
            st.error("筛选后没有样本。")
            st.stop()
        seq_label_map = {
            f"[{int(row.idx)}] {row.fault_type} | {row.duration_s:.1f}s | {row.seq_id}": int(row.idx)
            for row in filtered.itertuples()
        }
        seq_label = st.selectbox("样本", list(seq_label_map.keys()))
        seq = sequences[seq_label_map[seq_label]]

    run = st.button("运行/刷新推理", type="primary")
    if not run and "last_result" not in st.session_state:
        st.info("选择模型和样本后点击“运行/刷新推理”。")
        st.stop()

    if run:
        result = {}
        with st.spinner("主模型推理中..."):
            primary_probs = infer_model_on_sequence(primary_info, seq, config, device)
        result["primary_info"] = primary_info
        result["primary_probs"] = primary_probs
        result["compare_info"] = compare_info

        # Always bind compare_probs in the current run.
        # The previous version only stored it in session_state, so when no
        # comparison model was selected the later export block raised:
        #   UnboundLocalError: compare_probs
        compare_probs = None
        if compare_info is not None:
            with st.spinner("对比模型推理中..."):
                compare_probs = infer_model_on_sequence(compare_info, seq, config, device)
        result["compare_probs"] = compare_probs

        result["seq_idx"] = seq_label_map[seq_label]
        result["dataset"] = dataset
        result["threshold"] = threshold
        st.session_state["last_result"] = result
    else:
        result = st.session_state["last_result"]
        seq = sequences[result["seq_idx"]]
        threshold = float(threshold)
        primary_info = result["primary_info"]
        primary_probs = result["primary_probs"]
        compare_info = result["compare_info"]
        compare_probs = result.get("compare_probs", None)

    probs_map = {primary_info.group_name: primary_probs}
    if compare_info is not None and compare_probs is not None:
        probs_map[compare_info.group_name] = compare_probs

    # Metrics
    metrics_map = {primary_info.group_name: compute_metrics_for_probs(seq, primary_probs, threshold)}
    if compare_info is not None and compare_probs is not None:
        metrics_map[compare_info.group_name] = compute_metrics_for_probs(seq, compare_probs, threshold)
    metrics_df = make_metrics_df(metrics_map)

    st.subheader("检测摘要")
    st.dataframe(metrics_df, use_container_width=True)

    # Full timeline
    st.subheader("完整时间线")
    st.plotly_chart(build_plotly_full(seq, probs_map, threshold), use_container_width=True)

    # Sliding window preview
    t_rel = np.asarray(seq.sync_timestamps, dtype=float) - float(seq.sync_timestamps[0])
    st.subheader("滚动窗口预览")
    max_t = float(t_rel[-1]) if len(t_rel) else 0.0
    preview_col1, preview_col2 = st.columns([3, 1])
    with preview_col2:
        window_sec = st.slider("窗口宽度(s)", min_value=2.0, max_value=30.0, value=8.0, step=1.0)
        current_t = st.slider("当前时刻(s)", min_value=0.0, max_value=max(max_t, 0.01), value=min(max_t, 8.0), step=0.1)
    with preview_col1:
        lo = max(0.0, current_t - window_sec * 0.7)
        hi = min(max_t, lo + window_sec)
        preview_fig = build_timeline_figure(seq, probs_map, threshold, window=(lo, hi))
        st.pyplot(preview_fig, clear_figure=True)

        preview_name_base = re.sub(
            r"[^A-Za-z0-9_\-]+",
            "_",
            f"{dataset}_{getattr(seq, 'seq_id', 'seq')}_{getattr(seq, 'fault_type', 'fault')}_{primary_info.group}_window_{lo:.1f}-{hi:.1f}s"
        ).replace(".", "p")
        preview_png_bytes = fig_to_bytes(
            build_timeline_figure(seq, probs_map, threshold, window=(lo, hi)),
            "png",
        )
        preview_pdf_bytes = fig_to_bytes(
            build_timeline_figure(seq, probs_map, threshold, window=(lo, hi)),
            "pdf",
        )
        dl_win_col1, dl_win_col2 = st.columns(2)
        with dl_win_col1:
            st.download_button(
                "下载当前窗口 PNG",
                preview_png_bytes,
                file_name=f"{preview_name_base}.png",
                mime="image/png",
                key="download_current_window_png",
            )
        with dl_win_col2:
            st.download_button(
                "下载当前窗口 PDF",
                preview_pdf_bytes,
                file_name=f"{preview_name_base}.pdf",
                mime="application/pdf",
                key="download_current_window_pdf",
            )

    # Exports
    st.subheader("导出")
    demo_df = make_demo_dataframe(seq, primary_info, primary_probs, compare_info, compare_probs)
    metadata = {
        "dataset": dataset,
        "seq_id": getattr(seq, "seq_id", ""),
        "fault_type": getattr(seq, "fault_type", ""),
        "primary_model": str(primary_info.path),
        "primary_group": primary_info.group_name,
        "compare_model": str(compare_info.path) if compare_info else "",
        "compare_group": compare_info.group_name if compare_info else "",
        "threshold": threshold,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    excel_bytes = dataframe_to_excel_bytes(demo_df, metrics_df, metadata)
    png_bytes = fig_to_bytes(build_timeline_figure(seq, probs_map, threshold), "png")
    pdf_bytes = fig_to_bytes(build_timeline_figure(seq, probs_map, threshold), "pdf")
    metrics_csv = metrics_df.to_csv(index=False).encode("utf-8-sig")
    metadata_json = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")

    base_name = re.sub(r"[^A-Za-z0-9_\-]+", "_", f"{dataset}_{getattr(seq, 'fault_type', 'fault')}_{primary_info.group}")
    export_files = {
        f"{base_name}_demo_excel.xlsx": excel_bytes,
        f"{base_name}_timeline.png": png_bytes,
        f"{base_name}_timeline.pdf": pdf_bytes,
        f"{base_name}_metrics.csv": metrics_csv,
        f"{base_name}_metadata.json": metadata_json,
    }
    zip_bytes = build_zip_bytes(export_files)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button("下载 demo_excel Excel", excel_bytes, file_name=f"{base_name}_demo_excel.xlsx")
    with d2:
        st.download_button("下载时间线 PNG", png_bytes, file_name=f"{base_name}_timeline.png")
    with d3:
        st.download_button("下载时间线 PDF", pdf_bytes, file_name=f"{base_name}_timeline.pdf")
    with d4:
        st.download_button("下载 ZIP 全部导出", zip_bytes, file_name=f"{base_name}_exports.zip")

    with st.expander("Demo Excel 风格动画/视频导出（已整合，无需外部 demo_excel.py）"):
        speed = st.number_input("非关键段播放速度（倍速）", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
        st.caption("说明：从真实故障发生到所有已显示算法首次报警完成的关键区间，将固定按 1.25× 速度导出，其他区间按这里设置的倍速导出。")
        fmt = st.radio("导出格式", ["mp4", "gif"], horizontal=True)
        export_fps = st.slider("导出帧率 FPS", min_value=1, max_value=60, value=24, step=1)
        export_resolution = st.selectbox("导出分辨率", ["720p", "1080p", "2K", "4K"], index=1)
        demo_current_t = st.slider("动画快照预览时刻(s)", min_value=0.0, max_value=float(demo_df["time_sec"].max()), value=min(float(demo_df["time_sec"].max()), float(demo_df["fault_onset"].iloc[0]) + 2.0 if "fault_onset" in demo_df.columns else 8.0), step=0.1, key="demo_excel_snapshot_t")
        snap_fig = build_demo_excel_monitor_static(demo_df, threshold=threshold, fault_type=str(getattr(seq, "fault_type", "Fault")), current_t=demo_current_t, compare=(compare_info is not None and compare_probs is not None))
        st.pyplot(snap_fig, clear_figure=True)
        if st.button("生成动画文件"):
            with st.spinner("生成动画中，可能需要几分钟..."):
                video_bytes, err = build_demo_excel_animation_bytes(
                    demo_df,
                    fault_type=str(getattr(seq, "fault_type", "Fault")),
                    speed=float(speed),
                    compare=(compare_info is not None and compare_probs is not None),
                    threshold=threshold,
                    fmt=fmt,
                    fps=int(export_fps),
                    resolution_label=str(export_resolution),
                )
            if err:
                st.error(err)
            elif video_bytes:
                mime = "video/mp4" if fmt == "mp4" else "image/gif"
                st.download_button(f"下载 {fmt.upper()}", video_bytes, file_name=f"{base_name}_demo.{fmt}", mime=mime)

    with st.expander("导出的 Demo_Data 预览"):
        st.dataframe(demo_df.head(200), use_container_width=True)


if __name__ == "__main__":
    main()
