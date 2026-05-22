#!/usr/bin/env python3
"""
benchmark_inference.py — 推理速度与部署形态基准测试（公平对比版）
====================================================================

这个版本避免把“LNN 实际大输入维度/逐事件递推”直接和“baseline 小输入维度/优化批处理 forward”
混成一个结论。它把结果分成两类：

1) Native project-shape runtime：按各模型在项目中的默认输入形状测速。
   - LNN 使用 checkpoint 中的实际 input_dim / units。
   - LSTM/Transformer 使用 config 中的基线 input_dim / hidden / d_model。
   - 这反映当前项目实现的实际 forward 成本，但不代表同规格算子公平性。

2) Matched-dimension runtime：让 baseline 使用与 LNN 相同的 input_dim 和 hidden/d_model。
   - 这反映“同输入维度、同隐藏维度”下的裸算子成本。
   - 仍然要注意：LSTM/Transformer window 是 PyTorch 优化批处理；LNN window 是递推扫描。

另外导出 Deployment_Assumptions sheet，明确说明：
- LNN Streaming 是逐事件在线更新；
- LSTM/Transformer Window 的 forward 通常不包含同步、插值、窗口积累等待等端到端成本；
- 故障检测延迟应以 evaluate/pre_evaluate 的 detection latency 为准，不能用 forward runtime 替代。

推荐用法（项目根目录）：
  python src/benchmark_inference.py --model_dir models/pre_lnn_sead/best \
      --config config_sead.yaml --outdir results/tables \
      --window_size 200 --n_repeats 1000 --device cpu --sections all --num_threads 1
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

# 兼容脚本位于项目根目录或 src/ 目录两种情况
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name.lower() == "src" else HERE
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _sync_if_cuda(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _normalize_state_dict_for_eval(state_dict: dict) -> dict:
    if state_dict and all(k.startswith("_orig_mod.") for k in state_dict.keys()):
        return {k[len("_orig_mod."):]: v for k, v in state_dict.items()}
    return state_dict


def _load_yaml_utf8(config_path: str) -> dict:
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _cfg(cfg: dict, name: str, fallback_name: Optional[str] = None, default=None):
    if name in cfg:
        return cfg[name]
    if fallback_name and fallback_name in cfg:
        return cfg[fallback_name]
    return default


def _get_total_feature_dim(cfg: dict) -> int:
    """尽量读取项目真实同步特征维度；失败时回退到 config/default。"""
    try:
        from data_loader import TOTAL_FEATURE_DIM
        return int(TOTAL_FEATURE_DIM)
    except Exception:
        return int(cfg.get("baseline_input_dim", cfg.get("input_dim", 22)))


def _choose_nhead(d_model: int, preferred: int) -> int:
    """Transformer nhead 必须整除 d_model。优先用 preferred，否则选一个较小因子。"""
    preferred = max(1, int(preferred))
    if d_model % preferred == 0:
        return preferred
    for h in range(min(preferred, d_model), 0, -1):
        if d_model % h == 0:
            return h
    return 1


def _summary_us(latencies_us: List[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_us, dtype=float)
    return {
        "median_us": round(float(np.median(arr)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "p99_us": round(float(np.percentile(arr, 99)), 2),
        "mean_us": round(float(np.mean(arr)), 2),
    }


def _summary_ms(latencies_ms: List[float], window_size: int) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=float)
    med_ms = float(np.median(arr))
    return {
        "median_ms": round(med_ms, 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "per_step_us": round(med_ms * 1000.0 / window_size, 2),
    }


def benchmark_lnn_streaming(model, input_dim: int, units: int, n_repeats: int,
                            device: torch.device, section: str) -> dict:
    """LNN 流式推理基准：每次处理一个新传感器事件。"""
    model.eval().to(device)
    if not hasattr(model, "cfc") or not hasattr(model.cfc, "rnn_cell"):
        raise AttributeError("当前 LNNModel 未暴露 model.cfc.rnn_cell，无法做逐事件 streaming 基准。")

    h = torch.zeros(1, units, device=device)
    x_single = torch.randn(1, input_dim, device=device)
    dt_single = torch.tensor([[0.01]], device=device)

    for _ in range(50):
        with torch.no_grad():
            _, h = model.cfc.rnn_cell(x_single, h, dt_single)
        h = h.detach()

    h = torch.zeros(1, units, device=device)
    latencies = []
    for _ in range(n_repeats):
        h = h.detach()
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _, h = model.cfc.rnn_cell(x_single, h, dt_single)
        _sync_if_cuda(device)
        latencies.append((time.perf_counter() - t0) * 1e6)

    r = _summary_us(latencies)
    r.update({
        "section": section,
        "mode": "LNN Streaming (1 event)",
        "input_dim": input_dim,
        "hidden_or_d_model": units,
        "window_size": None,
        "streaming_capable": "Yes",
        "compute_scope": "one async event update",
        "note": "True event-wise online update; no synchronized window required.",
    })
    return r


def benchmark_lnn_window(model, input_dim: int, units: int, window_size: int,
                         n_repeats: int, device: torch.device, section: str) -> dict:
    """LNN 窗口递推基准。"""
    model.eval().to(device)
    x_batch = torch.randn(1, window_size, input_dim, device=device)
    dt_batch = torch.rand(1, window_size, device=device) * 0.05 + 0.005

    for _ in range(20):
        with torch.no_grad():
            _ = model(x_batch, dt_batch)

    latencies = []
    for _ in range(n_repeats):
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x_batch, dt_batch)
        _sync_if_cuda(device)
        latencies.append((time.perf_counter() - t0) * 1e3)

    r = _summary_ms(latencies, window_size)
    r.update({
        "section": section,
        "mode": f"LNN Window scan (W={window_size})",
        "input_dim": input_dim,
        "hidden_or_d_model": units,
        "window_size": window_size,
        "streaming_capable": "Yes, but this row uses window scan",
        "compute_scope": "unoptimized recurrent scan over window",
        "note": "Not directly comparable with fused LSTM/Transformer window kernels.",
    })
    return r


def benchmark_lstm_cell(hidden: int, input_dim: int, n_repeats: int,
                        device: torch.device, section: str, label_suffix: str = "") -> dict:
    cell = torch.nn.LSTMCell(input_dim, hidden).to(device).eval()
    x = torch.randn(1, input_dim, device=device)
    h = torch.zeros(1, hidden, device=device)
    c = torch.zeros(1, hidden, device=device)

    for _ in range(50):
        with torch.no_grad():
            h, c = cell(x, (h, c))
        h, c = h.detach(), c.detach()

    h = torch.zeros(1, hidden, device=device)
    c = torch.zeros(1, hidden, device=device)
    latencies = []
    for _ in range(n_repeats):
        h, c = h.detach(), c.detach()
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            h, c = cell(x, (h, c))
        _sync_if_cuda(device)
        latencies.append((time.perf_counter() - t0) * 1e6)

    r = _summary_us(latencies)
    r.update({
        "section": section,
        "mode": f"LSTMCell compute{label_suffix}",
        "input_dim": input_dim,
        "hidden_or_d_model": hidden,
        "window_size": None,
        "streaming_capable": "Cell yes; project baseline uses synchronized windows",
        "compute_scope": "one recurrent cell update only",
        "note": "Cell compute only; excludes interpolation/synchronization pipeline.",
    })
    return r


def benchmark_lstm_window(hidden: int, input_dim: int, window_size: int, n_repeats: int,
                          device: torch.device, section: str, label_suffix: str = "") -> dict:
    lstm = torch.nn.LSTM(input_dim, hidden, batch_first=True).to(device).eval()
    x_batch = torch.randn(1, window_size, input_dim, device=device)

    for _ in range(20):
        with torch.no_grad():
            _ = lstm(x_batch)

    latencies = []
    for _ in range(n_repeats):
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = lstm(x_batch)
        _sync_if_cuda(device)
        latencies.append((time.perf_counter() - t0) * 1e3)

    r = _summary_ms(latencies, window_size)
    r.update({
        "section": section,
        "mode": f"LSTM Window fused (W={window_size}){label_suffix}",
        "input_dim": input_dim,
        "hidden_or_d_model": hidden,
        "window_size": window_size,
        "streaming_capable": "No in current project pipeline",
        "compute_scope": "optimized PyTorch fused window forward",
        "note": "Forward only; excludes interpolation, mask construction, and window accumulation.",
    })
    return r


def benchmark_transformer_window(d_model: int, n_head: int, n_layers: int, input_dim: int,
                                 window_size: int, n_repeats: int, device: torch.device,
                                 section: str, label_suffix: str = "") -> dict:
    import torch.nn as nn
    n_head = _choose_nhead(d_model, n_head)
    proj = nn.Linear(input_dim, d_model).to(device)
    enc_layer = nn.TransformerEncoderLayer(
        d_model, n_head, dim_feedforward=d_model * 4, batch_first=True
    ).to(device)
    enc = nn.TransformerEncoder(enc_layer, n_layers).to(device)
    head = nn.Linear(d_model, 1).to(device)
    for m in [proj, enc, head]:
        m.eval()

    x_batch = torch.randn(1, window_size, input_dim, device=device)

    for _ in range(10):
        with torch.no_grad():
            _ = head(enc(proj(x_batch)))

    latencies = []
    for _ in range(n_repeats):
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = head(enc(proj(x_batch)))
        _sync_if_cuda(device)
        latencies.append((time.perf_counter() - t0) * 1e3)

    r = _summary_ms(latencies, window_size)
    r.update({
        "section": section,
        "mode": f"Transformer Window (W={window_size}){label_suffix}",
        "input_dim": input_dim,
        "hidden_or_d_model": d_model,
        "window_size": window_size,
        "streaming_capable": "No",
        "compute_scope": f"optimized batched attention forward, layers={n_layers}, heads={n_head}",
        "note": "Forward only; excludes synchronization/window accumulation; not event-incremental.",
    })
    return r


def build_lnn_model(args, cfg: dict, device: torch.device):
    from train_lnn import LNNModel

    units = int(cfg.get("lnn_units", 64))
    input_dim = int(cfg.get("input_dim", 22))
    ckpt_path = None

    model_dir = Path(args.model_dir) if args.model_dir else None
    if model_dir and model_dir.exists():
        ckpts = sorted(model_dir.glob("groupA_fold*_best_*.pth"))
        if not ckpts:
            ckpts = sorted(model_dir.glob("*.pth"))
        if ckpts:
            ckpt_path = ckpts[-1]
            try:
                ckpt = _torch_load(ckpt_path, device)
                mc = ckpt.get("model_config", {}) or {}
                input_dim = int(mc.get("input_dim", input_dim))
                units = int(mc.get("lnn_units", mc.get("units", units)))
            except Exception as e:
                print(f"  ⚠ 读取 checkpoint 配置失败：{ckpt_path.name}: {e}，继续使用 config/default 架构。")

    try:
        model = LNNModel(input_dim, units, dropout=float(cfg.get("lnn_dropout", 0.0)))
    except TypeError:
        model = LNNModel(input_dim, units)

    loaded_weight = False
    if ckpt_path:
        try:
            ckpt = _torch_load(ckpt_path, device)
            state = ckpt.get("model_state_dict", None)
            if state is not None:
                missing, unexpected = model.load_state_dict(_normalize_state_dict_for_eval(state), strict=False)
                loaded_weight = True
                if missing or unexpected:
                    print(f"  ⚠ checkpoint 非严格加载：missing={len(missing)}, unexpected={len(unexpected)}")
        except Exception as e:
            print(f"  ⚠ checkpoint 权重加载失败：{e}，将使用随机初始化权重测速。")

    src = ckpt_path.name if ckpt_path else "random initialization"
    print(f"\nLNN 模型：input_dim={input_dim}, units={units}, source={src}, weights_loaded={loaded_weight}")
    return model, input_dim, units


def print_results(results: List[dict]):
    print(f"\n{'─' * 92}")
    print(f"{'Section':<22} {'Mode':<40} {'Latency':<24} {'Note'}")
    print(f"{'─' * 92}")
    for r in results:
        if "median_us" in r:
            lat = f"{r['median_us']:.1f} μs/step (p95={r.get('p95_us', 0):.1f})"
        else:
            lat = f"{r['median_ms']:.2f} ms/window ({r['per_step_us']:.2f} μs/step)"
        print(f"{r.get('section', ''):<22} {r['mode']:<40} {lat:<24} {r.get('note', '')}")
    print(f"{'─' * 92}")


def export_results(results: List[dict], outdir: str, args, cfg: dict,
                   lnn_input_dim: int, lnn_units: int):
    import pandas as pd

    outdir_p = Path(outdir)
    outdir_p.mkdir(parents=True, exist_ok=True)
    path = outdir_p / "table_inference_speed_fair.xlsx"

    runtime_rows = []
    for r in results:
        runtime_rows.append({
            "Section": r.get("section"),
            "Mode": r.get("mode"),
            "Input_dim": r.get("input_dim"),
            "Hidden_or_d_model": r.get("hidden_or_d_model"),
            "Window_size": r.get("window_size"),
            "Streaming_capable": r.get("streaming_capable"),
            "Compute_scope": r.get("compute_scope"),
            "Latency_per_step_us": r.get("median_us") or r.get("per_step_us"),
            "Window_latency_ms": r.get("median_ms"),
            "P95_us": r.get("p95_us"),
            "P99_us": r.get("p99_us"),
            "Mean_us": r.get("mean_us"),
            "P95_ms": r.get("p95_ms"),
            "P99_ms": r.get("p99_ms"),
            "Mean_ms": r.get("mean_ms"),
            "Note": r.get("note", ""),
        })

    sync_step_ms = float(args.sync_step_ms if args.sync_step_ms is not None
                         else cfg.get("sync_step_ms", 40.0))
    window_span_ms = int(args.window_size or cfg.get("window_size", 200)) * sync_step_ms
    dep_rows = [
        {
            "Item": "LNN Streaming",
            "Value": "event-wise online update",
            "Implication": "Can update hidden state immediately after each asynchronous sensor event.",
        },
        {
            "Item": "Window-based baselines",
            "Value": f"window_size × sync_step_ms = {int(args.window_size or cfg.get('window_size', 200))} × {sync_step_ms:g} ms = {window_span_ms/1000:.2f} s",
            "Implication": "Forward runtime alone excludes synchronized-window accumulation and preprocessing costs.",
        },
        {
            "Item": "Native project-shape runtime",
            "Value": "uses each model's project input shape",
            "Implication": "Reflects current implementation, but LNN and baselines may use different input dimensions.",
        },
        {
            "Item": "Matched-dimension runtime",
            "Value": f"baseline input_dim={lnn_input_dim}, hidden/d_model={lnn_units}",
            "Implication": "Reduces input-size bias; still not a full end-to-end pipeline benchmark.",
        },
        {
            "Item": "Interpretation rule",
            "Value": "do not claim LNN has the fastest raw forward runtime unless measured so",
            "Implication": "Use LNN result to support streaming deployability and sub-ms event update; use pre_evaluate detection latency for alarm speed.",
        },
    ]

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(runtime_rows).to_excel(writer, sheet_name="Runtime", index=False)
        pd.DataFrame(dep_rows).to_excel(writer, sheet_name="Deployment_Assumptions", index=False)

    print(f"\n✓ 公平推理速度表格：{path}")


def main():
    parser = argparse.ArgumentParser(description="推理速度与部署形态基准测试（公平对比版）")
    parser.add_argument("--model_dir", default=None, help="LNN best 模型目录（可选）")
    parser.add_argument("--config", default="config_sead.yaml")
    parser.add_argument("--outdir", default="results/tables")
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--n_repeats", type=int, default=1000)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--sections", default="all", choices=["all", "native", "matched", "lnn_only"],
                        help="all=同时跑原项目形状和同维度公平对比；native=项目形状；matched=同 LNN 维度；lnn_only=只跑 LNN")
    parser.add_argument("--num_threads", type=int, default=1,
                        help="CPU 线程数。默认 1，避免 batched baseline 因多线程 BLAS 获得额外优势。")
    parser.add_argument("--sync_step_ms", type=float, default=None,
                        help="同步窗口步长，仅用于 Deployment_Assumptions 说明；默认读 config.sync_step_ms 或 40ms。")
    parser.add_argument("--skip_lnn_window", action="store_true",
                        help="跳过 LNN window scan，只保留真正的 streaming 结果。")
    args = parser.parse_args()

    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
        try:
            torch.set_num_interop_threads(max(1, min(args.num_threads, 4)))
        except RuntimeError:
            pass

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    try:
        cfg = _load_yaml_utf8(args.config)
    except Exception as e:
        print(f"  ⚠ config 读取失败：{e}，使用默认参数。")
        cfg = {}

    window_size = int(args.window_size or cfg.get("window_size", 200))
    native_input_dim = _get_total_feature_dim(cfg)
    native_lstm_hidden = int(_cfg(cfg, "baseline_lstm_hidden", "lstm_hidden", 128))
    native_tr_d_model = int(_cfg(cfg, "baseline_transformer_d_model", "transformer_d_model", 64))
    native_tr_nhead = int(_cfg(cfg, "baseline_transformer_nhead", "transformer_nhead", 4))
    native_tr_layers = int(_cfg(cfg, "baseline_transformer_layers", "transformer_layers", 2))

    print(
        f"\n推理速度与部署形态基准 | 设备：{device} | 窗口：{window_size} 步 | "
        f"重复：{args.n_repeats} 次 | torch_threads={torch.get_num_threads()}"
    )

    results: List[dict] = []

    model = None
    lnn_input_dim = native_input_dim
    lnn_units = int(cfg.get("lnn_units", 64))
    try:
        model, lnn_input_dim, lnn_units = build_lnn_model(args, cfg, device)
        print("LNN 流式基准...")
        results.append(benchmark_lnn_streaming(
            model, lnn_input_dim, lnn_units, n_repeats=args.n_repeats,
            device=device, section="LNN actual"
        ))
        if not args.skip_lnn_window:
            print("LNN 窗口扫描基准...")
            results.append(benchmark_lnn_window(
                model, lnn_input_dim, lnn_units, window_size,
                n_repeats=max(1, args.n_repeats // 5), device=device,
                section="LNN actual"
            ))
    except Exception as e:
        print(f"  ⚠ LNN 基准失败：{e}")

    run_native = args.sections in ("all", "native")
    run_matched = args.sections in ("all", "matched")

    if run_native:
        print("\nNative project-shape baseline 基准...")
        results.append(benchmark_lstm_cell(
            hidden=native_lstm_hidden, input_dim=native_input_dim,
            n_repeats=args.n_repeats, device=device,
            section="Native baseline", label_suffix=" (native)"
        ))
        results.append(benchmark_lstm_window(
            hidden=native_lstm_hidden, input_dim=native_input_dim,
            window_size=window_size, n_repeats=max(1, args.n_repeats // 5),
            device=device, section="Native baseline", label_suffix=" (native)"
        ))
        results.append(benchmark_transformer_window(
            d_model=native_tr_d_model, n_head=native_tr_nhead,
            n_layers=native_tr_layers, input_dim=native_input_dim,
            window_size=window_size, n_repeats=max(1, args.n_repeats // 10),
            device=device, section="Native baseline", label_suffix=" (native)"
        ))

    if run_matched:
        print("\nMatched-dimension baseline 基准（baseline 使用 LNN 的 input_dim/units）...")
        matched_input_dim = lnn_input_dim
        matched_hidden = lnn_units
        matched_d_model = lnn_units
        matched_nhead = _choose_nhead(matched_d_model, native_tr_nhead)
        results.append(benchmark_lstm_cell(
            hidden=matched_hidden, input_dim=matched_input_dim,
            n_repeats=args.n_repeats, device=device,
            section="Matched baseline", label_suffix=" (matched to LNN)"
        ))
        results.append(benchmark_lstm_window(
            hidden=matched_hidden, input_dim=matched_input_dim,
            window_size=window_size, n_repeats=max(1, args.n_repeats // 5),
            device=device, section="Matched baseline", label_suffix=" (matched to LNN)"
        ))
        results.append(benchmark_transformer_window(
            d_model=matched_d_model, n_head=matched_nhead,
            n_layers=native_tr_layers, input_dim=matched_input_dim,
            window_size=window_size, n_repeats=max(1, args.n_repeats // 10),
            device=device, section="Matched baseline", label_suffix=" (matched to LNN)"
        ))

    print_results(results)
    export_results(results, args.outdir, args, cfg, lnn_input_dim, lnn_units)

    print("\n【解释原则】")
    print("  1. Native baseline 行反映当前项目形状，但 baseline 输入维度可能小于 LNN。")
    print("  2. Matched baseline 行把 baseline 输入维度/隐藏维度拉到 LNN 同规格，减少输入规模偏置。")
    print("  3. LSTM/Transformer window 行仍只是 forward runtime，不包含同步、插值、窗口积累等待。")
    print("  4. LNN 的可用结论应写成：支持逐事件在线更新、亚毫秒级 event update；不要写成 raw batch forward 最快。")


if __name__ == "__main__":
    main()
