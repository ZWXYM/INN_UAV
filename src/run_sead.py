"""
run_sead.py — UAV-SEAD 数据集全套实验一键运行

执行顺序：
  1. 训练 LNN（A/C 组，5 折 × UAV-SEAD）
  2. 训练基线（B/D/E/G/H 组，5 折 × UAV-SEAD）
  3. EKF 估计（F 组）

用法：
  python src/run_sead.py
  python src/run_sead.py --quick
  python src/run_sead.py --resume
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_KERAS']              = '1'
import logging as _l
for _n in ('tensorflow', 'absl', 'keras'):
    _l.getLogger(_n).setLevel(_l.FATAL)

import argparse, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

DATASET = 'uav_sead'
CONFIG  = 'config_sead.yaml'   # SEAD 专用配置，与 config_alfa.yaml 分开


def run_script(name: str, extra: list = None) -> bool:
    src = Path(__file__).parent
    cfg = src.parent / CONFIG
    cmd = [sys.executable, str(src / name),
           '--dataset', DATASET,
           '--config',  str(cfg)] + (extra or [])
    print(f"\n  执行：{' '.join(cmd)}")
    t0 = time.time()
    ret = subprocess.run(cmd, cwd=str(src.parent)).returncode
    elapsed = time.time() - t0
    if ret == 0:
        print(f"  ✓ {name} 完成（{elapsed/60:.1f} 分钟）")
    else:
        print(f"  ✗ {name} 退出码 {ret}")
    return ret == 0


def main():
    ap = argparse.ArgumentParser(description='UAV-SEAD 数据集全套实验')
    ap.add_argument('--quick',          action='store_true', help='只跑第 0 折')
    ap.add_argument('--resume',         action='store_true', help='断点续训')
    ap.add_argument('--skip_lnn',       action='store_true')
    ap.add_argument('--skip_baselines', action='store_true')
    ap.add_argument('--skip_ekf',       action='store_true')
    ap.add_argument('--subsample_ratio', type=float, default=None,
                    help='每折训练集比例采样（如 0.4），SEAD 推荐 0.4 以加速')
    ap.add_argument('--subsample_min_per_type', type=int, default=10,
                    help='每种故障类型最少保留条数（默认 10），与 --subsample_ratio 配合')
    ap.add_argument('--launch_tb', action='store_true',
                    help='训练开始时后台启动 TensorBoard（localhost:6006）')
    args = ap.parse_args()

    print("╔══════════════════════════════════════════╗")
    print("║   UAV-SEAD 数据集 · 全套实验              ║")
    print("╚══════════════════════════════════════════╝")
    print(f"  模式：{'快速（第 0 折）' if args.quick else '完整 5 折'}")
    t_start = time.time()

    extra = []
    if args.quick:  extra += ['--fold', '0']
    if args.resume: extra += ['--resume']
    if args.subsample_ratio: extra += ['--subsample_ratio', str(args.subsample_ratio)]
    if args.subsample_min_per_type != 10: extra += ['--subsample_min_per_type', str(args.subsample_min_per_type)]
    if args.launch_tb:       extra += ['--launch_tb']

    if not args.skip_lnn:
        print("\n─" + "─" * 49)
        print("[1/3] LNN（A/C 组）")
        run_script('train_lnn.py', extra)

    if not args.skip_baselines:
        print("\n─" + "─" * 49)
        print("[2/3] 基线（B/D/E/G/H 组）")
        run_script('train_baselines.py', extra)

    if not args.skip_ekf:
        print("\n─" + "─" * 49)
        print("[3/3] EKF（F 组）")
        run_script('ekf_estimate.py', [] + (['--fold', '0'] if args.quick else []))

    total = time.time() - t_start
    print(f"\n{'═' * 50}")
    print(f"  UAV-SEAD 训练完成！总耗时：{total/60:.1f} 分钟")
    print(f"  下一步：python src/evaluate.py --dataset {DATASET}")


if __name__ == '__main__':
    main()