"""pre_run_alfa.py — ALFA 单一划分预实验入口。"""
import argparse, subprocess, sys, time
from pathlib import Path

DATASET = 'alfa'
CONFIG = 'config_alfa.yaml'


def run_script(name: str, extra=None) -> bool:
    src = Path(__file__).parent
    cfg = src.parent / CONFIG
    cmd = [sys.executable, str(src / name), '--dataset', DATASET, '--config', str(cfg)] + (extra or [])
    print(f"\n  执行：{' '.join(cmd)}")
    t0 = time.time()
    ret = subprocess.run(cmd, cwd=str(src.parent)).returncode
    print((f"  ✓ {name} 完成" if ret == 0 else f"  ✗ {name} 退出码 {ret}") + f"（{(time.time()-t0)/60:.1f} 分钟）")
    return ret == 0


def main():
    ap = argparse.ArgumentParser(description='ALFA 单一划分预实验')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--skip_lnn', action='store_true')
    ap.add_argument('--skip_baselines', action='store_true')
    ap.add_argument('--skip_ekf', action='store_true')
    ap.add_argument('--val_ratio', type=float, default=0.2)
    ap.add_argument('--subsample_ratio', type=float, default=None,
                    help='训练集比例采样（如 0.4），ALFA 通常无需采样')
    ap.add_argument('--subsample_min_per_type', type=int, default=10,
                    help='每种故障类型最少保留条数（默认 10），与 --subsample_ratio 配合')
    ap.add_argument('--launch_tb', action='store_true',
                    help='训练开始时后台启动 TensorBoard（localhost:6006）')
    args = ap.parse_args()
    extra = ['--val_ratio', str(args.val_ratio)] + (['--resume'] if args.resume else [])
    if args.subsample_ratio:
        extra += ['--subsample_ratio', str(args.subsample_ratio)]
    if args.subsample_min_per_type != 10:
        extra += ['--subsample_min_per_type', str(args.subsample_min_per_type)]
    if args.launch_tb:
        extra += ['--launch_tb']
    print('╔══════════════════════════════════════════╗')
    print('║   ALFA 单一划分 PRE 实验                  ║')
    print('╚══════════════════════════════════════════╝')
    if not args.skip_lnn:
        print('\n[1/3] PRE LNN（A/C 组）'); run_script('pre_train_lnn.py', extra)
    if not args.skip_baselines:
        print('\n[2/3] PRE 基线（B/D/E/G/H 组）'); run_script('pre_train_baselines.py', extra)
    if not args.skip_ekf:
        print('\n[3/3] PRE EKF（F 组）'); run_script('pre_ekf_estimate.py', ['--val_ratio', str(args.val_ratio)])


if __name__ == '__main__':
    main()
