"""
ALFA 数据集 CSV 格式诊断脚本
运行：python inspect_csv.py
输出每个序列目录中各 CSV 文件的前几列列名，帮助定位时间戳解析失败的原因。
"""

import sys
import os
from pathlib import Path
import pandas as pd

# ── 自动定位 processed/ 目录 ──────────────────────────────────────
# 优先从 config_paths 读取，失败则尝试常见相对路径
try:
    sys.path.insert(0, str(Path(__file__).parent))
    from config_paths import DATA_ALFA
    PROCESSED_DIR = DATA_ALFA
except Exception:
    # 回退：脚本放在 src/ 下时，项目根为 ../
    PROCESSED_DIR = Path(__file__).parent.parent / "data" / "alfa" / "processed"

print(f"扫描目录：{PROCESSED_DIR}\n")
if not PROCESSED_DIR.exists():
    print("❌ 目录不存在，请检查路径！")
    sys.exit(1)

# ── 感兴趣的话题后缀 ──────────────────────────────────────────────
TARGET_TOPICS = [
    "mavros-imu-data.csv",
    "mavros-global_position-local.csv",
    "mavros-global_position-global.csv",
    "mavros-nav_info-airspeed.csv",
    "mavros-nav_info-roll.csv",
    "mavros-nav_info-pitch.csv",
    "mavros-rc-out.csv",
    "failure_status-engines.csv",
    "failure_status-aileron.csv",
    "failure_status-rudder.csv",
    "failure_status-elevator.csv",
]

# ── 按目录遍历 ────────────────────────────────────────────────────
seq_dirs = sorted([d for d in PROCESSED_DIR.iterdir() if d.is_dir()])
print(f"共找到 {len(seq_dirs)} 个序列目录\n")
print("=" * 80)

# 用于汇总：各列名模式 → 出现次数
from collections import defaultdict
col_patterns = defaultdict(set)  # topic_suffix -> set of (first 8 cols tuple)

for seq_dir in seq_dirs:
    seq_id = seq_dir.name
    # 只打印前 3 个序列的完整信息，其余只报告差异
    verbose = seq_dirs.index(seq_dir) < 3 or "with_emr_traj" in seq_id

    if verbose:
        print(f"\n📁 {seq_id}")

    for topic_suffix in TARGET_TOPICS:
        # 尝试标准命名 {seq_id}-{topic_suffix}
        csv_path = seq_dir / f"{seq_id}-{topic_suffix}"

        # 如果不存在，做模糊匹配（文件名包含 topic 关键词）
        if not csv_path.exists():
            topic_key = topic_suffix.replace(".csv", "")
            candidates = list(seq_dir.glob(f"*{topic_key}*.csv"))
            if not candidates:
                if verbose:
                    print(f"  ⚠️  未找到 {topic_suffix}")
                continue
            csv_path = candidates[0]
            if verbose:
                print(f"  🔍 模糊匹配 {topic_suffix} → {csv_path.name}")

        try:
            # 只读前 2 行，够拿列名
            df = pd.read_csv(csv_path, nrows=2, low_memory=False)
            cols = list(df.columns)
            col_tuple = tuple(cols[:10])  # 前 10 列作为指纹
            col_patterns[topic_suffix].add(col_tuple)

            if verbose:
                # 打印前 10 列
                preview = cols[:10]
                print(f"  ✅ {topic_suffix}")
                print(f"     列名（前{min(10,len(cols))}列）: {preview}")
                if len(cols) > 10:
                    print(f"     ... 共 {len(cols)} 列")
        except Exception as e:
            if verbose:
                print(f"  ❌ 读取失败 {topic_suffix}: {e}")

print("\n" + "=" * 80)
print("\n📊 各话题列名模式汇总（不同列名格式的种类）：\n")
for topic, patterns in col_patterns.items():
    print(f"  {topic}: {len(patterns)} 种格式")
    for i, pat in enumerate(patterns):
        print(f"    格式{i+1}: {list(pat[:8])}")

print("\n" + "=" * 80)
print("\n🔎 专项检查：with_emr_traj 序列的 IMU CSV 列名\n")
for seq_dir in seq_dirs:
    if "with_emr_traj" not in seq_dir.name:
        continue
    seq_id = seq_dir.name
    csv_path = seq_dir / f"{seq_id}-mavros-imu-data.csv"
    if not csv_path.exists():
        # 模糊
        candidates = list(seq_dir.glob("*imu-data*.csv"))
        if not candidates:
            print(f"  ❌ {seq_id}: IMU CSV 完全不存在！")
            # 列出目录内所有文件
            all_files = list(seq_dir.iterdir())
            print(f"     目录内文件列表（前20个）:")
            for f in all_files[:20]:
                print(f"       {f.name}")
            continue
        csv_path = candidates[0]
        print(f"  ⚠️  {seq_id}: 标准路径不存在，模糊匹配到 {csv_path.name}")
    try:
        df = pd.read_csv(csv_path, nrows=3, low_memory=False)
        print(f"  📄 {seq_id}")
        print(f"     文件名: {csv_path.name}")
        print(f"     所有列名: {list(df.columns)}")
        print(f"     前3行第1列值: {list(df.iloc[:, 0])}")
    except Exception as e:
        print(f"  ❌ {seq_id}: 读取异常 {e}")

print("\n完成。请将以上输出完整发给 Claude。\n")
