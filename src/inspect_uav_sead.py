"""
inspect_uav_sead.py — UAV-SEAD 数据集结构诊断脚本（增强版）
运行：python src/inspect_uav_sead.py
输出 mapping.json 格式、ranges 格式、ULog 话题列表，供调试 load_uav_sead 使用。
"""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
try:
    from config_paths import DATA_UAV_SEAD
    RAW_DIR = DATA_UAV_SEAD / "raw"
except Exception:
    RAW_DIR = Path(__file__).parent.parent / "data" / "uav_sead" / "raw"

print(f"扫描目录：{RAW_DIR}\n")

# ── 1. mapping.json 结构 ────────────────────────────────────────────────────
mapping_path = RAW_DIR / "mapping.json"
print("=" * 70)
print("【1】mapping.json 结构分析")
print("=" * 70)

if not mapping_path.exists():
    print("  ✗ mapping.json 不存在！")
    sys.exit(1)

with open(mapping_path, "r", encoding="utf-8") as f:
    mapping = json.load(f)

print(f"  顶层类型：{type(mapping).__name__}")
print(f"  总条目数：{len(mapping)}")

# ── 顶层 value 类型分布 ─────────────────────────────────────────────────────
val_types = {}
for v in mapping.values():
    t = type(v).__name__
    val_types[t] = val_types.get(t, 0) + 1
print(f"  value 类型分布：{val_types}")

# ── 标注类别统计 ─────────────────────────────────────────────────────────────
print("\n  ── 标注类别统计 ──")
label_counts = {}
ranges_empty = 0
ranges_nonempty = 0
ranges_type_dist = {}  # 记录 ranges[0] 的类型分布

for k, v in mapping.items():
    # 兼容 dict 和 list 两种顶层格式
    if isinstance(v, dict):
        ann_list = v.get('annotations', [])
    elif isinstance(v, list):
        ann_list = v
    else:
        ann_list = []

    if not ann_list:
        label_counts['<empty>'] = label_counts.get('<empty>', 0) + 1
        continue

    ann = ann_list[0] if isinstance(ann_list[0], dict) else {}
    cls = ann.get('class', '<unknown>').lower().replace(' ', '_').strip()
    label_counts[cls] = label_counts.get(cls, 0) + 1
    ranges = ann.get('ranges', [])
    if ranges:
        ranges_nonempty += 1
        r0 = ranges[0]
        rtype = type(r0).__name__
        ranges_type_dist[rtype] = ranges_type_dist.get(rtype, 0) + 1
    else:
        ranges_empty += 1

for cls, cnt in sorted(label_counts.items(), key=lambda x: -x[1]):
    print(f"    {cls:<35} {cnt:>5} 条")

print(f"\n  ranges 为空（无时间标注）：{ranges_empty} 条")
print(f"  ranges 非空（有时间标注）：{ranges_nonempty} 条")
print(f"  ranges[0] 的类型分布：{ranges_type_dist}")

# ── 打印前 3 个 Normal 条目 ─────────────────────────────────────────────────
print("\n  ── 前 3 个 Normal 条目（原始格式）──")
shown = 0
for k, v in mapping.items():
    if shown >= 3:
        break
    ann_list = v.get('annotations', []) if isinstance(v, dict) else v
    if not ann_list:
        continue
    ann = ann_list[0] if isinstance(ann_list[0], dict) else {}
    cls = ann.get('class', '').lower()
    if 'normal' in cls:
        print(f"\n  key = {repr(k)}")
        print(f"  val = {json.dumps(v, indent=6, ensure_ascii=False)}")
        shown += 1

# ── ★ 关键：打印有 ranges 的故障条目 ────────────────────────────────────────
print("\n  ── ★ 前 5 个有时间范围标注的故障条目（ranges 格式验证）──")
shown = 0
for k, v in mapping.items():
    if shown >= 5:
        break
    ann_list = v.get('annotations', []) if isinstance(v, dict) else v
    if not ann_list:
        continue
    ann = ann_list[0] if isinstance(ann_list[0], dict) else {}
    cls = ann.get('class', '').lower()
    ranges = ann.get('ranges', [])
    if ranges and 'normal' not in cls and 'uncategorized' not in cls:
        print(f"\n  key = {repr(k)}")
        print(f"  class = {repr(ann.get('class'))}")
        print(f"  ranges（完整）= {json.dumps(ranges, ensure_ascii=False)}")
        if ranges:
            r0 = ranges[0]
            print(f"  ranges[0] 类型 = {type(r0).__name__}")
            if isinstance(r0, dict):
                print(f"  ranges[0] 键名 = {list(r0.keys())}")
            elif isinstance(r0, (list, tuple)):
                print(f"  ranges[0] 长度 = {len(r0)}, 内容 = {r0}")
        shown += 1

if shown == 0:
    print("  （未找到有非空 ranges 的非正常条目，请检查数据集）")

# ── 2. ULog 文件话题分析 ─────────────────────────────────────────────────────
ulg_dir = RAW_DIR / "ulg_files"
print("\n" + "=" * 70)
print("【2】ULog 文件话题分析（pyulog）")
print("=" * 70)

try:
    from pyulog import ULog
except ImportError:
    print("  ✗ pyulog 未安装：pip install pyulog")
    sys.exit(1)

# 找一个有故障标注且 ranges 非空的 ULG 文件来验证时间戳匹配
sample_ulg = None
sample_fault_time_us = None

for k, v in mapping.items():
    ann_list = v.get('annotations', []) if isinstance(v, dict) else v
    if not ann_list:
        continue
    ann = ann_list[0] if isinstance(ann_list[0], dict) else {}
    cls = ann.get('class', '').lower()
    ranges = ann.get('ranges', [])
    if ranges and 'normal' not in cls and 'uncategorized' not in cls:
        key_path = Path(k.replace('/', __import__('os').sep))
        candidate = ulg_dir / (str(key_path) + '.ulg')
        if candidate.exists():
            r0 = ranges[0]
            if isinstance(r0, dict):
                start_us = r0.get('start', r0.get('from'))
            elif isinstance(r0, (list, tuple)) and len(r0) >= 1:
                start_us = r0[0]
            else:
                start_us = None
            sample_ulg = candidate
            sample_fault_time_us = start_us
            break

# 回退到任意 ULG
if sample_ulg is None:
    ulgs = list(ulg_dir.rglob("*.ulg"))
    if ulgs:
        sample_ulg = ulgs[0]

if sample_ulg is None:
    print("  ✗ 未找到任何 .ulg 文件")
else:
    print(f"  抽样文件：{sample_ulg.relative_to(RAW_DIR)}")
    if sample_fault_time_us is not None:
        print(f"  对应故障 ranges[0] 起始时间戳：{sample_fault_time_us} 微秒")

    try:
        ulog = ULog(str(sample_ulg))
        data_map = {d.name: d for d in ulog.data_list}

        REQUIRED_TOPICS = [
            'sensor_combined', 'vehicle_local_position', 'ekf2_innovations',
            'vehicle_air_data', 'actuator_controls_0',
        ]
        print("\n  ── 关键话题字段列表 ──")
        for topic in REQUIRED_TOPICS:
            if topic in data_map:
                d = data_map[topic]
                nrows = len(d.data['timestamp'])
                print(f"\n  ✓ {topic}（{nrows} 行）")
                print(f"    字段：{list(d.data.keys())}")
                ts0 = d.data['timestamp'][0]
                ts1 = d.data['timestamp'][-1]
                print(f"    timestamp 范围：{ts0} ~ {ts1} 微秒（跨度 {(ts1-ts0)/1e6:.1f} 秒）")
                if sample_fault_time_us is not None:
                    in_range = (ts0 <= float(sample_fault_time_us) <= ts1)
                    print(f"    故障时间戳在序列内：{'✓ 是' if in_range else '✗ 否（越界）'}")
            else:
                print(f"\n  ⚠ {topic}    不存在（此文件中缺失）")

        # 时间戳信息（sensor_combined 为主时钟）
        if 'sensor_combined' in data_map:
            sc = data_map['sensor_combined']
            ts0 = sc.data['timestamp'][0]
            ts1 = sc.data['timestamp'][-1]
            print(f"\n  ── 时间戳信息 ──")
            print(f"  sensor_combined timestamp[0]：{ts0}（单位：微秒）")
            print(f"  sensor_combined 时间跨度：{(ts1-ts0)/1e6:.1f} 秒")

    except Exception as e:
        print(f"  ✗ ULog 解析失败：{e}")

# ── 3. 文件数量统计 ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("【3】文件数量统计")
print("=" * 70)

ulg_files = list(ulg_dir.rglob("*.ulg")) if ulg_dir.exists() else []
date_dirs = [d for d in ulg_dir.iterdir() if d.is_dir()] if ulg_dir.exists() else []
print(f"  .ulg 总文件数：{len(ulg_files)}")
print(f"  日期子目录数：{len(date_dirs)}")
if date_dirs:
    print(f"  前5个日期：{sorted(d.name for d in date_dirs)[:5]}")

# ── 4. mapping key vs 文件路径对应关系抽查 ─────────────────────────────────
print("\n" + "=" * 70)
print("【4】mapping key 与 .ulg 文件路径对应关系（抽查 10 个）")
print("=" * 70)
import os
found = 0
missing = 0
samples_shown = 0
for k in list(mapping.keys())[:50]:
    key_path = Path(k.replace('/', os.sep))
    ulg_path = ulg_dir / (str(key_path) + '.ulg')
    if ulg_path.exists():
        found += 1
        if samples_shown < 5:
            print(f"  ✓ {k!r:40s} → {ulg_path.name}")
            samples_shown += 1
    else:
        missing += 1
        if samples_shown < 10:
            print(f"  ✗ {k!r:40s} → 文件不存在")
            samples_shown += 1

print(f"\n  前 50 条中：找到 {found}，缺失 {missing}")

print("\n完成。请将以上完整输出发给 Claude。")