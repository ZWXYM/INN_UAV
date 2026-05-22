# check_env.py - 环境检查脚本
# 运行：python src/check_env.py
# 输出环境信息、依赖检查结果、数据集统计，并生成 QUICKSTART.md

import sys
import subprocess
from pathlib import Path

# 将 src/ 加入搜索路径
sys.path.insert(0, str(Path(__file__).parent))


def _print_banner():
    """打印启动横幅"""
    print("╔══════════════════════════════════════════════╗")
    print("║        LNN-UAV 故障检测实验 · 环境检查         ║")
    print("╚══════════════════════════════════════════════╝")
    print()


def _check_python():
    """检查 Python 版本（要求 >= 3.9）"""
    print("[1/6] Python 版本 ...", end=" ", flush=True)
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    if ver >= (3, 9):
        print(f"✓ {ver_str}（要求 ≥ 3.9）")
        return True
    else:
        print(f"✗ {ver_str}（要求 ≥ 3.9，请升级 Python）")
        return False


def _check_gpu():
    """检查 GPU 可用性"""
    print("[2/6] GPU 检查 ...", end=" ", flush=True)
    try:
        import torch
        if torch.cuda.is_available():
            n_gpu = torch.cuda.device_count()
            gpu_info = []
            for i in range(n_gpu):
                props = torch.cuda.get_device_properties(i)
                mem_mb = props.total_memory // (1024 ** 2)
                gpu_info.append(f"{props.name}（{mem_mb}MB）")
            print(f"✓ {', '.join(gpu_info)}")
        else:
            print("⚠ 未检测到 CUDA GPU，将使用 CPU 训练（速度慢约 10-20×）")
    except ImportError:
        print("⚠ PyTorch 未安装，GPU 状态未知")


def _check_dependencies():
    """检查并尝试安装缺失依赖"""
    print("[3/6] 依赖包检查与安装 ...", end=" ", flush=True)

    # 需要检查的包（包名 → import 名）
    packages = {
        'torch': 'torch',
        'ncps': 'ncps',
        'pandas': 'pandas',
        'numpy': 'numpy',
        'scikit-learn': 'sklearn',
        'scipy': 'scipy',
        'matplotlib': 'matplotlib',
        'tensorboard': 'tensorboard',
        'openpyxl': 'openpyxl',
        'tqdm': 'tqdm',
        'pyyaml': 'yaml',
        'filterpy': 'filterpy',
        'numba': 'numba',
    }

    missing = []
    for pkg_name, import_name in packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg_name)

    if missing:
        print(f"\n  发现缺失依赖：{missing}")
        print("  正在自动安装...", end=" ", flush=True)
        try:
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', '--quiet'] + missing,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            print("✓（已安装）")
        except subprocess.CalledProcessError:
            print(f"✗ 自动安装失败，请手动运行：pip install {' '.join(missing)}")
            return False
    else:
        print("✓（所有依赖已满足）")

    # 检查 ncps 版本（需要 >= 1.0.0，1.0.x 版 API 有重大变化）
    try:
        import importlib.metadata
        ncps_ver = importlib.metadata.version('ncps')
    except Exception:
        try:
            import ncps
            ncps_ver = getattr(ncps, '__version__', None)
            if ncps_ver is None:
                # 最后回退：尝试 pkg_resources
                import pkg_resources
                ncps_ver = pkg_resources.get_distribution('ncps').version
        except Exception:
            ncps_ver = '未知'

    try:
        from packaging.version import Version
        if Version(ncps_ver) >= Version('1.0.0'):
            print(f"  ncps 版本：{ncps_ver} ✓（>= 1.0.0）")
        elif Version(ncps_ver) >= Version('0.0.7'):
            print(f"  ncps 版本：{ncps_ver} ⚠（建议升级到 >= 1.0.0：pip install -U ncps）")
        else:
            print(f"  ncps 版本：{ncps_ver} ✗（过旧，需 >= 1.0.0：pip install -U ncps）")
    except Exception:
        print(f"  ncps 版本：{ncps_ver}")

    return True


def _check_dataset():
    """检查 ALFA 数据集并统计序列"""
    print("[4/6] ALFA 数据集检查 ...")

    from config_paths import DATA_ALFA

    print(f"  检查路径：{DATA_ALFA.relative_to(DATA_ALFA.parent.parent.parent)}/")

    if not DATA_ALFA.exists():
        print(f"  ✗ 目录不存在：{DATA_ALFA}")
        print("  解决方法：")
        print("    1. 从 figshare 下载 ALFA 数据集：https://figshare.com/articles/12707963")
        print("    2. 将下载的目录改名为 'alfa'")
        print("    3. 放入项目的 data/ 目录：data/alfa/processed/")
        return False

    # 扫描序列
    from data_loader import scan_sequences, _read_csv_with_timestamp, _read_fault_time

    try:
        seq_infos = scan_sequences(DATA_ALFA)
    except Exception as e:
        print(f"  ✗ 扫描数据集失败：{e}")
        return False

    if not seq_infos:
        print("  ✗ 未找到有效序列（processed/ 目录可能为空）")
        return False

    # 统计故障类型分布
    from collections import Counter
    fault_counts = Counter(s['fault_type'] for s in seq_infos)

    print(f"  ✓ 找到 {len(seq_infos)} 条有效序列（已跳过 no_ground_truth）")
    print("  故障类型分布：")

    # 按期望顺序输出
    order = ['engine_failure', 'no_failure', 'aileron_failure',
             'rudder_failure', 'elevator_failure', 'compound_failure']
    notes = {
        'engine_failure': '含 with_emr_traj 变体',
        'aileron_failure': '包含各种命名变体',
    }

    for fault_type in order:
        count = fault_counts.get(fault_type, 0)
        note = f"（{notes[fault_type]}）" if fault_type in notes else ""
        label = fault_type.replace('_', ' ').title().replace(' ', '_')
        print(f"    {fault_type:<30} {count:>2} 条{note}")

    # 全量检查所有序列（验证 CSV 可读性 + failure_status 可解析）
    total = len(seq_infos)
    print(f"  全量检查 {total} 条序列（CSV 可读性 + failure_status）...")

    errors = []
    warnings_list = []

    # 需要检查的传感器话题（必须存在的两个）
    required_topics = ['mavros-imu-data.csv', 'mavros-global_position-local.csv']
    # 可选话题（缺失只警告不报错）
    optional_topics = [
        'mavros-global_position-global.csv',
        'mavros-nav_info-airspeed.csv',
        'mavros-nav_info-roll.csv',
        'mavros-nav_info-pitch.csv',
        'mavros-rc-out.csv',
    ]

    for idx, info in enumerate(seq_infos, 1):
        seq_dir = info['seq_dir']
        seq_id = info['seq_id']
        fault = info['fault_type']
        prefix = f"    [{idx:>2}/{total}] {seq_id}"

        seq_ok = True

        # 检查必须传感器
        for topic in required_topics:
            csv_path = seq_dir / f"{seq_id}-{topic}"
            if not csv_path.exists():
                errors.append(f"{seq_id}：{topic} 不存在")
                seq_ok = False
                continue
            df = _read_csv_with_timestamp(csv_path)
            if df is None or df.empty:
                errors.append(f"{seq_id}：{topic} 解析失败或为空")
                seq_ok = False
            elif len(df) < 10:
                warnings_list.append(f"{seq_id}：{topic} 行数过少（{len(df)} 行）")

        # 检查可选传感器（缺失只计警告）
        for topic in optional_topics:
            csv_path = seq_dir / f"{seq_id}-{topic}"
            if csv_path.exists():
                df = _read_csv_with_timestamp(csv_path)
                if df is None or df.empty:
                    warnings_list.append(f"{seq_id}：{topic} 解析失败")

        # 检查 failure_status
        if fault != 'no_failure':
            ft = _read_fault_time(seq_dir, seq_id, fault)
            if ft is None:
                errors.append(f"{seq_id}：failure_status 解析失败（故障类型：{fault}）")
                seq_ok = False

        # 实时进度（每 10 条刷新一行，出错立即打印）
        if not seq_ok:
            print(f"{prefix} ✗")
        elif idx % 10 == 0 or idx == total:
            print(f"    [{idx:>2}/{total}] 已检查 {idx} 条...", end='\r', flush=True)

    # 清除进度行
    print(' ' * 60, end='\r')

    if errors:
        print(f"  ✗ 发现 {len(errors)} 个错误：")
        for e in errors:
            print(f"      {e}")
        if warnings_list:
            print(f"  ⚠ 另有 {len(warnings_list)} 条警告（可选传感器缺失，不影响训练）：")
            for w in warnings_list[:5]:
                print(f"      {w}")
            if len(warnings_list) > 5:
                print(f"      ...（共 {len(warnings_list)} 条，已截断）")
        return False
    else:
        warn_str = f"，{len(warnings_list)} 条可选传感器警告" if warnings_list else ""
        print(f"  ✓ 全部 {total} 条序列通过检查{warn_str}")

    return True



def _check_uav_sead():
    """
    检查 UAV-SEAD 数据集状态，兼容多种配置：
      状态 A：无任何数据            → 显示下载说明，返回 None（不算失败）
      状态 B：只有 processed/ PKL   → raw/ 已删除，PKL 可直接训练，返回 True
      状态 C：raw/ 存在 + 有 PKL   → 正常首次解析后状态，返回 True
      状态 D：raw/ 存在 + 无 PKL   → 首次运行前，返回 True（训练时自动生成）
      状态 E：raw/ 存在 + 部分 PKL → 解析进行中，返回 True
    """
    print("[5/6] UAV-SEAD 数据集检查 ...")

    from config_paths import DATA_UAV_SEAD
    raw_dir      = DATA_UAV_SEAD / "raw"
    mapping_path = raw_dir / "mapping.json"
    ulg_dir      = raw_dir / "ulg_files"
    cache_dir    = DATA_UAV_SEAD / "processed"

    has_raw      = raw_dir.exists() and mapping_path.exists()
    has_cache    = cache_dir.exists() and any(cache_dir.glob("*.pkl"))

    # ── 状态 A：完全没有 UAV-SEAD ────────────────────────────────────────────
    if not has_raw and not has_cache:
        print("  ⚠ 未找到 UAV-SEAD 数据（可选数据集，跳过）")
        print("    若需使用，有两种方式提供数据：")
        print("    方式①（完整下载）：python src/download_uav_sead.py")
        print("    方式②（只传 PKL）：将 processed/*.pkl 目录拷贝至 data/uav_sead/processed/")
        return None

    # ── 状态 B：只有 PKL，raw/ 已删除 ────────────────────────────────────────
    if not has_raw and has_cache:
        pkl_count = len(list(cache_dir.glob("*.pkl")))
        bad_count = len(list(cache_dir.glob("*.bad")))
        print(f"  ✓ 仅 PKL 缓存模式（raw/ 已删除，节省磁盘空间）")
        print(f"    已缓存序列：{pkl_count} 条（{bad_count} 条解析失败已标记跳过）")
        if pkl_count >= 1200:
            print(f"  ✓ PKL 数量充足，可直接训练，无需 raw/ 目录")
        else:
            print(f"  ⚠ PKL 数量较少（{pkl_count} 条），如需完整 1252 条请重新下载")
        _check_pyulog_optional()
        return True

    # ── 状态 C/D/E：raw/ 存在 ────────────────────────────────────────────────
    import json
    try:
        with open(mapping_path, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
    except Exception as e:
        print(f"  ✗ mapping.json 读取失败：{e}")
        return False

    total   = len(mapping)
    classes = {}
    no_range_anomaly = 0
    for ann in mapping.values():
        ann_list = ann.get('annotations', [])
        if not ann_list:
            continue
        cls    = ann_list[0].get('class', 'Unknown').lower().replace(' ', '_')
        ranges = ann_list[0].get('ranges', [])
        classes[cls] = classes.get(cls, 0) + 1
        if cls not in ('normal', 'uncategorized', '') and not ranges:
            no_range_anomaly += 1

    total_parseable = total - classes.get('uncategorized', 0)
    ulg_count = sum(1 for _ in ulg_dir.rglob("*.ulg")) if ulg_dir.exists() else 0

    print(f"  ✓ mapping.json：{total} 条记录，{total_parseable} 条可解析")
    label_order = ['normal', 'mechanical_electrical', 'external_position',
                   'global_position', 'altitude', 'uncategorized']
    for cls in label_order + [c for c in sorted(classes) if c not in label_order]:
        cnt = classes.get(cls, 0)
        if cnt == 0:
            continue
        note = "（将跳过）" if cls == "uncategorized" else ""
        print(f"    {cls:<30} {cnt:>4} 条{note}")
    if no_range_anomaly:
        print(f"  ⚠ {no_range_anomaly} 条异常无时间范围标注，将作为 normal 处理")

    if ulg_dir.exists():
        print(f"  ✓ ulg_files/：{ulg_count} 个 .ulg 文件")
        print(f"  💡 提示：训练完成后可删除 raw/ 目录节省约 10+ GB 磁盘空间")
        print(f"          PKL 缓存已足够支撑所有训练，raw/ 只在首次解析时需要")
    else:
        print(f"  ⚠ ulg_files/ 目录不存在（raw/ 残缺，若 PKL 已生成则不影响训练）")

    # PKL 缓存状态
    if has_cache:
        pkl_count = len(list(cache_dir.glob("*.pkl")))
        bad_count = len(list(cache_dir.glob("*.bad")))
        pct = pkl_count / max(total_parseable, 1) * 100
        print(f"  ✓ PKL 缓存：{pkl_count}/{total_parseable} 条（{pct:.0f}%），"
              f"{bad_count} 条已标记为无效")
        if pct < 50:
            print(f"  ⚠ 缓存覆盖率较低，首次训练将继续解析剩余 ULog")
    else:
        print(f"  ⚠ 尚无 PKL 缓存，首次训练约需 20-40 分钟解析 ULog")

    _check_pyulog_optional()
    return True


def _check_pyulog_optional():
    """检查 pyulog 是否已安装（仅在有 raw/ 时需要）"""
    try:
        import pyulog
        print(f"  ✓ pyulog {getattr(pyulog, '__version__', '已安装')}")
    except ImportError:
        print(f"  ℹ pyulog 未安装（仅首次解析 ULog 时需要：pip install pyulog）"
              f"\n    若已有 PKL 缓存则不需要")


def _print_quickstart_hint():
    print("[6/6] 执行指南 ... 见项目根目录 QUICKSTART.md")

def main():
    _print_banner()

    ok_python  = _check_python()
    _check_gpu()
    ok_deps    = _check_dependencies()
    ok_alfa    = _check_dataset()
    ok_sead    = _check_uav_sead()
    _print_quickstart_hint()

    print()
    alfa_ok  = ok_python and ok_deps and ok_alfa
    if ok_sead is None:
        sead_msg = "  UAV-SEAD：未找到数据（详见 QUICKSTART.md 第一节）"
    elif ok_sead:
        sead_msg = "  UAV-SEAD：✓"
    else:
        sead_msg = "  UAV-SEAD：✗（见上方错误）"

    if alfa_ok:
        print("✓ 环境检查通过，可以开始训练。")
        print(sead_msg)
        print()
        print("  执行顺序见：QUICKSTART.md")
    else:
        print("⚠ 部分检查未通过，请根据上述提示修复后重新运行。")
        print(sead_msg)
        sys.exit(1)


if __name__ == '__main__':
    main()