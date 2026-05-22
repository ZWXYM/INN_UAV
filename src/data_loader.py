# data_loader.py - ALFA 数据集加载、解析与预处理模块
# 提供统一的 FlightSequence 接口，支持异步事件流和同步插值两种格式

import os
import hashlib
import pickle
import warnings
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from config_paths import DATA_ALFA, DATA_UAV_SEAD, PROCESSED_DIR

# 日志配置
logger = logging.getLogger(__name__)

# ====================== 传感器 ID 定义 ======================
SENSOR_IMU = 0  # mavros-imu-data（高频，50-100Hz）
SENSOR_GPS_GLOBAL = 1  # mavros-global_position-global（低频，约 4Hz）
SENSOR_GPS_LOCAL = 2  # mavros-global_position-local（中频）
SENSOR_AIRSPEED = 3  # mavros-nav_info-airspeed（20-25Hz）
SENSOR_ROLL = 4  # mavros-nav_info-roll（20-25Hz）
SENSOR_PITCH = 5  # mavros-nav_info-pitch（20-25Hz）
SENSOR_RC_OUT = 6  # mavros-rc-out（中频）

# 各传感器特征维度
SENSOR_DIMS = {
    SENSOR_IMU: 6,  # angular_velocity xyz + linear_acceleration xyz
    SENSOR_GPS_GLOBAL: 3,  # latitude, longitude, altitude
    SENSOR_GPS_LOCAL: 6,  # position xyz + velocity xyz
    SENSOR_AIRSPEED: 1,  # airspeed data
    SENSOR_ROLL: 1,  # roll data
    SENSOR_PITCH: 1,  # pitch data
    SENSOR_RC_OUT: 4,  # channels[0-3]
}

# 总特征维度（22 维）
TOTAL_FEATURE_DIM = sum(SENSOR_DIMS.values())  # = 22

# 各传感器特征在 22 维向量中的槽位偏移
SENSOR_OFFSETS = {
    SENSOR_IMU: 0,  # 槽位 0-5
    SENSOR_GPS_LOCAL: 6,  # 槽位 6-11
    SENSOR_AIRSPEED: 12,  # 槽位 12
    SENSOR_ROLL: 13,  # 槽位 13
    SENSOR_PITCH: 14,  # 槽位 14
    SENSOR_RC_OUT: 15,  # 槽位 15-18
    SENSOR_GPS_GLOBAL: 19,  # 槽位 19-21
}

# 同步插值时间步（40ms = 25Hz）
SYNC_STEP_SEC = 0.04


@dataclass
class FlightSequence:
    """
    单条飞行序列的统一数据容器。
    同时提供异步事件流（A/C 组）和同步插值序列（B/D/E/G/F 组）两种格式。

    异步格式有两种存储方式（自动判断）：
      · 列式 numpy（新，UAV-SEAD）：event_timestamps/delta_ts/sensor_ids/labels/features
        内存效率高（~10 MB/条 vs ~35 MB/条），序列化快，归一化为单次 numpy 广播。
      · dict 列表（旧，ALFA 兼容）：events: list[dict]
        现有 ALFA pkl 无需重新生成，两套路径在所有函数中均有处理。
    """
    seq_id: str
    dataset: str
    fault_type: str
    fault_time_sec: float

    # ── 同步格式（B/D/E/G/F 组）────────────────────────────────────────────
    sync_data: Optional[np.ndarray] = None        # (T, 22)
    sync_labels: Optional[np.ndarray] = None      # (T,)
    sync_timestamps: Optional[np.ndarray] = None  # (T,)
    interp_mask: Optional[np.ndarray] = None      # (T, 22)，True=插值填充（D 组）

    # ── 异步格式·列式 numpy（A/C 组，UAV-SEAD 新格式）──────────────────────
    # 内存：N × (8+4+1+1+22×4) = N × 102 字节，比 dict 格式节省约 70%
    event_timestamps: Optional[np.ndarray] = None  # (N,) float64
    event_delta_ts:   Optional[np.ndarray] = None  # (N,) float32
    event_sensor_ids: Optional[np.ndarray] = None  # (N,) int8
    event_labels:     Optional[np.ndarray] = None  # (N,) int8
    event_features:   Optional[np.ndarray] = None  # (N, 22) float32，已按槽位放置

    # ── 异步格式·dict 列表（A/C 组，ALFA 旧格式，向后兼容）────────────────
    events: list = field(default_factory=list)

    @property
    def has_columnar_events(self) -> bool:
        """是否使用列式 numpy 异步格式（UAV-SEAD）"""
        return self.event_features is not None

    @property
    def n_events(self) -> int:
        """事件总数（兼容两种格式）"""
        if self.event_timestamps is not None:
            return len(self.event_timestamps)
        return len(self.events)

    def iter_events(self):
        """
        统一迭代接口（兼容列式 numpy 和 dict 列表两种格式）。
        用于需要逐事件访问的代码（如可视化），替代直接访问 seq.events。
        注意：列式格式下每次迭代会构造一个临时 dict，仅适合小量访问。
        """
        if self.has_columnar_events:
            for i in range(self.n_events):
                sid    = int(self.event_sensor_ids[i])
                offset = SENSOR_OFFSETS[sid]
                dim    = SENSOR_DIMS[sid]
                yield {
                    'timestamp': float(self.event_timestamps[i]),
                    'sensor_id': sid,
                    'delta_t':   float(self.event_delta_ts[i]),
                    'label':     int(self.event_labels[i]),
                    'features':  self.event_features[i, offset:offset + dim].copy(),
                }
        else:
            yield from self.events


# ====================== ALFA 解析函数 ======================

def _parse_fault_type(seq_name: str) -> Optional[str]:
    """
    根据目录名解析故障类型。
    规则按优先级顺序应用（顺序不可颠倒）。
    含 'no_ground_truth' 的目录返回 None（调用方跳过）。
    """
    name_lower = seq_name.lower()

    # 规则 0：无标注序列，跳过
    if 'no_ground_truth' in name_lower:
        return None

    # 规则 1：正常飞行
    if 'no_failure' in name_lower:
        return 'no_failure'

    # 规则 2：复合故障（方向舵 + 副翼同时存在）
    if 'rudder' in name_lower and 'aileron' in name_lower:
        return 'compound_failure'

    # 规则 3：副翼故障（不含 rudder）
    if 'aileron' in name_lower:
        return 'aileron_failure'

    # 规则 4：升降舵故障
    if 'elevator' in name_lower:
        return 'elevator_failure'

    # 规则 5：方向舵故障（不含 aileron）
    if 'rudder' in name_lower:
        return 'rudder_failure'

    # 规则 6：发动机故障
    if 'engine' in name_lower:
        return 'engine_failure'

    # 无法识别的故障类型（跳过）
    logger.warning(f"无法识别故障类型：{seq_name}")
    return None


def _get_failure_status_files(fault_type: str) -> list:
    """
    根据故障类型返回需要读取的 failure_status 文件后缀列表。
    compound_failure 需要同时读取两个文件，取最小故障时刻。
    """
    mapping = {
        'engine_failure': ['failure_status-engines.csv'],
        'elevator_failure': ['failure_status-elevator.csv'],
        'compound_failure': ['failure_status-rudder.csv', 'failure_status-aileron.csv'],
        'aileron_failure': ['failure_status-aileron.csv'],
        'rudder_failure': ['failure_status-rudder.csv'],
        'no_failure': [],  # 无故障，无需读取
    }
    return mapping.get(fault_type, [])


def scan_sequences(processed_dir: Path) -> list:
    """
    扫描 processed/ 目录，返回所有有效序列的元数据列表。
    跳过含 'no_ground_truth' 的目录。
    按第三节 3.4 的规则解析故障类型。
    返回：[{'seq_id': str, 'seq_dir': Path, 'fault_type': str}, ...]
    """
    if not processed_dir.exists():
        raise FileNotFoundError(
            f"ALFA processed/ 目录不存在：{processed_dir}\n"
            f"请将 ALFA 数据集放置于 data/alfa/processed/"
        )

    results = []
    for seq_dir in sorted(processed_dir.iterdir()):
        if not seq_dir.is_dir():
            continue
        seq_id = seq_dir.name
        fault_type = _parse_fault_type(seq_id)
        if fault_type is None:
            # no_ground_truth 或无法识别，跳过
            continue
        results.append({
            'seq_id': seq_id,
            'seq_dir': seq_dir,
            'fault_type': fault_type,
        })

    return results


def _find_csv(seq_dir: Path, seq_id: str, topic_suffix: str) -> Optional[Path]:
    """
    在序列目录中查找指定话题的 CSV 文件。
    文件名 = f"{seq_id}-{topic_suffix}"
    若文件不存在返回 None（不抛异常）。
    """
    csv_path = seq_dir / f"{seq_id}-{topic_suffix}"
    if csv_path.exists():
        return csv_path
    return None


def _read_csv_with_timestamp(csv_path: Path) -> Optional[pd.DataFrame]:
    """
    读取一个话题 CSV，统一添加 timestamp_sec 列。

    ALFA 数据集（rostopic echo -p 导出）时间戳格式优先级：
    1. '%time'             — 纳秒整数（ALFA 实际格式，首列）
    2. 'header.stamp.secs' + 'header.stamp.nsecs' — 旧版分列格式
    3. 'timestamp' / 'time' — 其他备用列

    解析失败返回 None。
    """
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        logger.warning(f"CSV 读取失败 {csv_path.name}：{e}")
        return None

    if df.empty:
        return None

    # 优先：ALFA 标准格式 —— rostopic echo -p 导出的第一列 '%time'（纳秒）
    if '%time' in df.columns:
        df['timestamp_sec'] = df['%time'].astype(float) / 1e9
    # 次选：rosbag_to_csv 等工具导出的分列格式
    elif 'header.stamp.secs' in df.columns and 'header.stamp.nsecs' in df.columns:
        df['timestamp_sec'] = (
                df['header.stamp.secs'].astype(float) +
                df['header.stamp.nsecs'].astype(float) / 1e9
        )
    # 备用：直接时间戳列
    elif 'timestamp' in df.columns:
        df['timestamp_sec'] = df['timestamp'].astype(float)
    elif 'time' in df.columns:
        df['timestamp_sec'] = df['time'].astype(float)
    else:
        logger.warning(f"CSV 时间戳列缺失 {csv_path.name}")
        return None

    # 排序并去重
    df = df.sort_values('timestamp_sec').reset_index(drop=True)
    df = df.drop_duplicates(subset='timestamp_sec')

    return df


def _read_fault_time(seq_dir: Path, seq_id: str, fault_type: str) -> Optional[float]:
    """
    从 failure_status CSV 读取故障起始时刻（秒）。

    故障类型与文件的映射：
    - engine_failure     → failure_status-engines.csv
    - elevator_failure   → failure_status-elevator.csv
    - compound_failure   → failure_status-rudder.csv + failure_status-aileron.csv（取最小时刻）
    - aileron_failure    → failure_status-aileron.csv
    - rudder_failure     → failure_status-rudder.csv

    状态列识别（鲁棒）：
    排除 header.stamp.secs, header.stamp.nsecs, header.seq, header.frame_id,
    以及所有包含 'header' 或 'stamp' 的列名，取剩余第一列作为状态列。
    故障时刻 = 状态列第一次为 True/1 时的 timestamp_sec。

    若文件不存在或无法解析，返回 None（该序列将被跳过）。
    """
    if fault_type == 'no_failure':
        return float('inf')

    status_files = _get_failure_status_files(fault_type)
    fault_times = []

    for status_suffix in status_files:
        csv_path = _find_csv(seq_dir, seq_id, status_suffix)
        if csv_path is None:
            logger.warning(f"故障状态文件缺失：{seq_id}/{status_suffix}")
            continue

        df = _read_csv_with_timestamp(csv_path)
        if df is None or df.empty:
            continue

        # 识别状态列：排除时间戳相关列
        # 注意：'%time' 是 rostopic echo -p 导出的纳秒时间戳列，必须排除
        exclude_keywords = ['header', 'stamp', 'seq', 'frame_id', 'timestamp_sec']
        exclude_exact = {'%time', 'time', 'timestamp'}
        status_cols = [
            col for col in df.columns
            if col not in exclude_exact
               and not any(kw in col.lower() for kw in exclude_keywords)
        ]

        if not status_cols:
            logger.warning(f"无法识别状态列：{csv_path.name}")
            continue

        status_col = status_cols[0]

        # 将状态列转为布尔值（兼容 True/False 字符串和 0/1 数值）
        try:
            status = df[status_col].astype(str).str.lower()
            is_fault = (status == 'true') | (status == '1') | (df[status_col].astype(float) > 0.5)
        except Exception:
            is_fault = df[status_col].astype(bool)

        # 故障时刻 = 状态列第一次为 True 的时间戳
        fault_rows = df[is_fault]
        if fault_rows.empty:
            logger.warning(f"状态列全为 False：{csv_path.name}")
            continue

        fault_times.append(float(fault_rows['timestamp_sec'].iloc[0]))

    if not fault_times:
        return None

    # compound_failure 取最早故障时刻
    return min(fault_times)


def parse_sequence(seq_info: dict) -> Optional[FlightSequence]:
    """
    解析单条飞行序列，构建 FlightSequence 对象。

    读取以下话题 CSV（部分话题若不存在则对应特征列填零并记录警告）：
    - mavros-imu-data（必须存在，否则跳过）
    - mavros-global_position-local（必须存在，否则跳过）
    - mavros-global_position-global（可选，缺失时 GPS 全局特征填零）
    - mavros-nav_info-airspeed（可选，缺失时填零）
    - mavros-nav_info-roll（可选，缺失时填零）
    - mavros-nav_info-pitch（可选，缺失时填零）
    - mavros-rc-out（可选，缺失时填零）

    构建异步事件序列（格式一）：
    合并所有传感器事件，按 timestamp_sec 升序排列，计算 delta_t。

    构建同步等间隔序列（格式二）：
    以 40ms（25Hz）为公共时间步对各传感器做线性插值并拼接，
    生成 interp_mask（True=实际为插值填充位置，供 D 组使用）。
    """
    seq_id = seq_info['seq_id']
    seq_dir = seq_info['seq_dir']
    fault_type = seq_info['fault_type']

    try:
        # 读取故障时刻
        fault_time = _read_fault_time(seq_dir, seq_id, fault_type)
        if fault_time is None and fault_type != 'no_failure':
            logger.warning(f"序列 {seq_id} 无法获取故障时刻，跳过")
            return None
        if fault_time is None:
            fault_time = float('inf')

        # 话题文件名映射
        topic_files = {
            SENSOR_IMU: 'mavros-imu-data.csv',
            SENSOR_GPS_LOCAL: 'mavros-global_position-local.csv',
            SENSOR_GPS_GLOBAL: 'mavros-global_position-global.csv',
            SENSOR_AIRSPEED: 'mavros-nav_info-airspeed.csv',
            SENSOR_ROLL: 'mavros-nav_info-roll.csv',
            SENSOR_PITCH: 'mavros-nav_info-pitch.csv',
            SENSOR_RC_OUT: 'mavros-rc-out.csv',
        }

        # 读取各传感器数据
        sensor_dfs = {}
        for sensor_id, topic_file in topic_files.items():
            csv_path = _find_csv(seq_dir, seq_id, topic_file)
            if csv_path is None:
                if sensor_id in [SENSOR_IMU, SENSOR_GPS_LOCAL]:
                    # 必须存在的传感器，缺失则跳过整条序列
                    logger.warning(f"序列 {seq_id} 缺失必要传感器 {topic_file}，跳过")
                    return None
                # 可选传感器，记录警告
                logger.debug(f"序列 {seq_id} 缺失可选传感器 {topic_file}，该特征将填零")
                sensor_dfs[sensor_id] = None
                continue

            df = _read_csv_with_timestamp(csv_path)
            if df is None or df.empty:
                if sensor_id in [SENSOR_IMU, SENSOR_GPS_LOCAL]:
                    logger.warning(f"序列 {seq_id} 传感器 {topic_file} 为空，跳过")
                    return None
                sensor_dfs[sensor_id] = None
            else:
                sensor_dfs[sensor_id] = df

        # 提取各传感器特征
        def _extract_imu(df):
            """提取 IMU 6 维特征：angular_velocity xyz + linear_acceleration xyz
            ALFA CSV 列名格式：field.angular_velocity.x / field.linear_acceleration.x
            """
            cols = [
                'field.angular_velocity.x', 'field.angular_velocity.y', 'field.angular_velocity.z',
                'field.linear_acceleration.x', 'field.linear_acceleration.y', 'field.linear_acceleration.z',
            ]
            arr = np.zeros((len(df), 6))
            for i, col in enumerate(cols):
                if col in df.columns:
                    arr[:, i] = df[col].astype(float).fillna(0).values
            return df['timestamp_sec'].values, arr

        def _extract_gps_local(df):
            """提取 GPS 本地位置 6 维特征：position xyz + velocity xyz
            ALFA CSV 列名格式：field.pose.pose.position.x / field.twist.twist.linear.x
            """
            pos_cols = [
                'field.pose.pose.position.x',
                'field.pose.pose.position.y',
                'field.pose.pose.position.z',
            ]
            vel_cols = [
                'field.twist.twist.linear.x',
                'field.twist.twist.linear.y',
                'field.twist.twist.linear.z',
            ]
            arr = np.zeros((len(df), 6))
            for i, col in enumerate(pos_cols + vel_cols):
                if col in df.columns:
                    arr[:, i] = df[col].astype(float).fillna(0).values
            return df['timestamp_sec'].values, arr

        def _extract_gps_global(df):
            """提取 GPS 全局位置 3 维特征：latitude, longitude, altitude
            ALFA CSV 列名格式：field.latitude / field.longitude / field.altitude
            """
            cols = ['field.latitude', 'field.longitude', 'field.altitude']
            arr = np.zeros((len(df), 3))
            for i, col in enumerate(cols):
                if col in df.columns:
                    arr[:, i] = df[col].astype(float).fillna(0).values
            return df['timestamp_sec'].values, arr

        def _extract_single(df, col='field.measured'):
            """提取单维传感器数据（nav_info 系列：airspeed / roll / pitch）
            ALFA CSV 列名格式：field.measured（测量值）和 field.commanded（指令值）
            默认取 field.measured；若不存在则尝试 field.commanded 或 field.data。
            """
            arr = np.zeros((len(df), 1))
            # 按优先级查找可用列
            candidates = [col, 'field.measured', 'field.commanded', 'field.data', 'data']
            for c in candidates:
                if c in df.columns:
                    arr[:, 0] = df[c].astype(float).fillna(0).values
                    break
            return df['timestamp_sec'].values, arr

        def _extract_rc_out(df):
            """提取 RC 输出 4 维特征：channels 0-3
            ALFA CSV 列名格式：field.channels0 / field.channels1 / ...（无方括号）
            """
            arr = np.zeros((len(df), 4))
            for i in range(4):
                # ALFA 格式：field.channels0（无方括号）
                col = f'field.channels{i}'
                if col in df.columns:
                    arr[:, i] = df[col].astype(float).fillna(0).values
                    continue
                # 备用旧格式：channels[0]
                col_old = f'channels[{i}]'
                if col_old in df.columns:
                    arr[:, i] = df[col_old].astype(float).fillna(0).values
            return df['timestamp_sec'].values, arr

        # 提取各传感器的时间戳和特征矩阵
        sensor_data = {}

        # IMU（必须）
        ts, feat = _extract_imu(sensor_dfs[SENSOR_IMU])
        sensor_data[SENSOR_IMU] = (ts, feat)

        # GPS 本地（必须）
        ts, feat = _extract_gps_local(sensor_dfs[SENSOR_GPS_LOCAL])
        sensor_data[SENSOR_GPS_LOCAL] = (ts, feat)

        # GPS 全局（可选）
        if sensor_dfs.get(SENSOR_GPS_GLOBAL) is not None:
            ts, feat = _extract_gps_global(sensor_dfs[SENSOR_GPS_GLOBAL])
        else:
            # 填零
            ref_ts = sensor_data[SENSOR_IMU][0]
            ts, feat = ref_ts, np.zeros((len(ref_ts), 3))
        sensor_data[SENSOR_GPS_GLOBAL] = (ts, feat)

        # Airspeed（可选）
        if sensor_dfs.get(SENSOR_AIRSPEED) is not None:
            ts, feat = _extract_single(sensor_dfs[SENSOR_AIRSPEED])
        else:
            ref_ts = sensor_data[SENSOR_IMU][0]
            ts, feat = ref_ts, np.zeros((len(ref_ts), 1))
        sensor_data[SENSOR_AIRSPEED] = (ts, feat)

        # Roll（可选）
        if sensor_dfs.get(SENSOR_ROLL) is not None:
            ts, feat = _extract_single(sensor_dfs[SENSOR_ROLL])
        else:
            ref_ts = sensor_data[SENSOR_IMU][0]
            ts, feat = ref_ts, np.zeros((len(ref_ts), 1))
        sensor_data[SENSOR_ROLL] = (ts, feat)

        # Pitch（可选）
        if sensor_dfs.get(SENSOR_PITCH) is not None:
            ts, feat = _extract_single(sensor_dfs[SENSOR_PITCH])
        else:
            ref_ts = sensor_data[SENSOR_IMU][0]
            ts, feat = ref_ts, np.zeros((len(ref_ts), 1))
        sensor_data[SENSOR_PITCH] = (ts, feat)

        # RC 输出（可选）
        if sensor_dfs.get(SENSOR_RC_OUT) is not None:
            ts, feat = _extract_rc_out(sensor_dfs[SENSOR_RC_OUT])
        else:
            ref_ts = sensor_data[SENSOR_IMU][0]
            ts, feat = ref_ts, np.zeros((len(ref_ts), 4))
        sensor_data[SENSOR_RC_OUT] = (ts, feat)

        # ======= 构建异步事件序列（格式一，A/C 组） =======
        events = []
        for sensor_id, (timestamps, features) in sensor_data.items():
            for t_idx in range(len(timestamps)):
                ts_val = float(timestamps[t_idx])
                label = 1 if (ts_val >= fault_time and fault_time != float('inf')) else 0
                events.append({
                    'timestamp': ts_val,
                    'sensor_id': sensor_id,
                    'features': features[t_idx].copy(),
                    'label': label,
                    'delta_t': 0.0,  # 将在下面计算
                })

        # 按时间戳升序排列
        events.sort(key=lambda e: e['timestamp'])

        # 计算 delta_t（与上一事件的时间差，首个事件为 0.0）
        for i in range(1, len(events)):
            dt = events[i]['timestamp'] - events[i - 1]['timestamp']
            events[i]['delta_t'] = max(0.0, float(dt))

        # ======= 构建同步插值序列（格式二，B/D/E/G/F 组） =======
        # 确定时间范围
        all_timestamps = np.concatenate([s[0] for s in sensor_data.values()])
        t_start = float(all_timestamps.min())
        t_end = float(all_timestamps.max())

        # 生成 25Hz 等间隔时间轴
        sync_ts = np.arange(t_start, t_end + SYNC_STEP_SEC, SYNC_STEP_SEC)
        T = len(sync_ts)

        sync_feat = np.zeros((T, TOTAL_FEATURE_DIM), dtype=np.float32)
        interp_mask = np.ones((T, TOTAL_FEATURE_DIM), dtype=bool)  # 默认全部为插值（True）

        for sensor_id, (timestamps, features) in sensor_data.items():
            offset = SENSOR_OFFSETS[sensor_id]
            dim = SENSOR_DIMS[sensor_id]

            if len(timestamps) < 2:
                # 数据点过少，直接填零
                continue

            # 对每个特征维度做线性插值
            for d in range(dim):
                col_idx = offset + d
                interp_vals = np.interp(sync_ts, timestamps, features[:, d])
                sync_feat[:, col_idx] = interp_vals.astype(np.float32)

            # 标记实际有原始采样的时间步（非插值）
            # 策略：若同步时间步与最近原始样本的距离 < 半个原始采样间隔，则标记为非插值
            if len(timestamps) >= 2:
                median_interval = float(np.median(np.diff(timestamps)))
                for t_idx in range(T):
                    nearest_dist = float(np.min(np.abs(timestamps - sync_ts[t_idx])))
                    if nearest_dist <= median_interval / 2.0:
                        for d in range(dim):
                            interp_mask[t_idx, offset + d] = False  # False = 非插值（原始数据）

        # 生成同步标签和时间戳
        sync_labels = np.array(
            [1 if (t >= fault_time and fault_time != float('inf')) else 0 for t in sync_ts],
            dtype=np.int64
        )

        return FlightSequence(
            seq_id=seq_id,
            dataset='alfa',
            fault_type=fault_type,
            fault_time_sec=fault_time,
            events=events,
            sync_data=sync_feat,
            sync_labels=sync_labels,
            sync_timestamps=sync_ts.astype(np.float32),
            interp_mask=interp_mask,
        )

    except Exception as e:
        logger.error(f"解析序列 {seq_id} 时发生异常：{e}", exc_info=True)
        return None


# ====================== 并行 CSV 解析 ======================

def load_alfa_parallel(processed_dir: Path, max_workers: int = None) -> list:
    """
    并行解析 ALFA 所有序列，使用进程池加速 CSV 读取。
    max_workers 默认为 min(CPU核心数, 8)，避免内存压力。
    注意：使用 ProcessPoolExecutor 而非 ThreadPoolExecutor，因为 pandas 读 CSV 是
    CPU 密集型（GIL 会阻塞线程，进程池可绕过 GIL）。
    """
    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, 8)

    seq_infos = list(scan_sequences(processed_dir))
    results = []
    errors = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_info = {
            executor.submit(parse_sequence, info): info
            for info in seq_infos
        }
        for future in tqdm(
                as_completed(future_to_info),
                total=len(future_to_info),
                desc="并行解析飞行序列"
        ):
            info = future_to_info[future]
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
            except Exception as e:
                errors.append((info['seq_id'], str(e)))
                print(f"  ✗ 序列 {info['seq_id']} 解析失败：{e}")

    if errors:
        print(f"  共 {len(errors)} 条序列解析失败，已跳过")

    return results


# ====================== 5 折交叉验证划分 ======================

def get_fold_splits(sequences: list, n_splits: int = 5, seed: int = 42) -> list:
    """
    按二分类（故障/正常）分层划分 5 折。
    不按具体故障类型分层，原因：elevator_failure(2条) 和 compound_failure(1条)
    数量过少，无法支撑按 6 类分层的 StratifiedKFold(n_splits=5)。
    按二分类分层可保证每折测试集约含 7 条故障序列和 2 条正常序列。

    返回：[(train_idx, test_idx), ...] 列表，每个元素为一折的训练/测试索引
    """
    binary_labels = [0 if s.fault_type == 'no_failure' else 1 for s in sequences]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(sequences, binary_labels))


# ====================== 归一化工具 ======================

def compute_normalization(sequences: list, fold_k: int = None) -> dict:
    """
    从训练集序列计算归一化参数（均值和标准差）。
    按传感器分组计算（22 个独立特征分别归一化）。
    返回：{'mean': (22,), 'std': (22,)}
    """
    # 收集所有同步数据
    all_data = []
    for seq in sequences:
        if seq.sync_data is not None:
            all_data.append(seq.sync_data)

    if not all_data:
        # 无数据时返回零均值、单位方差
        return {
            'mean': np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32),
            'std': np.ones(TOTAL_FEATURE_DIM, dtype=np.float32),
        }

    combined = np.concatenate(all_data, axis=0)  # (N_total, 22)
    mean = combined.mean(axis=0).astype(np.float32)
    std = combined.std(axis=0).astype(np.float32)

    # 防止除以零（标准差极小的特征直接设为 1）
    std = np.where(std < 1e-8, 1.0, std)

    return {'mean': mean, 'std': std}


def apply_normalization(sequences: list, norm_params: dict) -> list:
    """
    将归一化参数应用到序列列表，返回归一化后的序列列表，不修改原始数据。

    支持两种异步格式：
      · 列式 numpy（UAV-SEAD）：单次 numpy 广播，O(1) Python 开销
      · dict 列表（ALFA）：浅拷贝 dict + 逐条归一化
    """
    mean = norm_params['mean'].astype(np.float32)  # (22,)
    std  = norm_params['std'].astype(np.float32)   # (22,)

    normalized = []
    for seq in sequences:
        # ── sync_data 归一化（两种格式通用）────────────────────────────────
        new_sync = ((seq.sync_data - mean) / std).astype(np.float32) \
                   if seq.sync_data is not None else None

        if seq.has_columnar_events:
            # ── 列式 numpy 格式（UAV-SEAD）：单次广播，极快 ────────────────
            # event_features 已是 (N,22)，直接对全矩阵广播归一化
            new_feat = ((seq.event_features - mean) / std).astype(np.float32)
            new_seq = FlightSequence(
                seq_id=seq.seq_id, dataset=seq.dataset,
                fault_type=seq.fault_type, fault_time_sec=seq.fault_time_sec,
                sync_data=new_sync,
                sync_labels=seq.sync_labels,
                sync_timestamps=seq.sync_timestamps,
                interp_mask=seq.interp_mask,
                event_timestamps=seq.event_timestamps,   # 只读，共享
                event_delta_ts=seq.event_delta_ts,       # 只读，共享
                event_sensor_ids=seq.event_sensor_ids,   # 只读，共享
                event_labels=seq.event_labels,           # 只读，共享
                event_features=new_feat,
                events=[],
            )
        else:
            # ── dict 列表格式（ALFA）：浅拷贝 dict，保留所有字段 ────────────
            new_events = []
            for event in seq.events:
                sid    = event['sensor_id']
                offset = SENSOR_OFFSETS[sid]
                dim    = SENSOR_DIMS[sid]
                feat   = (event['features'].astype(np.float32)
                          - mean[offset:offset + dim]) / std[offset:offset + dim]
                new_event = dict(event)
                new_event['features'] = feat
                new_events.append(new_event)
            new_seq = FlightSequence(
                seq_id=seq.seq_id, dataset=seq.dataset,
                fault_type=seq.fault_type, fault_time_sec=seq.fault_time_sec,
                sync_data=new_sync,
                sync_labels=seq.sync_labels,
                sync_timestamps=seq.sync_timestamps,
                interp_mask=seq.interp_mask,
                events=new_events,
            )

        normalized.append(new_seq)
    return normalized


# ====================== 统一加载入口 ======================

def rebuild_sync_from_events(seq) -> 'FlightSequence':
    """
    从已有 FlightSequence 重新构建同步插值数据。
    支持列式 numpy（UAV-SEAD）和 dict 列表（ALFA）两种格式。
    """
    from copy import deepcopy, copy as _copy
    new_seq = _copy(seq)   # 浅拷贝，稍后替换 sync 字段

    # ── 按传感器拆分时间戳和特征 ─────────────────────────────────────────────
    sensor_data = {}

    if seq.has_columnar_events:
        # 列式 numpy：按 sensor_id 布尔索引直接分组
        if seq.n_events == 0:
            return new_seq
        for sid, offset in SENSOR_OFFSETS.items():
            dim  = SENSOR_DIMS[sid]
            mask = (seq.event_sensor_ids == sid)
            if mask.sum() < 2:
                sensor_data[sid] = None
                continue
            ts_s   = seq.event_timestamps[mask]
            feat_s = seq.event_features[mask, offset:offset + dim]
            order  = np.argsort(ts_s)
            sensor_data[sid] = (ts_s[order], feat_s[order])
    else:
        # dict 列表（ALFA）
        if not seq.events:
            return new_seq
        sensor_ts   = {sid: [] for sid in SENSOR_OFFSETS}
        sensor_feat = {sid: [] for sid in SENSOR_OFFSETS}
        for event in seq.events:
            sid = event['sensor_id']
            if sid in sensor_ts:
                sensor_ts[sid].append(event['timestamp'])
                sensor_feat[sid].append(event['features'].copy())
        for sid in SENSOR_OFFSETS:
            if sensor_ts[sid]:
                ts_arr = np.array(sensor_ts[sid], dtype=np.float64)
                ft_arr = np.stack(sensor_feat[sid]).astype(np.float32)
                order  = np.argsort(ts_arr)
                sensor_data[sid] = (ts_arr[order], ft_arr[order])
            else:
                sensor_data[sid] = None

    # 确定时间范围
    all_ts = np.concatenate(
        [d[0] for d in sensor_data.values() if d is not None]
    )
    t_start = float(all_ts.min())
    t_end = float(all_ts.max())

    sync_ts = np.arange(t_start, t_end + SYNC_STEP_SEC, SYNC_STEP_SEC)
    T = len(sync_ts)

    sync_feat = np.zeros((T, TOTAL_FEATURE_DIM), dtype=np.float32)
    interp_mask = np.ones((T, TOTAL_FEATURE_DIM), dtype=bool)

    for sid, offset in SENSOR_OFFSETS.items():
        dim = SENSOR_DIMS[sid]
        if sensor_data[sid] is None or len(sensor_data[sid][0]) < 2:
            continue
        timestamps_s, features_s = sensor_data[sid]
        for d in range(dim):
            col_idx = offset + d
            sync_feat[:, col_idx] = np.interp(
                sync_ts, timestamps_s, features_s[:, d]
            ).astype(np.float32)
        # 标记非插值位置
        median_interval = float(np.median(np.diff(timestamps_s)))
        for t_idx in range(T):
            nearest_dist = float(np.min(np.abs(timestamps_s - sync_ts[t_idx])))
            if nearest_dist <= median_interval / 2.0:
                for d in range(dim):
                    interp_mask[t_idx, offset + d] = False

    fault_time = new_seq.fault_time_sec
    sync_labels = np.array(
        [1 if (t >= fault_time and fault_time != float('inf')) else 0 for t in sync_ts],
        dtype=np.int64
    )

    new_seq.sync_data = sync_feat
    new_seq.sync_labels = sync_labels
    new_seq.sync_timestamps = sync_ts.astype(np.float32)
    new_seq.interp_mask = interp_mask
    return new_seq


def _load_latest_alfa_cache() -> Optional[list]:
    """
    ALFA 缓存兜底加载。

    设计目的：训练/评估阶段应优先支持已经生成好的 cache/alfa_sequences_*.pkl，
    不强制要求 data/alfa/processed/ 中仍保留原始 CSV。这样在服务器迁移或删除
    原始 CSV 后，只要保留 pkl 缓存，仍可继续训练和评估。
    """
    caches = sorted(
        PROCESSED_DIR.glob("alfa_sequences_*.pkl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not caches:
        return None
    cache_path = caches[0]
    print(f"✓ 已加载 ALFA 预处理缓存（{cache_path.name}），跳过 CSV 解析步骤")
    with open(cache_path, 'rb') as f:
        return pickle.load(f)


def load_dataset(dataset_name: str, parse_workers: int = 0) -> list:
    """
    统一入口，自动选择解析器并使用缓存。
    dataset_name: 'alfa' 或 'uav_sead'
    parse_workers: CSV/ULog 解析并行进程数（0=自动，1=单进程调试）

    缓存策略：
      · UAV-SEAD：天然使用 data/uav_sead/processed/*.pkl，raw/ 只在首次解析需要。
      · ALFA：若 data/alfa/processed/ 原始 CSV 存在，则按目录名 hash 命中缓存；
              若原始 CSV 已删除/不可用，则自动回退到 cache/alfa_sequences_*.pkl。
    """
    if dataset_name == 'alfa':
        # 先处理“只有 pkl 缓存、没有原始 CSV”的部署场景。
        if not DATA_ALFA.exists():
            cached = _load_latest_alfa_cache()
            if cached is not None:
                return cached
            raise FileNotFoundError(
                f"ALFA 原始目录不存在，且未找到缓存：{DATA_ALFA} / {PROCESSED_DIR}/alfa_sequences_*.pkl\n"
                "请提供 data/alfa/processed/ 原始 CSV，或拷贝已生成的 cache/alfa_sequences_*.pkl。"
            )

        # 计算缓存 key：所有序列目录名的 MD5。若目录为空，也回退到已有 pkl。
        seq_names = sorted([d.name for d in DATA_ALFA.iterdir() if d.is_dir()])
        if not seq_names:
            cached = _load_latest_alfa_cache()
            if cached is not None:
                return cached
            raise FileNotFoundError(
                f"ALFA 原始目录为空，且未找到缓存：{DATA_ALFA} / {PROCESSED_DIR}/alfa_sequences_*.pkl"
            )

        cache_hash = hashlib.md5(''.join(seq_names).encode()).hexdigest()[:8]
        cache_path = PROCESSED_DIR / f"alfa_sequences_{cache_hash}.pkl"

        if cache_path.exists():
            print(f"✓ 已加载预处理缓存（{cache_path.name}），跳过解析步骤")
            with open(cache_path, 'rb') as f:
                return pickle.load(f)

        # 并行解析（parse_workers=0 自动检测，1 为单进程调试模式）
        if parse_workers == 1:
            print("使用单进程模式解析（调试用）...")
            seq_infos = list(scan_sequences(DATA_ALFA))
            seqs = [parse_sequence(info) for info in tqdm(seq_infos, desc="解析飞行序列")]
        else:
            actual_workers = parse_workers if parse_workers > 0 else None
            seqs = load_alfa_parallel(DATA_ALFA, max_workers=actual_workers)

        result = [s for s in seqs if s is not None]

        with open(cache_path, 'wb') as f:
            pickle.dump(result, f)
        print(f"✓ 解析完成（{len(result)} 条序列），已缓存至 {cache_path.name}")

        return result

    elif dataset_name == 'uav_sead':
        return load_uav_sead()
    else:
        raise ValueError(f"未知数据集：{dataset_name}，支持 'alfa' 或 'uav_sead'")


# ====================== 合成实验数据变换 ======================

def add_timestamp_jitter(sequences: list, sigma_ms: float, seed: int = None) -> list:
    """
    合成实验一：向所有事件时间戳注入高斯噪声。
    sigma_ms: 噪声标准差（毫秒），如 5/20/50/100
    操作：重新计算 delta_t（加噪后），保证同传感器内单调性（delta_t < 0 修正为 0）。
    返回深拷贝，不修改原始数据。

    设计说明：
    - A 组（LNN-Raw）：jitter 直接修改 delta_t，模拟时间戳噪声对 Δt 的影响
    - B/G 组（插值后）：jitter 先注入时间戳，再重新做插值，最后喂给模型
      → 此函数修改 events 中的 delta_t；sync_data 需在调用方重新插值
    这模拟了真实场景中时间戳噪声在整个处理流程中的影响。
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    sigma_sec = sigma_ms / 1000.0
    jittered = []

    for seq in sequences:
        if seq.has_columnar_events:
            # ── 列式 numpy 路径（UAV-SEAD）：纯 numpy，无 Python 循环 ────────
            N = seq.n_events
            if N == 0:
                jittered.append(seq)
                continue
            noise  = rng.normal(0, sigma_sec, N)
            new_ts = seq.event_timestamps + noise
            order  = np.argsort(new_ts, kind='stable')
            new_ts = new_ts[order]
            new_dt = np.zeros(N, dtype=np.float32)
            if N > 1:
                new_dt[1:] = np.maximum(0.0, np.diff(new_ts)).astype(np.float32)
            jittered.append(FlightSequence(
                seq_id=seq.seq_id, dataset=seq.dataset,
                fault_type=seq.fault_type, fault_time_sec=seq.fault_time_sec,
                sync_data=seq.sync_data, sync_labels=seq.sync_labels,
                sync_timestamps=seq.sync_timestamps, interp_mask=seq.interp_mask,
                event_timestamps=new_ts,
                event_delta_ts=new_dt,
                event_sensor_ids=seq.event_sensor_ids[order],
                event_labels=seq.event_labels[order],
                event_features=seq.event_features[order],
                events=[],
            ))
        else:
            # ── dict 列表路径（ALFA）────────────────────────────────────────
            new_seq = deepcopy(seq)
            if not new_seq.events:
                jittered.append(new_seq)
                continue
            n_events = len(new_seq.events)
            noise = rng.normal(0, sigma_sec, n_events)
            for i, event in enumerate(new_seq.events):
                event['timestamp'] = event['timestamp'] + noise[i]
            new_seq.events.sort(key=lambda e: e['timestamp'])
            new_seq.events[0]['delta_t'] = 0.0
            for i in range(1, len(new_seq.events)):
                dt = new_seq.events[i]['timestamp'] - new_seq.events[i - 1]['timestamp']
                new_seq.events[i]['delta_t'] = max(0.0, float(dt))
            jittered.append(new_seq)

    return jittered


def add_sensor_dropout(sequences: list, sensor_id: int, dropout_rate: float, seed: int = None) -> list:
    """
    合成实验二：随机丢弃指定传感器的事件。
    sensor_id: 0=IMU, 1=GPS_global, 2=GPS_local, 3=Airspeed, 4=Roll, 5=Pitch, 6=RC_out
    dropout_rate: 0.0-1.0，如 0.2/0.5/0.8
    建议对 GPS_global（sensor_id=1，原本只有 ~4Hz）做丢包实验，
    因为它是最稀疏的传感器，丢包效果最明显。
    返回深拷贝，不修改原始数据。
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    dropped = []

    for seq in sequences:
        if seq.has_columnar_events:
            # ── 列式 numpy 路径（UAV-SEAD）：布尔掩码，无 Python 循环 ─────────
            N = seq.n_events
            is_target = (seq.event_sensor_ids == sensor_id)
            keep = ~is_target | (rng.random(N) >= dropout_rate)
            new_ts  = seq.event_timestamps[keep]
            new_N   = len(new_ts)
            new_dt  = np.zeros(new_N, dtype=np.float32)
            if new_N > 1:
                new_dt[1:] = np.maximum(0.0, np.diff(new_ts)).astype(np.float32)
            dropped.append(FlightSequence(
                seq_id=seq.seq_id, dataset=seq.dataset,
                fault_type=seq.fault_type, fault_time_sec=seq.fault_time_sec,
                sync_data=seq.sync_data, sync_labels=seq.sync_labels,
                sync_timestamps=seq.sync_timestamps, interp_mask=seq.interp_mask,
                event_timestamps=new_ts,
                event_delta_ts=new_dt,
                event_sensor_ids=seq.event_sensor_ids[keep],
                event_labels=seq.event_labels[keep],
                event_features=seq.event_features[keep],
                events=[],
            ))
        else:
            # ── dict 列表路径（ALFA）────────────────────────────────────────
            new_seq = deepcopy(seq)
            new_events = []
            for event in new_seq.events:
                if event['sensor_id'] == sensor_id and rng.random() < dropout_rate:
                    continue
                new_events.append(event)
            new_seq.events = new_events
            if new_seq.events:
                new_seq.events[0]['delta_t'] = 0.0
                for i in range(1, len(new_seq.events)):
                    dt = new_seq.events[i]['timestamp'] - new_seq.events[i - 1]['timestamp']
                    new_seq.events[i]['delta_t'] = max(0.0, float(dt))
            dropped.append(new_seq)

    return dropped


# ====================== UAV-SEAD 解析器 ======================
#
# UAV-SEAD 使用 PX4 ULog 格式。
# 话题 → 特征槽位映射（保持与 ALFA SENSOR_OFFSETS 兼容）：
#   sensor_combined        gyro_rad[0..2] + accelerometer_m_s2[0..2] → 槽 0-5   (IMU)
#   vehicle_local_position x/y/z + vx/vy/vz                          → 槽 6-11  (GPS_LOCAL)
#   vehicle_air_data       baro_alt_meter                             → 槽 12    (AIRSPEED 槽复用)
#   actuator_controls_0    control[0..3]                              → 槽 15-18 (RC_OUT)
#   ekf2_innovations       vel_pos_innov[0..2]                        → 槽 19-21 (GPS_GLOBAL 槽复用)
#   槽 13-14 (ROLL/PITCH) 四旋翼无对应控制面，保持为零

_ULOG_TOPIC_MAP: dict = {
    'sensor_combined': [
        ('gyro_rad[0]', SENSOR_OFFSETS[SENSOR_IMU] + 0),
        ('gyro_rad[1]', SENSOR_OFFSETS[SENSOR_IMU] + 1),
        ('gyro_rad[2]', SENSOR_OFFSETS[SENSOR_IMU] + 2),
        ('accelerometer_m_s2[0]', SENSOR_OFFSETS[SENSOR_IMU] + 3),
        ('accelerometer_m_s2[1]', SENSOR_OFFSETS[SENSOR_IMU] + 4),
        ('accelerometer_m_s2[2]', SENSOR_OFFSETS[SENSOR_IMU] + 5),
    ],
    'vehicle_local_position': [
        ('x', SENSOR_OFFSETS[SENSOR_GPS_LOCAL] + 0),
        ('y', SENSOR_OFFSETS[SENSOR_GPS_LOCAL] + 1),
        ('z', SENSOR_OFFSETS[SENSOR_GPS_LOCAL] + 2),
        ('vx', SENSOR_OFFSETS[SENSOR_GPS_LOCAL] + 3),
        ('vy', SENSOR_OFFSETS[SENSOR_GPS_LOCAL] + 4),
        ('vz', SENSOR_OFFSETS[SENSOR_GPS_LOCAL] + 5),
    ],
    'vehicle_air_data': [
        ('baro_alt_meter', SENSOR_OFFSETS[SENSOR_AIRSPEED]),
    ],
    'actuator_controls_0': [
        ('control[0]', SENSOR_OFFSETS[SENSOR_RC_OUT] + 0),
        ('control[1]', SENSOR_OFFSETS[SENSOR_RC_OUT] + 1),
        ('control[2]', SENSOR_OFFSETS[SENSOR_RC_OUT] + 2),
        ('control[3]', SENSOR_OFFSETS[SENSOR_RC_OUT] + 3),
    ],
    'ekf2_innovations': [
        ('vel_pos_innov[0]', SENSOR_OFFSETS[SENSOR_GPS_GLOBAL] + 0),
        ('vel_pos_innov[1]', SENSOR_OFFSETS[SENSOR_GPS_GLOBAL] + 1),
        ('vel_pos_innov[2]', SENSOR_OFFSETS[SENSOR_GPS_GLOBAL] + 2),
    ],
}

# mapping.json class 字段 → 项目 fault_type 映射
_SEAD_CLASS_MAP: dict = {
    'normal': 'no_failure',
    'mechanical_electrical': 'engine_failure',  # 完整名（以防后续数据集版本变更）
    'mechanical': 'engine_failure',  # 实际数据集中使用的简写名
    'external_position': 'aileron_failure',  # 外部位置传感器异常
    'global_position': 'rudder_failure',  # GPS 全局位置异常
    'altitude': 'elevator_failure',  # 高度传感器异常
}
_SEAD_SKIP_CLASSES = {'uncategorized', ''}  # 跳过模糊/空标注


def _parse_ulog_sequence(ulg_path: Path, annotation: dict,
                         seq_id: str) -> Optional[FlightSequence]:
    """
    解析单个 PX4 ULog 文件，返回 FlightSequence。
    annotation: mapping.json 中对应 entry 的 value dict
    """
    try:
        from pyulog import ULog
    except ImportError:
        raise ImportError("pyulog 未安装，请运行：pip install pyulog")

    # ── 读取标注 ────────────────────────────────────────────────────────────
    # mapping.json 部分条目的 value 直接是 list（而非 dict），做兼容处理
    if isinstance(annotation, list):
        annotation = {'annotations': annotation}
    ann_list = annotation.get('annotations', [])
    if not ann_list:
        return None
    ann = ann_list[0]
    raw_cls = ann.get('class', 'Normal').lower().replace(' ', '_').strip()
    ranges = ann.get('ranges', [])

    if raw_cls in _SEAD_SKIP_CLASSES:
        return None

    fault_type = _SEAD_CLASS_MAP.get(raw_cls, 'no_failure')

    # ── 解析 ULog ────────────────────────────────────────────────────────────
    try:
        ulog = ULog(str(ulg_path))
    except Exception as e:
        logger.warning(f"ULog 解析失败 {ulg_path.name}: {e}")
        return None

    data_map = {d.name: d for d in ulog.data_list}

    if 'sensor_combined' not in data_map:
        return None

    sc = data_map['sensor_combined']
    ts_us = sc.data['timestamp'].astype(np.float64)
    ts_sec = ts_us / 1e6
    t_start, t_end = float(ts_sec[0]), float(ts_sec[-1])

    if t_end - t_start < 3.0:
        return None

    # ── 故障时刻（绝对 ULog 秒） ─────────────────────────────────────────────
    if fault_type == 'no_failure' or not ranges:
        fault_time_sec = float('inf')
    else:
        # ulog_annotation_tool 实际存储格式（嵌套结构）：
        #   ranges = [[channel_name, [[start_us, end_us], ...]], ...]
        # 示例：[["Position.Y", [[1109627798, 1114268039], [1109753207, 1110756504]]]]
        # 故障起始 = 所有通道所有区间中最小的 start_us
        all_starts = []
        for entry in ranges:
            if isinstance(entry, dict):
                # 兼容旧版 dict 格式 {"start": ..., "end": ...}
                try:
                    all_starts.append(float(entry.get('start', entry.get('from', ts_us[0]))))
                except (ValueError, TypeError):
                    pass
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                # 新版格式：[channel_name_str, [[start_us, end_us], ...]]
                intervals = entry[1]
                if isinstance(intervals, (list, tuple)):
                    for interval in intervals:
                        if isinstance(interval, (list, tuple)) and len(interval) >= 1:
                            try:
                                all_starts.append(float(interval[0]))
                            except (ValueError, TypeError):
                                pass
            elif isinstance(entry, (list, tuple)) and len(entry) >= 1:
                # 极简格式：[start_us, end_us]（保险兼容）
                try:
                    all_starts.append(float(entry[0]))
                except (ValueError, TypeError):
                    pass
        start_us = min(all_starts) if all_starts else float(ts_us[0])

        fault_time_sec = start_us / 1e6
        if not (t_start <= fault_time_sec <= t_end):
            logger.debug(f"{seq_id}: ranges 越界，使用序列中点")
            fault_time_sec = t_start + (t_end - t_start) * 0.5

    # ── 同步时间轴（25Hz）────────────────────────────────────────────────────
    sync_ts = np.arange(t_start, t_end + SYNC_STEP_SEC, SYNC_STEP_SEC)
    T = len(sync_ts)
    sync_feat = np.zeros((T, TOTAL_FEATURE_DIM), dtype=np.float32)
    interp_mask = np.ones((T, TOTAL_FEATURE_DIM), dtype=bool)

    # ── 逐话题插值 ───────────────────────────────────────────────────────────
    for topic_name, field_slots in _ULOG_TOPIC_MAP.items():
        if topic_name not in data_map:
            continue
        d = data_map[topic_name]
        topic_ts = d.data['timestamp'].astype(np.float64) / 1e6
        if len(topic_ts) < 2:
            continue
        order = np.argsort(topic_ts)
        topic_ts = topic_ts[order]
        median_dt = float(np.median(np.diff(topic_ts)))

        for field_name, slot_idx in field_slots:
            if field_name not in d.data:
                continue
            vals = d.data[field_name][order].astype(np.float32)
            sync_feat[:, slot_idx] = np.interp(sync_ts, topic_ts, vals)

        # 标记真实采样行（距最近原始点 ≤ 半个采样间隔 → 非插值）
        dists = np.array([float(np.min(np.abs(topic_ts - t))) for t in sync_ts])
        real_rows = dists <= (median_dt / 2.0)
        for _, slot_idx in field_slots:
            interp_mask[real_rows, slot_idx] = False

    # ── 标签 ─────────────────────────────────────────────────────────────────
    sync_labels = np.array(
        [1 if (fault_time_sec != float('inf') and t >= fault_time_sec) else 0
         for t in sync_ts],
        dtype=np.int64,
    )

    # ── 事件流（LNN 异步输入） ─────────────────────────────────────────────
    # 按话题生成事件，每个原始采样行 = 一个 event
    events: list = []
    for topic_name, field_slots in _ULOG_TOPIC_MAP.items():
        if topic_name not in data_map:
            continue
        d = data_map[topic_name]
        topic_ts = d.data['timestamp'].astype(np.float64) / 1e6
        order = np.argsort(topic_ts)
        topic_ts = topic_ts[order]

        # 确定该话题对应的 sensor_id 和槽基址
        slot_base = field_slots[0][1]
        sensor_id = next(
            (sid for sid, off in SENSOR_OFFSETS.items() if off == slot_base), None
        )
        if sensor_id is None:
            continue
        dim = SENSOR_DIMS[sensor_id]

        for row_i in range(len(topic_ts)):
            feat = np.zeros(dim, dtype=np.float32)
            has_data = False
            for field_name, slot_idx in field_slots:
                if field_name not in d.data:
                    continue
                local_i = slot_idx - slot_base
                if 0 <= local_i < dim:
                    feat[local_i] = float(d.data[field_name][order[row_i]])
                    has_data = True
            if has_data:
                events.append({
                    'sensor_id': sensor_id,
                    'timestamp': float(topic_ts[row_i]),
                    'features': feat,
                })

    events.sort(key=lambda e: e['timestamp'])

    # ── 补充 delta_t 和 label（与 ALFA 事件格式对齐，AsyncSensorDataset 需要）──
    if events:
        events[0]['delta_t'] = 0.0
        for i in range(1, len(events)):
            dt = events[i]['timestamp'] - events[i - 1]['timestamp']
            events[i]['delta_t'] = max(0.0, float(dt))
    for event in events:
        ts_val = event['timestamp']
        event['label'] = 1 if (fault_time_sec != float('inf') and ts_val >= fault_time_sec) else 0

    # ── 转为列式 numpy（替代 list[dict]，内存节省约 70%，序列化/归一化更快）──
    N = len(events)
    ev_ts  = np.array([e['timestamp'] for e in events], dtype=np.float64)
    ev_dt  = np.zeros(N, dtype=np.float32)
    if N > 1:
        ev_dt[1:] = np.maximum(0.0, np.diff(ev_ts)).astype(np.float32)
    ev_sid = np.array([e['sensor_id'] for e in events], dtype=np.int8)
    ev_lbl = np.array([e['label']     for e in events], dtype=np.int8)
    # 预置 22 维特征矩阵（每行已按 SENSOR_OFFSETS 放好，零填充其余槽）
    ev_feat = np.zeros((N, TOTAL_FEATURE_DIM), dtype=np.float32)
    for i, e in enumerate(events):
        sid    = e['sensor_id']
        offset = SENSOR_OFFSETS[sid]
        dim    = SENSOR_DIMS[sid]
        ev_feat[i, offset:offset + dim] = e['features']

    return FlightSequence(
        seq_id          = seq_id,
        dataset         = 'uav_sead',
        fault_type      = fault_type,
        fault_time_sec  = fault_time_sec,
        sync_data       = sync_feat,
        sync_labels     = sync_labels,
        sync_timestamps = sync_ts.astype(np.float32),
        interp_mask     = interp_mask,
        # 列式 numpy（新格式，events 留空）
        event_timestamps = ev_ts,
        event_delta_ts   = ev_dt,
        event_sensor_ids = ev_sid,
        event_labels     = ev_lbl,
        event_features   = ev_feat,
        events           = [],          # 不再存储 dict 列表
    )


def load_uav_sead(raw_dir: Optional[Path] = None,
                  cache_dir: Optional[Path] = None,
                  max_sequences: Optional[int] = None,
                  skip_uncategorized: bool = True,
                  parse_workers: int = 0) -> list:
    """
    加载 UAV-SEAD 数据集，返回 FlightSequence 列表。

    UAV-SEAD 特征槽位（22维，与 ALFA 兼容）：
      0-5   sensor_combined    gyro_rad[0..2] + accelerometer_m_s2[0..2]
      6-11  vehicle_local_position  x/y/z + vx/vy/vz
      12    vehicle_air_data   baro_alt_meter
      13-14 （零，四旋翼无对应控制面）
      15-18 actuator_controls_0 control[0..3]
      19-21 ekf2_innovations   vel_pos_innov[0..2]

    Parameters
    ----------
    raw_dir           : data/uav_sead/raw/
    cache_dir         : 解析缓存目录（默认 data/uav_sead/processed/）
    max_sequences     : 调试用，只加载前 N 条
    skip_uncategorized: 跳过 class=Uncategorized（默认 True）
    parse_workers     : 保留参数（当前单进程；可后续扩展并行）
    """
    import json as _json

    # ── 路径 ─────────────────────────────────────────────────────────────────
    if raw_dir is None:
        try:
            from config_paths import DATA_UAV_SEAD
            raw_dir = Path(DATA_UAV_SEAD) / "raw"
        except Exception:
            raw_dir = Path(__file__).parent.parent / "data" / "uav_sead" / "raw"
    raw_dir = Path(raw_dir)

    ulg_dir = raw_dir / "ulg_files"
    mapping_path = raw_dir / "mapping.json"

    if cache_dir is None:
        try:
            from config_paths import DATA_UAV_SEAD
            cache_dir = Path(DATA_UAV_SEAD) / "processed"
        except Exception:
            cache_dir = raw_dir.parent / "processed"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ── 优先使用已生成的 processed 缓存 ─────────────────────────────────────
    # 设计原则：训练/评估阶段不应强依赖 raw/mapping.json/ulg_files。
    # 如果用户已经把 data/uav_sead/processed/*.pkl 或整体 seadcache 传到机器上，
    # 则可以删除 raw/ 目录后直接训练。只有缓存不存在时，才回退到 raw ULog 解析。
    CACHE_FILE = cache_dir / "uav_sead_combined.seadcache"
    MAGIC      = b'SEAD_CACHE_V1\x00\x00'

    def _load_combined_cache() -> Optional[list]:
        if not CACHE_FILE.exists():
            return None
        size_mb = CACHE_FILE.stat().st_size / 1024 / 1024
        print(f"✓ UAV-SEAD 整体缓存命中（{size_mb:.0f} MB），读取中...")
        try:
            import struct as _struct
            import time as _time
            with open(CACHE_FILE, 'rb') as _f:
                magic = _f.read(len(MAGIC))
                if magic != MAGIC:
                    raise ValueError("缓存文件格式不匹配，请重新运行 build_sead_cache.py")
                n_total = _struct.unpack('<I', _f.read(4))[0]
                sequences = []
                bytes_read = 0
                _t0 = _time.time()
                bar_fmt = (
                    '  {desc}: {percentage:3.0f}%|{bar}|'
                    ' {n}/{total}条 [{elapsed}<{remaining}] {postfix}'
                )
                with tqdm(total=n_total, desc='读取缓存', unit='条',
                          dynamic_ncols=True, bar_format=bar_fmt) as pbar:
                    for _ in range(n_total):
                        header = _f.read(8)
                        if len(header) != 8:
                            raise EOFError("整体缓存提前结束")
                        chunk_len = _struct.unpack('<Q', header)[0]
                        data = _f.read(chunk_len)
                        if len(data) != chunk_len:
                            raise EOFError("整体缓存数据块不完整")
                        sequences.append(pickle.loads(data))
                        bytes_read += chunk_len + 8
                        _elapsed = _time.time() - _t0
                        _speed   = bytes_read / _elapsed / 1e6 if _elapsed > 1e-9 else 0
                        pbar.set_postfix_str(
                            f"{bytes_read/1024/1024:.0f}/{size_mb:.0f} MB"
                            f" | {_speed:.0f} MB/s"
                        )
                        pbar.update(1)
            print(f"✓ 加载完成：{len(sequences)} 条序列")
            return sequences
        except Exception as _e:
            print(f"⚠ 整体缓存读取失败（{_e or repr(_e)}），将尝试逐条 PKL 或 raw 解析...")
            return None

    def _load_individual_pkls() -> list:
        pkl_files = sorted(cache_dir.glob("*.pkl"))
        if max_sequences is not None:
            pkl_files = pkl_files[:max_sequences]
        sequences = []
        n_err = 0
        bar_fmt = (
            '  {desc}: {percentage:3.0f}%|{bar}|'
            ' {n}/{total}条 [{elapsed}<{remaining}] {postfix}'
        )
        with tqdm(pkl_files, desc='读取 UAV-SEAD PKL', unit='条',
                  dynamic_ncols=True, bar_format=bar_fmt) as pbar:
            for cache_file in pbar:
                try:
                    with open(cache_file, 'rb') as f:
                        obj = pickle.load(f)
                    if isinstance(obj, FlightSequence):
                        sequences.append(obj)
                    else:
                        n_err += 1
                except Exception:
                    n_err += 1
                pbar.set_postfix(已读=len(sequences), 跳过=n_err, refresh=False)
        print(f"✓ UAV-SEAD PKL 缓存加载完成：{len(sequences)} 条序列"
              + (f"，跳过 {n_err} 个无效 PKL" if n_err else ""))
        return sequences

    cached = _load_combined_cache()
    if cached is not None:
        return cached

    # 若 raw 不存在，但 processed/*.pkl 已存在，则直接用 PKL。
    # 这对应“只拷贝 processed 缓存到训练机”的部署方式。
    pkl_files_present = any(cache_dir.glob("*.pkl"))
    raw_available = mapping_path.exists() and ulg_dir.exists()
    if pkl_files_present and not raw_available:
        return _load_individual_pkls()

    if not mapping_path.exists():
        raise FileNotFoundError(
            f"mapping.json 不存在：{mapping_path}\n"
            f"若你已生成缓存，请确认 PKL 位于：{cache_dir}"
        )
    if not ulg_dir.exists():
        raise FileNotFoundError(
            f"ulg_files/ 不存在：{ulg_dir}\n"
            f"若你已生成缓存，请确认 PKL 位于：{cache_dir}"
        )

    # ── 读取标注 ─────────────────────────────────────────────────────────────
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping: dict = _json.load(f)
    logger.info(f"UAV-SEAD: mapping.json 共 {len(mapping)} 条")

    # ── 构建任务列表 ─────────────────────────────────────────────────────────
    tasks = []
    for file_key, annotation in mapping.items():
        key_path = Path(file_key.replace('/', os.sep))
        ulg_path = ulg_dir / (str(key_path) + '.ulg')
        if not ulg_path.exists():
            continue

        if skip_uncategorized:
            ann = annotation if isinstance(annotation, dict) else {'annotations': annotation}
            ann_list = ann.get('annotations', [])
            raw_cls = ann_list[0].get('class', '').lower().strip() if ann_list else ''
            if raw_cls in _SEAD_SKIP_CLASSES:
                continue

        seq_id = file_key.replace('/', '_').replace('\\', '_')
        tasks.append((seq_id, ulg_path, annotation))

    if max_sequences is not None:
        tasks = tasks[:max_sequences]

    logger.info(f"UAV-SEAD: 解析 {len(tasks)} 条序列")

    # ── 逐条加载（带个体 PKL 缓存 + .bad 标记回退）──────────────────────────
    if CACHE_FILE.exists():
        # 理论上前面已经尝试读取；走到这里说明整体缓存损坏，继续用逐条缓存或 raw。
        pass
    else:
        print(f"  ⚠ 未找到整体缓存，逐条加载/解析 {len(tasks)} 条序列...")
        print(f"    提示：可运行 python src/build_sead_cache.py 预先打包，后续加载更快")

    # ── 逐条加载（带个体 PKL 缓存 + .bad 标记回退）──────────────────────────
    sequences: list = []
    n_cache = n_new = n_err = 0

    bar_fmt = (
        '  {desc}: {percentage:3.0f}%|{bar}|'
        ' {n}/{total}条 [{elapsed}<{remaining}] {postfix}'
    )
    with tqdm(tasks, desc='加载 UAV-SEAD', unit='条',
              dynamic_ncols=True, bar_format=bar_fmt) as pbar:
        for seq_id, ulg_path, annotation in pbar:
            cache_file = cache_dir / f"{seq_id}.pkl"
            bad_file   = cache_dir / f"{seq_id}.bad"

            # 跳过已知解析失败的文件
            if bad_file.exists():
                n_err += 1
                pbar.set_postfix(缓存=n_cache, 新解析=n_new, 跳过=n_err, refresh=False)
                continue

            # 个体 PKL 缓存命中
            if cache_file.exists():
                try:
                    with open(cache_file, 'rb') as f:
                        sequences.append(pickle.load(f))
                    n_cache += 1
                    pbar.set_postfix(缓存=n_cache, 新解析=n_new, 跳过=n_err, refresh=False)
                    continue
                except Exception:
                    cache_file.unlink(missing_ok=True)

            # 解析 ULog（首次运行或缓存损坏）
            pbar.set_description(f'解析 {ulg_path.name[:20]}')
            try:
                seq = _parse_ulog_sequence(ulg_path, annotation, seq_id)
            except Exception as e:
                logger.warning(f"  解析异常 {seq_id}: {e}")
                seq = None

            if seq is None:
                try:
                    bad_file.touch()
                except Exception:
                    pass
                n_err += 1
                pbar.set_postfix(缓存=n_cache, 新解析=n_new, 跳过=n_err, refresh=False)
                continue

            # 保存个体 PKL
            try:
                with open(cache_file, 'wb') as f:
                    pickle.dump(seq, f, protocol=4)
            except Exception:
                pass

            sequences.append(seq)
            n_new += 1
            pbar.set_description('加载 UAV-SEAD')
            pbar.set_postfix(缓存=n_cache, 新解析=n_new, 跳过=n_err, refresh=False)

    # ── 统计 ─────────────────────────────────────────────────────────────────
    fault_dist: dict = {}
    for s in sequences:
        fault_dist[s.fault_type] = fault_dist.get(s.fault_type, 0) + 1
    logger.info(f"UAV-SEAD 加载完成：{len(sequences)} 条 | 分布：{fault_dist}")

    print(f"✓ 加载完成：{len(sequences)} 条序列")
    print(f"  建议运行 python src/build_sead_cache.py 打包整体缓存，后续加载更快")

    return sequences