# config_paths.py - 项目路径配置，所有模块通过此文件获取标准化路径
# 导入即自动创建所有必要目录

from pathlib import Path

# 项目根目录（src/ 的上一级）
PROJECT_ROOT = Path(__file__).parent.parent

# 数据目录
DATA_ALFA = PROJECT_ROOT / "data" / "alfa" / "processed"
DATA_UAV_SEAD = PROJECT_ROOT / "data" / "uav_sead"  # 阶段二预留

# 预处理缓存目录（程序自动生成，存放序列 pkl、归一化参数等训练产物）
# 原名 processed/，已重命名为 cache/ 以区分 data/alfa/processed/（源数据）
PROCESSED_DIR = PROJECT_ROOT / "cache"

# 模型存储目录
MODELS_LNN = PROJECT_ROOT / "models" / "lnn"
MODELS_BASE = PROJECT_ROOT / "models" / "baselines"
MODELS_EKF = PROJECT_ROOT / "models" / "ekf"
MODELS_LNN_SEAD = PROJECT_ROOT / "models" / "lnn_sead"
MODELS_BASE_SEAD = PROJECT_ROOT / "models" / "baselines_sead"
MODELS_EKF_SEAD = PROJECT_ROOT / "models" / "ekf_sead"

# PRE 单一划分模型目录（非 5 折，供预实验/快速成稿使用）
MODELS_PRE_LNN = PROJECT_ROOT / "models" / "pre_lnn"
MODELS_PRE_BASE = PROJECT_ROOT / "models" / "pre_baselines"
MODELS_PRE_EKF = PROJECT_ROOT / "models" / "pre_ekf"
MODELS_PRE_LNN_SEAD = PROJECT_ROOT / "models" / "pre_lnn_sead"
MODELS_PRE_BASE_SEAD = PROJECT_ROOT / "models" / "pre_baselines_sead"
MODELS_PRE_EKF_SEAD = PROJECT_ROOT / "models" / "pre_ekf_sead"

# 结果目录
RESULTS_FIG = PROJECT_ROOT / "results" / "figures"
RESULTS_TAB = PROJECT_ROOT / "results" / "tables"
RESULTS_LOG = PROJECT_ROOT / "results" / "logs"

# 自动创建所有目录（幂等操作，已存在不报错）
for _p in [PROCESSED_DIR,
           MODELS_LNN / "checkpoints", MODELS_LNN / "best",
           MODELS_BASE / "checkpoints", MODELS_BASE / "best",
           MODELS_EKF,
           MODELS_LNN_SEAD / "checkpoints", MODELS_LNN_SEAD / "best",
           MODELS_BASE_SEAD / "checkpoints", MODELS_BASE_SEAD / "best",
           MODELS_EKF_SEAD,
           MODELS_PRE_LNN / "checkpoints", MODELS_PRE_LNN / "best",
           MODELS_PRE_BASE / "checkpoints", MODELS_PRE_BASE / "best",
           MODELS_PRE_EKF,
           MODELS_PRE_LNN_SEAD / "checkpoints", MODELS_PRE_LNN_SEAD / "best",
           MODELS_PRE_BASE_SEAD / "checkpoints", MODELS_PRE_BASE_SEAD / "best",
           MODELS_PRE_EKF_SEAD,
           RESULTS_FIG, RESULTS_TAB, RESULTS_LOG]:
    _p.mkdir(parents=True, exist_ok=True)