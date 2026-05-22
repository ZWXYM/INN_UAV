"""
UAV-SEAD 数据集下载脚本

用法：
  python src/download_uav_sead.py

说明：
  默认以公开数据集方式下载；如果 Hugging Face 需要鉴权，
  请先在环境变量 HF_TOKEN 中设置自己的 token，脚本会自动读取。
"""

import os
import subprocess
import sys


def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("正在安装 huggingface_hub...")
    install("huggingface_hub")
    from huggingface_hub import snapshot_download


print("\n开始下载，支持断点续传，中断后重新运行可继续...\n")

token = os.environ.get("HF_TOKEN") or None
if token:
    print("✓ 已检测到 HF_TOKEN，将使用鉴权下载。")
else:
    print("ℹ 未检测到 HF_TOKEN，将尝试公开下载。")

snapshot_download(
    repo_id="aykutkabaoglu/uav-flight-anomaly-dataset",
    repo_type="dataset",
    local_dir="data/uav_sead/raw",
    token=token,
)

print("\n✓ 下载完成！文件保存在 data/uav_sead/raw/")
