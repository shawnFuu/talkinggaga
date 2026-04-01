"""
统一路径配置模块
用于管理项目中的所有路径,避免硬编码
"""
import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# 源代码目录
SRC_DIR = PROJECT_ROOT / 'src'
AUDIO2MOTION_DIR = SRC_DIR / 'audio2motion'
MOTION2VIDEO_DIR = SRC_DIR / 'motion2video'

# 数据和资产目录
DATASETS_DIR = PROJECT_ROOT / 'DiffPoseTalk' / 'datasets'
MODELS_DIR = PROJECT_ROOT / 'DiffPoseTalk' / 'models'
EXPERIMENTS_DIR = PROJECT_ROOT / 'DiffPoseTalk' / 'experiments'
ASSETS_DIR = PROJECT_ROOT / 'GAGAvatar' / 'assets'

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / 'output'
RENDER_RESULTS_DIR = PROJECT_ROOT / 'render_results'

# DiffPoseTalk相关路径
COEF_STATS_PATH = DATASETS_DIR / 'HDTF_TFHP' / 'lmdb' / 'stats_train.npz'
DPT_MODELS_DATA_DIR = MODELS_DIR / 'data'

def get_project_root():
    """获取项目根目录"""
    return PROJECT_ROOT

def setup_python_path():
    """设置Python路径,确保模块可以正确导入"""
    import sys
    paths_to_add = [
        str(PROJECT_ROOT),
        str(SRC_DIR),
        str(AUDIO2MOTION_DIR),
        str(MOTION2VIDEO_DIR),
    ]
    for path in paths_to_add:
        if path not in sys.path:
            sys.path.insert(0, path)
