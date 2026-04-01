# TalkingGAGa - Audio-driven Talking Head Generation

整合 DiffPoseTalk 和 GAGAvatar 的端到端音频驱动说话人头像生成系统。

## 📦 安装

### 1. 创建环境
```bash
conda env create -f environment.yml
micromamba activate talkinggaga
```

### 2. 安装依赖
- `diff-gaussian-rasterization`: 按 GAGAvatar 指引安装
- `psbody-mesh==0.4`: 需要clone原仓库安装，参考 https://blog.csdn.net/weixin_51352126/article/details/134614580

### 3. 下载资源文件
将资源放置在相应位置:
- `talkinggaga_asset/DiffPoseTalk/data` → `DiffPoseTalk/models`
- `talkinggaga_asset/DiffPoseTalk/DPT` 和 `SE` → `DiffPoseTalk/experiments`
- `talkinggaga_asset/DiffPoseTalk/HDTF_TFHP` → `DiffPoseTalk/datasets`
- `talkinggaga_asset/GAGAvatar/assets` → `GAGAvatar/assets`

## 🚀 使用方法

### 方法1: 统一入口(推荐)
```bash
python scripts/run_inference.py \
    --image_path GAGAvatar/demos/examples/19.jpg \
    --audio_path DiffPoseTalk/demo/input/audio/to_be_or.wav \
    --coef_path DiffPoseTalk/demo/input/coef/Obama.npy \
    --style_path DiffPoseTalk/demo/input/style/head-L4H4-T0.1-BS32/iter_0026000/TH217.npy \
    --output_path output/result.mp4 \
    --resume_path GAGAvatar/assets/GAGAvatar.pt \
    --gpu 0
```

### 方法2: 快速测试
```bash
python scripts/test_inference.py
```

### 方法3: 原有方式(兼容)
```bash
cd GAGAvatar
python test.py
```

## 📁 项目结构

```
talkingGAGa/
├── src/                    # 核心源代码
│   ├── audio2motion/       # DiffPoseTalk模块
│   ├── motion2video/       # GAGAvatar模块
│   └── pipeline/           # 联合推理管道
├── scripts/                # 入口脚本
├── DiffPoseTalk/          # 数据和资产
├── GAGAvatar/             # 数据和资产
└── docs/                  # 文档
    ├── REFACTOR_GUIDE.md  # 重构说明
    └── CHANGE_LOG/        # 变更日志
```

## 📖 文档

- [重构说明](docs/REFACTOR_GUIDE.md) - 详细的重构文档和使用指南
- [变更日志](docs/CHANGE_LOG/) - 所有变更记录

## 🔧 训练

训练脚本保持在原位置:
- DiffPoseTalk: `src/audio2motion/main_dpt.py`
- GAGAvatar: `src/motion2video/train.py`

## ⚠️ 注意

重构后所有硬编码路径已改为相对路径，无需手动替换路径。
