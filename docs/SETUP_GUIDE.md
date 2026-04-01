# TalkingGAGa 安装和设置指南

## 📋 前置要求

- Python 3.10
- CUDA 11.8+ (用于GPU加速)
- Git
- Micromamba 或 Conda

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/your-username/talking-GAGa.git
cd talking-GAGa
```

### 2. 创建环境

```bash
conda env create -f environment.yml
micromamba activate talkinggaga
```

### 3. 安装依赖

#### 3.1 安装 diff-gaussian-rasterization

```bash
cd GAGAvatar
git clone https://github.com/graphdeco-inria/diff-gaussian-rasterization.git
cd diff-gaussian-rasterization
python setup.py install
cd ../..
```

#### 3.2 安装 psbody-mesh

```bash
# 参考: https://blog.csdn.net/weixin_51352126/article/details/134614580
git clone https://github.com/MPI-IS/mesh.git
cd mesh
pip install -e .
cd ..
```

### 4. 下载资产文件

需要下载以下资产文件并放置到相应位置：

#### DiffPoseTalk 资产
- `talkinggaga_asset/DiffPoseTalk/data` → `DiffPoseTalk/models/`
- `talkinggaga_asset/DiffPoseTalk/DPT` → `DiffPoseTalk/experiments/`
- `talkinggaga_asset/DiffPoseTalk/SE` → `DiffPoseTalk/experiments/`
- `talkinggaga_asset/DiffPoseTalk/HDTF_TFHP` → `DiffPoseTalk/datasets/`

#### GAGAvatar 资产
- `talkinggaga_asset/GAGAvatar/assets` → `GAGAvatar/assets/`

### 5. 下载预训练模型

使用国内镜像下载 Mask2Former 模型：

```bash
python scripts/download_mask2former.py
```

## 🎯 运行推理

### 方法1: 快速测试

```bash
python scripts/test_inference.py
```

### 方法2: 自定义参数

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

## 📁 目录结构

```
talking-GAGa/
├── src/                    # 重构后的源代码
│   ├── audio2motion/       # DiffPoseTalk 模块
│   ├── motion2video/       # GAGAvatar 模块
│   └── pipeline/           # 联合推理管道
├── scripts/                # 入口脚本
├── configs/                # 配置文件
├── docs/                   # 文档
├── DiffPoseTalk/          # 数据和资产 (需要下载)
├── GAGAvatar/             # 数据和资产 (需要下载)
└── models/                # 预训练模型缓存
```

## ⚠️ 注意事项

1. **不要删除原始目录**: `DiffPoseTalk/` 和 `GAGAvatar/` 目录仍然被重构后的代码依赖，不可随意删除
2. **模型文件**: 模型权重文件较大，已从Git仓库中排除，需要单独下载
3. **GPU内存**: 推理需要至少12GB GPU内存
4. **第一次运行**: 首次运行可能需要下载一些模型，请耐心等待

## 🐛 常见问题

### Q: 推理时提示找不到模型文件
A: 确保已按照步骤4下载并放置所有资产文件

### Q: diff-gaussian-rasterization 编译失败
A: 确保CUDA版本正确，参考GAGAvatar原仓库的安装说明

### Q: 推理速度很慢
A: 检查是否正确使用了GPU，可以通过 `nvidia-smi` 查看GPU使用情况

## 📖 更多文档

- [重构指南](REFACTOR_GUIDE.md)
- [变更日志](CHANGE_LOG/)
