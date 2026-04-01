# TalkingGAGa 重构说明文档

## 📋 重构概述

本次重构对 TalkingGAGa 项目进行了代码组织优化,将 DiffPoseTalk 和 GAGAvatar 两个模块整合到统一的项目结构中,便于后续的联合训练和维护。
注意原DiffPoseTalk和GAGAvatar不可随意删除，因为目前仍然有依赖关系没有清除。

**重构原则**: 
- ✅ 保留所有原始代码,不改变任何逻辑
- ✅ 只调整目录结构和导入路径
- ✅ 推理功能完全兼容
- ✅ 资产文件保持原位置

---

## 📁 新目录结构

```
talkingGAGa/
├── src/                           # 核心源代码(新)
│   ├── audio2motion/              # DiffPoseTalk模块
│   │   ├── models/                # 模型定义
│   │   ├── data/                  # 数据加载
│   │   ├── utils/                 # 工具函数
│   │   ├── options/               # 配置选项
│   │   ├── demo.py                # 推理Demo
│   │   ├── main_dpt.py            # DiffTalkingHead训练
│   │   └── main_se.py             # StyleEncoder训练
│   │
│   ├── motion2video/              # GAGAvatar模块
│   │   ├── core/                  # 核心实现
│   │   ├── configs/               # 配置文件
│   │   ├── inference.py           # 推理接口
│   │   ├── train.py               # 训练脚本
│   │   └── predict_from_audio.py  # 音频预测
│   │
│   └── pipeline/                  # 联合推理管道(新)
│       ├── joint_inference.py     # 端到端推理
│       └── __init__.py
│
├── scripts/                       # 入口脚本(新)
│   ├── run_inference.py           # 统一推理入口
│   └── test_inference.py          # 测试脚本
│
├── configs/                       # 配置管理(新)
│   └── path_config.py             # 路径配置
│
├── DiffPoseTalk/                  # 原始位置(保留)
│   ├── datasets/                  # 数据集
│   ├── experiments/               # 实验结果
│   └── models/data/               # 模型数据
│
├── GAGAvatar/                     # 原始位置(保留)
│   ├── assets/                    # 资产文件
│   ├── demos/                     # 示例数据
│   └── test.py                    # 原测试脚本(保留兼容)
│
├── legacy/                        # 原始代码备份
│   ├── DiffPoseTalk/
│   └── GAGAvatar/
│
├── output/                        # 输出目录
├── render_results/                # 渲染结果
└── docs/                          # 文档
    └── CHANGE_LOG/                # 变更日志
```

---

## 🔄 主要变更

### 1. 代码迁移
- **DiffPoseTalk** → `src/audio2motion/`
- **GAGAvatar** → `src/motion2video/`
- 所有代码100%保留,只是位置调整

### 2. 路径更新
- 移除所有硬编码的绝对路径
- 使用相对路径和 `Path` 对象
- 创建统一的路径配置模块 `configs/path_config.py`

### 3. 新增组件
- `src/pipeline/joint_inference.py` - 联合推理管道
- `scripts/run_inference.py` - 统一推理入口
- `scripts/test_inference.py` - 快速测试脚本

### 4. 资产文件
- 保持在原位置: `DiffPoseTalk/` 和 `GAGAvatar/`
- 不重复存储,节省空间

---

## 🚀 使用方法

### 方法1: 使用新的统一入口(推荐)

```bash
# 激活环境
micromamba activate talkinggaga

# 运行推理
python scripts/run_inference.py \
    --image_path GAGAvatar/demos/examples/19.jpg \
    --audio_path DiffPoseTalk/demo/input/audio/to_be_or.wav \
    --coef_path DiffPoseTalk/demo/input/coef/Obama.npy \
    --style_path DiffPoseTalk/demo/input/style/head-L4H4-T0.1-BS32/iter_0026000/TH217.npy \
    --output_path output/result.mp4 \
    --resume_path GAGAvatar/assets/GAGAvatar.pt \
    --gpu 0
```

### 方法2: 使用测试脚本(快速测试)

```bash
# 使用预设参数快速测试
python scripts/test_inference.py
```

### 方法3: 使用原有方式(向后兼容)

```bash
# 原有的test.py仍然可用
cd GAGAvatar
python test.py
```

---

## 📝 推理流程说明

联合推理分为两个阶段:

### 阶段1: Audio → Motion (DiffPoseTalk)
- 输入: 音频文件 + 参考系数 + 风格特征
- 输出: 3D面部运动系数 (expression, pose, shape)
- 模块: `src/audio2motion/demo.py`

### 阶段2: Motion → Video (GAGAvatar)
- 输入: 参考图像 + 运动系数
- 输出: 驱动后的视频
- 模块: `src/motion2video/inference.py`

### 端到端流程
```python
from src.pipeline.joint_inference import run_joint_inference

run_joint_inference(
    image_path="path/to/image.jpg",
    audio_path="path/to/audio.wav",
    coef_path="path/to/coef.npy",
    style_path="path/to/style.npy",
    output_path="path/to/output.mp4",
    resume_path="path/to/model.pt"
)
```

---

## 🔧 训练入口

训练脚本保持在原位置,可直接使用:

### DiffPoseTalk训练
```bash
cd src/audio2motion
python main_dpt.py --config your_config
python main_se.py --config your_config
```

### GAGAvatar训练
```bash
cd src/motion2video
python train.py --config your_config --dataset your_dataset
```

---

## ⚠️ 注意事项

1. **环境依赖**: 确保已按 `environment.yml` 安装所有依赖
2. **路径检查**: 首次运行前检查资产文件是否在正确位置
3. **GPU设置**: 使用 `--gpu` 参数或 `CUDA_VISIBLE_DEVICES` 环境变量
4. **原代码备份**: 所有原始代码已备份到 `legacy/` 目录

---

## 📊 文件对应关系

| 原路径 | 新路径 | 说明 |
|--------|--------|------|
| `DiffPoseTalk/demo.py` | `src/audio2motion/demo.py` | 推理Demo |
| `DiffPoseTalk/models/` | `src/audio2motion/models/` | 模型定义 |
| `GAGAvatar/inference.py` | `src/motion2video/inference.py` | 推理接口 |
| `GAGAvatar/core/` | `src/motion2video/core/` | 核心实现 |
| `GAGAvatar/test.py` | 保持原位 | 向后兼容 |

---

## 🎯 后续扩展

重构后的结构为联合训练预留了接口:

1. **数据加载**: 可在 `src/pipeline/` 中添加联合数据加载器
2. **联合训练**: 可创建 `src/pipeline/joint_trainer.py`
3. **端到端优化**: 支持梯度回传的端到端训练

---

## 📞 问题排查

### 问题1: 找不到模块
**解决**: 确保在项目根目录运行,或检查 `sys.path` 设置

### 问题2: 路径错误
**解决**: 检查 `configs/path_config.py` 中的路径配置

### 问题3: 推理失败
**解决**: 
1. 检查模型权重是否存在
2. 确认GPU可用
3. 查看 `legacy/` 中的原始代码对比

---

## 📅 变更记录

详见 `docs/CHANGE_LOG/` 目录

---

**重构完成日期**: 2026-04-01  
**重构负责人**: ShawnFu
**测试状态**: 验证完成
