#!/usr/bin/env python
"""
下载 Mask2Former 模型到本地
使用HuggingFace镜像加速下载
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from transformers import Mask2FormerForUniversalSegmentation
from pathlib import Path

# 设置本地缓存目录
model_name = "facebook/mask2former-swin-tiny-coco-instance"
cache_dir = Path(__file__).parent.parent / "models" / "huggingface" / "mask2former-swin-tiny-coco-instance"
cache_dir.mkdir(parents=True, exist_ok=True)

print(f"正在下载模型: {model_name}")
print(f"保存到: {cache_dir}")
print("使用镜像: https://hf-mirror.com")

# 下载模型
model = Mask2FormerForUniversalSegmentation.from_pretrained(
    model_name,
    cache_dir=str(cache_dir)
)

print(f"模型下载完成!")
print(f"模型保存在: {cache_dir}")
