#!/usr/bin/env python
"""
TalkingGAGa 统一推理入口
支持端到端的 Audio -> Motion -> Video 推理
"""
import os
import sys
import argparse
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'src' / 'motion2video'))

from src.pipeline.joint_inference import run_joint_inference


def main():
    parser = argparse.ArgumentParser(description='TalkingGAGa - Audio-driven Talking Head Generation')
    
    # 输入参数
    parser.add_argument('--image_path', type=str, required=True,
                        help='输入图像路径')
    parser.add_argument('--audio_path', type=str, required=True,
                        help='输入音频路径')
    parser.add_argument('--coef_path', type=str, required=True,
                        help='系数路径')
    parser.add_argument('--style_path', type=str, required=True,
                        help='风格路径')
    parser.add_argument('--output_path', type=str, required=True,
                        help='输出视频路径')
    parser.add_argument('--resume_path', type=str, required=True,
                        help='GAGAvatar模型权重路径')
    
    # 可选参数
    parser.add_argument('--force_retrack', action='store_true',
                        help='是否强制重新追踪')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备 (cuda/cpu)')
    parser.add_argument('--gpu', type=str, default='0',
                        help='GPU设备ID')
    
    args = parser.parse_args()
    
    # 设置GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    
    # 运行联合推理
    run_joint_inference(
        image_path=args.image_path,
        audio_path=args.audio_path,
        coef_path=args.coef_path,
        style_path=args.style_path,
        output_path=args.output_path,
        resume_path=args.resume_path,
        force_retrack=args.force_retrack,
        device=args.device
    )


if __name__ == "__main__":
    main()
