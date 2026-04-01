#!/usr/bin/env python
"""
测试推理脚本 - 使用原test.py中的参数
"""
import os
import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'src' / 'motion2video'))

from src.pipeline.joint_inference import run_joint_inference


def main():
    # 使用原test.py中的参数
    image_path = str(PROJECT_ROOT / "GAGAvatar" / "demos" / "examples" / "19.jpg")
    audio_path = str(PROJECT_ROOT / "DiffPoseTalk" / "demo" / "input" / "audio" / "to_be_or.wav")
    coef_path = str(PROJECT_ROOT / "DiffPoseTalk" / "demo" / "input" / "coef" / "Obama.npy")
    style_path = str(PROJECT_ROOT / "DiffPoseTalk" / "demo" / "input" / "style" / "head-L4H4-T0.1-BS32" / "iter_0026000" / "TH217.npy")
    output_path = str(PROJECT_ROOT / "output" / "test_output.mp4")
    resume_path = str(PROJECT_ROOT / "GAGAvatar" / "assets" / "GAGAvatar.pt")
    
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    print("测试参数:")
    print(f"  image_path: {image_path}")
    print(f"  audio_path: {audio_path}")
    print(f"  coef_path: {coef_path}")
    print(f"  style_path: {style_path}")
    print(f"  output_path: {output_path}")
    print(f"  resume_path: {resume_path}")
    print()
    
    # 运行联合推理
    run_joint_inference(
        image_path=image_path,
        audio_path=audio_path,
        coef_path=coef_path,
        style_path=style_path,
        output_path=output_path,
        resume_path=resume_path,
        force_retrack=False,
        device='cuda'
    )


if __name__ == "__main__":
    main()
