"""
联合推理管道
整合 Audio2Motion (DiffPoseTalk) 和 Motion2Video (GAGAvatar) 的端到端推理
"""
import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src' / 'motion2video'))

from src.motion2video.inference import inference_audio


def run_joint_inference(
    image_path,
    audio_path,
    coef_path,
    style_path,
    output_path,
    resume_path,
    force_retrack=False,
    device='cuda'
):
    """
    运行联合推理
    
    Args:
        image_path: 输入图像路径
        audio_path: 输入音频路径
        coef_path: 系数路径
        style_path: 风格路径
        output_path: 输出视频路径
        resume_path: GAGAvatar模型权重路径
        force_retrack: 是否强制重新追踪
        device: 设备 (cuda/cpu)
    
    Returns:
        输出视频路径
    """
    print("=" * 80)
    print("开始联合推理: Audio -> Motion -> Video")
    print("=" * 80)
    
    # 调用inference_audio进行端到端推理
    # 这个函数内部会:
    # 1. 调用 predict_from_audio (DiffPoseTalk) 生成motion coefficients
    # 2. 使用 GAGAvatar 将motion渲染成视频
    inference_audio(
        image_path=image_path,
        audio_path=audio_path,
        coef_path=coef_path,
        style_path=style_path,
        output_path=output_path,
        resume_path=resume_path,
        force_retrack=force_retrack,
        device=device
    )
    
    print("=" * 80)
    print(f"联合推理完成! 输出: {output_path}")
    print("=" * 80)
    
    return output_path
