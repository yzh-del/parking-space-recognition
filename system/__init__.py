"""
停车场车位识别系统
==================
通过传统计算机视觉技术，自动识别停车场图片中每个车位的占用状态。

用法:
    python -m system.viewer

    或者直接运行:
    python system/viewer.py
"""

from .recognizer import ParkingRecognizer
from .viewer import ParkingSystem
