"""
停车场车位识别引擎
===================
指向最优模型 NCCModel（NCC像素比较，F1=69.94%）。
"""

from .models.ncc_model import NCCModel as ParkingRecognizer
