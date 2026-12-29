"""
多模型对比框架
==============
包含4个车位识别模型 + 统一基类接口。
"""

from .base import BaseModel
from .ncc_model import NCCModel
from .cnn_model import CNNModel

MODELS = {
    "ncc": NCCModel,
    "rf": CNNModel,
}
