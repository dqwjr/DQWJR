# -*- coding: utf-8 -*-
"""
MAD-Conv: Max-Avg Difference Convolution
=========================================
定位：主干网络的下采样卷积（局部细节增强）

    X  -> CBS 1x1 -> F
    Fmax = MaxPool3x3(F)
    Favg = AvgPool3x3(F)
    D    = Fmax - Favg          # 局部显著性差异（边缘 / 字符笔画）
    Fenh = F + D                # 残差式细节补偿
    Y    = CBS 3x3,s=2(Fenh)    # 下采样输出

作用：在不增加可学习参数的前提下，把"最大响应 - 平均响应"作为细节先验
      补回特征，缓解小目标（如传感器编号字符）在 1/2 下采样时被平滑掉。

用法（YAML）：
    - [-1, 1, MADConv, [128, 3, 2]]     # c2, k, s

单独自测：
    python MAD-Conv.py
"""

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv

__all__ = ["MADConv"]


class MADConv(nn.Module):
    """最大-平均细节增强下采样卷积。"""

    def __init__(self, c1, c2, k=3, s=2):
        super().__init__()

        # 1x1 CBS：通道调整 + 基础特征映射
        self.cv1 = Conv(c1, c2, k=1, s=1)

        # 3x3 最大池化：局部显著响应
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        # 3x3 平均池化：局部平滑响应
        self.avgpool = nn.AvgPool2d(
            kernel_size=3, stride=1, padding=1, count_include_pad=False
        )

        # 3x3 CBS：下采样 + 细节融合
        self.cv2 = Conv(c2, c2, k=k, s=s)

    def forward(self, x):
        f = self.cv1(x)                 # 基础映射
        d = self.maxpool(f) - self.avgpool(f)   # 显著差异
        return self.cv2(f + d)          # 残差补偿后下采样


def _count_params(model):
    return sum(p.numel() for p in model.parameters())


def _test():
    print("========== MAD-Conv 自测 ==========")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"当前设备: {device}")

    x = torch.randn(2, 64, 160, 160).to(device)
    model = MADConv(64, 128, k=3, s=2).to(device)
    y = model(x)

    print("输入尺寸:", tuple(x.shape))
    print("输出尺寸:", tuple(y.shape))
    assert y.shape == (2, 128, 80, 80), "输出尺寸不符合预期"

    y.mean().backward()
    print("反向传播: 通过")

    base = Conv(64, 128, k=3, s=2).to(device)
    print(f"MAD-Conv 参数量 : {_count_params(model):,}")
    print(f"普通 Conv 参数量: {_count_params(base):,}")
    print(f"参数量差值      : {_count_params(model) - _count_params(base):+,}")
    print("========== 通过 ==========")


if __name__ == "__main__":
    _test()
