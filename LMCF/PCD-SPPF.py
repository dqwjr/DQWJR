# -*- coding: utf-8 -*-
"""
PCD-SPPF: Progressive Context Difference SPPF
=============================================
定位：主干末端的多尺度上下文建模（替代 SPPF）

    X  -> CBS 1x1 -> F                     (通道压缩到 c_ = e * c2)

    F1 = DWCBS 3x3, d=1 (F)
    F2 = DWCBS 3x3, d=2 (F1)
    F3 = DWCBS 3x3, d=3 (F2)               # 逐级放大的感受野

    D1 = F1
    D2 = F2 - F1
    D3 = F3 - F2                            # 相邻尺度的上下文差异

    Y  = CBS 1x1( Concat(F, D1, D2, D3) )

作用：用空洞深度卷积逐级扩大感受野，并把"相邻尺度之差"显式建模，
      比 SPPF 的最大池化堆叠更能保留弱纹理与细小结构。

用法（YAML）：
    - [-1, 1, PCDSPPF, [1024, 0.5]]         # c2, e

单独自测：
    python PCD-SPPF.py
"""

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv

__all__ = ["PCDSPPF", "DWCBS"]


class DWCBS(nn.Module):
    """Depthwise Conv + BN + SiLU，支持 dilation。"""

    def __init__(self, c, k=3, s=1, d=1):
        super().__init__()
        padding = d * (k - 1) // 2
        self.conv = nn.Conv2d(
            c, c, kernel_size=k, stride=s, padding=padding,
            dilation=d, groups=c, bias=False,
        )
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class PCDSPPF(nn.Module):
    """渐进式上下文差异 SPPF。"""

    def __init__(self, c1, c2, e=0.5):
        super().__init__()
        c_ = int(c2 * e)

        self.cv1 = Conv(c1, c_, k=1, s=1)

        self.dw1 = DWCBS(c_, k=3, s=1, d=1)
        self.dw2 = DWCBS(c_, k=3, s=1, d=2)
        self.dw3 = DWCBS(c_, k=3, s=1, d=3)

        self.cv2 = Conv(c_ * 4, c2, k=1, s=1)

    def forward(self, x):
        f = self.cv1(x)

        f1 = self.dw1(f)
        f2 = self.dw2(f1)
        f3 = self.dw3(f2)

        d1 = f1
        d2 = f2 - f1
        d3 = f3 - f2

        return self.cv2(torch.cat([f, d1, d2, d3], dim=1))


def _count_params(model):
    return sum(p.numel() for p in model.parameters())


def _test():
    print("========== PCD-SPPF 自测 ==========")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"当前设备: {device}")

    x = torch.randn(2, 512, 20, 20).to(device)
    model = PCDSPPF(512, 512).to(device)
    y = model(x)

    print("输入尺寸:", tuple(x.shape))
    print("输出尺寸:", tuple(y.shape))
    assert y.shape == (2, 512, 20, 20), "输出尺寸不符合预期"

    y.mean().backward()
    print("反向传播: 通过")
    print(f"PCD-SPPF 参数量: {_count_params(model):,}")
    print("========== 通过 ==========")


if __name__ == "__main__":
    _test()
