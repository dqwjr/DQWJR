# -*- coding: utf-8 -*-
"""
BPRF: Bi-Prior Residual Fusion
==============================
定位：颈部（Neck）的深浅层特征融合（替代直接 Concat）

    输入两路特征：fd（深层语义，来自上一级上采样/下采样）
                  fl（浅层细节，来自主干跳连）

    fd -> CBS 1x1 -> fd'
    fl -> CBS 1x1 -> fl'                  # 通道对齐到同一宽度

    Ps = DWCBS 3x3(fd')                   # 语义先验
    Pd = DWCBS 3x3(fl')                   # 细节先验

    G  = Sigmoid(Conv1x1(Concat(Ps, Pd))) # 逐像素空间门控
    P  = G * Ps + (1 - G) * Pd            # 自适应双先验融合

    Fm = fd' + fl' + P                    # 残差式叠加
    Fr = DWCBS 3x3(Fm)                    # 局部细化
    Y  = CBS 1x1(Fm + Fr)

作用：不再把两路特征简单拼接，而是用门控决定"每个位置更信语义还是更信细节"，
      对小目标与弱纹理更友好，同时参数量远小于同等宽度的 Concat+C2f。

用法（YAML，注意该模块是两个输入）：
    - [[-1, 6], 1, BPRF, [512]]           # c_out（c_deep / c_shallow 自动推断）

单独自测：
    python BPRF.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = ["BPRF", "DWCBS"]


class DWCBS(nn.Module):
    """Depthwise Conv + BN + SiLU，支持 dilation。"""

    def __init__(self, c, k=3, s=1, d=1):
        super().__init__()
        p = d * (k - 1) // 2
        self.conv = nn.Conv2d(
            c, c, kernel_size=k, stride=s, padding=p,
            dilation=d, groups=c, bias=False,
        )
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class BPRF(nn.Module):
    """门控双先验残差融合。"""

    def __init__(self, c_deep, c_shallow, c_out):
        super().__init__()

        self.cv_deep = Conv(c_deep, c_out, k=1, s=1)
        self.cv_shallow = Conv(c_shallow, c_out, k=1, s=1)

        self.ps = DWCBS(c_out, k=3, s=1)
        self.pd = DWCBS(c_out, k=3, s=1)

        # 轻量空间门控：2C -> 1
        self.gate = nn.Sequential(
            nn.Conv2d(c_out * 2, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        self.refine = DWCBS(c_out, k=3, s=1)
        self.cv_out = Conv(c_out, c_out, k=1, s=1)

    def forward(self, x):
        """
        x: list / tuple，两路特征
           x[0] = fd 深层语义
           x[1] = fl 浅层细节
        """
        fd, fl = x

        # 尺寸不一致时对齐到浅层特征的分辨率（正常配置下不会触发）
        if fd.shape[-2:] != fl.shape[-2:]:
            fd = F.interpolate(fd, size=fl.shape[-2:], mode="nearest")

        fd_ = self.cv_deep(fd)
        fl_ = self.cv_shallow(fl)

        ps = self.ps(fd_)
        pd = self.pd(fl_)

        g = self.gate(torch.cat([ps, pd], dim=1))
        p = g * ps + (1.0 - g) * pd

        fm = fd_ + fl_ + p
        fr = self.refine(fm)

        return self.cv_out(fm + fr)


def _count_params(model):
    return sum(p.numel() for p in model.parameters())


def _test():
    print("========== BPRF 自测 ==========")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"当前设备: {device}")

    # 模拟 Top-down：深层已上采样到 40x40
    fd = torch.randn(2, 512, 40, 40).to(device)
    fl = torch.randn(2, 256, 40, 40).to(device)

    model = BPRF(c_deep=512, c_shallow=256, c_out=256).to(device)
    y = model([fd, fl])

    print("深层输入:", tuple(fd.shape))
    print("浅层输入:", tuple(fl.shape))
    print("输出尺寸:", tuple(y.shape))
    assert y.shape == (2, 256, 40, 40), "输出尺寸不符合预期"

    y.mean().backward()
    print("反向传播: 通过")
    print(f"BPRF 参数量: {_count_params(model):,}")
    print("========== 通过 ==========")


if __name__ == "__main__":
    _test()
