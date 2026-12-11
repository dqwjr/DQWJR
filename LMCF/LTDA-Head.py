# -*- coding: utf-8 -*-
"""
LTDA-Head: Lightweight Task-Decoupled Detection Head
====================================================
定位：检测头（替代 YOLOv8 原生 Detect Head）

单尺度单元：
    输入 X
      -> CBS 1x1 (stem)
      ├── 分类分支：DWCBS 3x3 ∥ DWCBS 5x5 -> Concat -> CBS 1x1 -> Conv1x1 -> Cls
      └── 回归分支：DWCBS 3x3 -> DWCBS 3x3 -> Conv1x1 -> Reg

作用：分类/回归彻底解耦，分支全部用深度可分离卷积，参数量与 FLOPs 大幅下降；
      分类分支并联 3x3 与 5x5 两种感受野，兼顾字符笔画细节与编号整体结构。

适配：Ultralytics 8.4.x 的 Detect 输出格式（dict: boxes / scores / feats），
      训练时直接用于 v8DetectionLoss，推理时复用 Detect._inference 解码。

用法（YAML，最后一个模块）：
    - [[18, 21, 24], 1, LTDAHead, [nc]]

单独自测：
    python LTDA-Head.py
"""

import math

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect

__all__ = ["LTDAHead", "LTDAUnit", "DWCBS"]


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


class LTDAUnit(nn.Module):
    """单尺度预测单元。"""

    def __init__(self, c, nc=80, reg_max=16):
        super().__init__()

        self.c = c
        self.nc = nc
        self.reg_max = reg_max
        self.reg_out = 4 * reg_max

        self.stem = Conv(c, c, k=1, s=1)

        # 分类分支：3x3 与 5x5 并联
        self.cls_dw3 = DWCBS(c, k=3, s=1)
        self.cls_dw5 = DWCBS(c, k=5, s=1)
        self.cls_fuse = Conv(c * 2, c, k=1, s=1)
        self.cls_pred = nn.Conv2d(c, nc, 1, 1, 0, bias=True)

        # 回归分支：3x3 串联
        self.reg_dw1 = DWCBS(c, k=3, s=1)
        self.reg_dw2 = DWCBS(c, k=3, s=1)
        self.reg_pred = nn.Conv2d(c, self.reg_out, 1, 1, 0, bias=True)

    def forward(self, x):
        """返回 (reg[B,4*reg_max,H,W], cls[B,nc,H,W])。"""
        x = self.stem(x)

        cls = self.cls_fuse(torch.cat([self.cls_dw3(x), self.cls_dw5(x)], dim=1))
        cls = self.cls_pred(cls)

        reg = self.reg_pred(self.reg_dw2(self.reg_dw1(x)))

        return reg, cls


class LTDAHead(Detect):
    """轻量化解耦检测头。"""

    # parse_model 会为 Detect 系列设置该属性，这里给个默认值防止外部直接实例化时报错
    legacy = True

    def __init__(self, nc=80, ch=()):
        super().__init__(nc=nc, ch=ch)

        # 移除原生 Detect 的 cv2 / cv3，避免无用参数计入统计
        for name in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
            if hasattr(self, name):
                delattr(self, name)

        self.no = self.nc + self.reg_max * 4

        self.ltda = nn.ModuleList(
            LTDAUnit(c, nc=self.nc, reg_max=self.reg_max) for c in ch
        )

    def forward_head(self, x):
        """返回 Ultralytics 8.4.x 需要的 dict。"""
        bs = x[0].shape[0]

        box_list, score_list = [], []
        for i in range(self.nl):
            reg, cls = self.ltda[i](x[i])
            box_list.append(reg.view(bs, 4 * self.reg_max, -1))
            score_list.append(cls.view(bs, self.nc, -1))

        return {
            "boxes": torch.cat(box_list, dim=-1),
            "scores": torch.cat(score_list, dim=-1),
            "feats": x,
        }

    def forward(self, x):
        preds = self.forward_head(x)

        if self.training:
            return preds

        y = self._inference(preds)
        return y if self.export else (y, preds)

    def bias_init(self):
        """重写偏置初始化（YOLO 的 1x1 输出层先验）。"""
        for unit, s in zip(self.ltda, self.stride):
            unit.reg_pred.bias.data[:] = 1.0
            stride_value = float(s) if float(s) > 0 else 8.0
            unit.cls_pred.bias.data[: self.nc] = math.log(
                5 / self.nc / (640 / stride_value) ** 2
            )


def _count_params(model):
    return sum(p.numel() for p in model.parameters())


def _test():
    print("========== LTDA-Head 自测 ==========")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"当前设备: {device}")

    nc, reg_max = 10, 16
    n = 160 * 160 + 80 * 80 + 40 * 40

    x = [
        torch.randn(2, 64, 160, 160).to(device),   # P2
        torch.randn(2, 128, 80, 80).to(device),    # P3
        torch.randn(2, 256, 40, 40).to(device),    # P4
    ]

    model = LTDAHead(nc=nc, ch=(64, 128, 256)).to(device)
    model.train()
    y = model(x)

    print("输出类型:", type(y).__name__, "| keys:", list(y.keys()))
    print("boxes :", tuple(y["boxes"].shape))
    print("scores:", tuple(y["scores"].shape))
    assert y["boxes"].shape == (2, 4 * reg_max, n), "boxes 输出尺寸错误"
    assert y["scores"].shape == (2, nc, n), "scores 输出尺寸错误"

    (y["boxes"].mean() + y["scores"].mean()).backward()
    print("反向传播: 通过")
    print(f"LTDA-Head 参数量: {_count_params(model):,}")
    print("========== 通过 ==========")


if __name__ == "__main__":
    _test()
