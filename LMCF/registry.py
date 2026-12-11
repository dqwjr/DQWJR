# -*- coding: utf-8 -*-
"""
registry.py — 把 4 个自定义模块接入 Ultralytics
================================================
Ultralytics 没有开放"注册自定义模块"的插件接口，YAML 里写的模块名必须能在
`ultralytics.nn.tasks` 的全局命名空间里找到，并且要能正确推断输入/输出通道。
所以这里在**运行时**给 `parse_model` 打一个补丁（不改动 site-packages 里的任何文件）：

    1. 把 MADConv / PCDSPPF / BPRF / LTDAHead 注入解析命名空间；
    2. 在 `parse_model` 的分支链最前面插入三条自定义分支：
         - 单输入模块（MADConv / PCDSPPF）：c1 = 上一层通道，c2 = args[0] * width
         - 双输入模块（BPRF）：c1 = 两路通道列表，c2 = args[0] * width
         - 检测头（LTDAHead）：args = [nc, [各层通道]]

使用方式（train.py / val.py / predict.py 开头一行即可）：

    import registry  # noqa: F401  —— 必须先于 YOLO 构建模型

依赖：ultralytics >= 8.3（本项目在 8.4.41 + torch 2.2.1 上验证通过）
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import ultralytics.nn.tasks as tasks

__all__ = ["MADConv", "PCDSPPF", "BPRF", "LTDAHead", "CUSTOM_MODULES", "install"]

_HERE = Path(__file__).resolve().parent


def _load_file(filename: str, module_name: str):
    """按文件路径加载模块（文件名带连字符，不能直接 import）。"""
    path = _HERE / filename
    if not path.exists():
        raise FileNotFoundError(f"缺少模块文件: {path}")

    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module          # 供 torch.load 反序列化时找回类
    spec.loader.exec_module(module)
    return module


_mad = _load_file("MAD-Conv.py", "cet_mad_conv")
_pcd = _load_file("PCD-SPPF.py", "cet_pcd_sppf")
_bprf = _load_file("BPRF.py", "cet_bprf")
_ltda = _load_file("LTDA-Head.py", "cet_ltda_head")

MADConv = _mad.MADConv
PCDSPPF = _pcd.PCDSPPF
BPRF = _bprf.BPRF
LTDAHead = _ltda.LTDAHead

CUSTOM_MODULES = {
    "MADConv": MADConv,
    "PCDSPPF": PCDSPPF,
    "BPRF": BPRF,
    "LTDAHead": LTDAHead,
}

_ANCHOR = "        if m in base_modules:\n"
_INJECT = """\
        if m in _CUSTOM_SINGLE:
            c1, c2 = ch[f], args[0]
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m is _CUSTOM_BPRF:
            c1 = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [*c1, c2]
        elif m is _CUSTOM_HEAD:
            c2 = ch[f[0]]
            args = [nc, [ch[x] for x in f]]
        elif m in base_modules:
"""


def _install_parse_model() -> None:
    """把自定义分支注入 parse_model（幂等）。"""
    if getattr(tasks.parse_model, "_custom_patched", False):
        return

    src = inspect.getsource(tasks.parse_model)
    if _ANCHOR not in src:
        raise RuntimeError(
            "当前 ultralytics 版本的 parse_model 结构与预期不符，补丁无法自动注入。\n"
            "请把下面的分支手动加到 ultralytics/nn/tasks.py 的 parse_model 中"
            "（位置：`if m in base_modules:` 之前）：\n\n" + _INJECT
        )

    patched_src = src.replace(_ANCHOR, _INJECT, 1)

    namespace = dict(tasks.__dict__)
    namespace.update(
        {
            "_CUSTOM_SINGLE": frozenset({MADConv, PCDSPPF}),
            "_CUSTOM_BPRF": BPRF,
            "_CUSTOM_HEAD": LTDAHead,
            "MADConv": MADConv,
            "PCDSPPF": PCDSPPF,
            "BPRF": BPRF,
            "LTDAHead": LTDAHead,
        }
    )
    exec(compile(patched_src, "<patched parse_model>", "exec"), namespace)

    new_fn = namespace["parse_model"]
    new_fn._custom_patched = True
    tasks.parse_model = new_fn


def install() -> None:
    """注册自定义模块 + 打补丁，可重复调用。"""
    for name, cls in CUSTOM_MODULES.items():
        setattr(tasks, name, cls)      # 让 globals()[m] 能找到
    _install_parse_model()


install()


if __name__ == "__main__":
    from ultralytics import YOLO

    print("[1] 自定义模块:", ", ".join(CUSTOM_MODULES))
    cfg = _HERE / "yolov8s-improved.yaml"
    model = YOLO(str(cfg), task="detect")
    n = sum(p.numel() for p in model.model.parameters())
    print(f"[2] 模型构建成功，参数量 {n:,}")
    print(model.model)
