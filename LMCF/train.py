# -*- coding: utf-8 -*-
"""
train.py — YOLOv8s + MAD-Conv + PCD-SPPF + BPRF + LTDA-Head 训练脚本
====================================================================
用法：
    # 默认读取同目录 data.yaml，200 轮
    python train.py

    # 常用参数
    python train.py --data data.yaml --epochs 200 --batch 8 --imgsz 640 --device 0

    # 断点续训
    python train.py --resume runs/exp/weights/last.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

import registry  # noqa: F401  必须最先导入：注册 4 个自定义模块
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DEFAULT_CFG = HERE / "yolov8s-improved.yaml"
DEFAULT_DATA = HERE / "data.yaml"
DEFAULT_WEIGHTS = HERE / "yolov8s.pt"


def read_nc(data_yaml: Path) -> int:
    """从数据集 yaml 里读出类别数。"""
    d = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if "nc" in d and d["nc"]:
        return int(d["nc"])
    if "names" in d:
        return len(d["names"])
    raise ValueError(f"{data_yaml} 里既没有 nc 也没有 names")


def build_model(cfg: Path, nc: int) -> YOLO:
    """按数据集的 nc 生成一份模型 yaml（不改动原始配置），再构建模型。"""
    d = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    d["nc"] = nc

    build_dir = HERE / "build"
    build_dir.mkdir(exist_ok=True)
    tmp_cfg = build_dir / f"{cfg.stem}_nc{nc}.yaml"
    tmp_cfg.write_text(
        yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    print(f"[构建] {cfg.name}  ->  nc={nc}")
    model = YOLO(str(tmp_cfg), task="detect")
    n = sum(p.numel() for p in model.model.parameters())
    print(f"[构建] 参数量 {n:,}  ({n / 1e6:.2f} M)")
    return model


def load_pretrained(model: YOLO, weights: Path) -> None:
    """加载预训练权重。形状不匹配的层（自定义模块、检测头）会自动跳过。"""
    if not weights.exists():
        print(f"[权重] 未找到 {weights.name}，将从头训练")
        return

    print(f"[权重] 加载 {weights}")
    model.load(str(weights))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8s 改进模型训练")
    p.add_argument("--cfg", type=Path, default=DEFAULT_CFG, help="模型结构 yaml")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="数据集 yaml")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="预训练权重")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0", help='"0" / "0,1" / "cpu"')
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=50, help="早停轮数")
    p.add_argument("--project", type=Path, default=HERE / "runs")
    p.add_argument("--name", type=str, default="yolov8s_improved")
    p.add_argument("--resume", type=str, default="", help="断点续训：填 last.pt 路径")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.resume:
        print(f"[续训] 从 {args.resume} 恢复")
        model = YOLO(args.resume, task="detect")
        model.train(resume=True)
        return

    nc = read_nc(args.data)
    model = build_model(args.cfg, nc)
    load_pretrained(model, args.weights)

    print(f"[训练] epochs={args.epochs} batch={args.batch} imgsz={args.imgsz} device={args.device}")
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        amp=True,
        project=str(args.project),
        name=args.name,
        seed=args.seed,
        pretrained=False,
        plots=True,
        val=True,
        save=True,
    )


if __name__ == "__main__":
    main()
