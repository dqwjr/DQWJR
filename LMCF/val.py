# -*- coding: utf-8 -*-
"""
val.py — 在验证集 / 测试集上评估改进模型
=========================================
用法：
    python val.py                                    # 默认用 best.pt + data.yaml
    python val.py --weights runs/exp/weights/best.pt --split test
    python val.py --data data.yaml --imgsz 640 --device 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import registry  # noqa: F401  必须最先导入
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8s 改进模型验证")
    p.add_argument("--weights", type=Path,
                   default=HERE / "runs" / "yolov8s_improved" / "weights" / "best.pt")
    p.add_argument("--data", type=Path, default=HERE / "data.yaml")
    p.add_argument("--split", type=str, default="val", help="val / test / train")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--project", type=Path, default=HERE / "runs" / "val")
    p.add_argument("--name", type=str, default="eval")
    p.add_argument("--save-json", type=Path, default=None, help="把指标另存为 json")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"找不到权重: {args.weights}")

    print(f"[验证] {args.weights}")
    model = YOLO(str(args.weights), task="detect")

    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        project=str(args.project),
        name=args.name,
        plots=True,
    )

    summary = {
        "weights": str(args.weights),
        "split": args.split,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }

    print("\n========== 结果 ==========")
    for k, v in summary.items():
        print(f"  {k:<12}{v}")
    print("==========================")

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[保存] {args.save_json}")


if __name__ == "__main__":
    main()
