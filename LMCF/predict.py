# -*- coding: utf-8 -*-
"""
predict.py — 用训练好的改进模型做推理
======================================
用法：
    python predict.py                                  # 默认跑 sample/ 目录
    python predict.py --source test.jpg
    python predict.py --source imgs/ --conf 0.25 --save-txt
    python predict.py --source video.mp4 --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import registry  # noqa: F401  必须最先导入
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8s 改进模型推理")
    p.add_argument("--weights", type=Path,
                   default=HERE / "runs" / "yolov8s_improved" / "weights" / "best.pt")
    p.add_argument("--source", type=str, default=str(HERE / "sample"),
                   help="图片 / 目录 / 视频 / 摄像头编号")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", default="0")
    p.add_argument("--project", type=Path, default=HERE / "runs" / "predict")
    p.add_argument("--name", type=str, default="exp")
    p.add_argument("--save-txt", action="store_true", help="同时保存检测框 txt")
    p.add_argument("--show", action="store_true", help="弹窗显示结果")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"找不到权重: {args.weights}")

    model = YOLO(str(args.weights), task="detect")

    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        show=args.show,
        project=str(args.project),
        name=args.name,
    )

    print(f"\n[完成] 共处理 {len(results)} 个输入")
    for r in results[:5]:
        path = Path(r.path).name
        n = 0 if r.boxes is None else len(r.boxes)
        print(f"  {path}: {n} 个目标")

    print(f"[输出] {Path(results[0].save_dir).resolve() if results else args.project}")


if __name__ == "__main__":
    main()
