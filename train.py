# -*- coding: utf-8 -*-
"""Train the PCB missing-component classifier (YOLO11n-cls).

Usage:
    python prepare_dataset.py --src /path/to/raw_dataset --dst dataset
    python train.py --data dataset --epochs 50 --imgsz 224
"""
import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="dataset")
    parser.add_argument("--model", default="yolo11n-cls.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="pcb_cls")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
