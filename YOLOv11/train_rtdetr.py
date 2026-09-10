import argparse
import warnings

warnings.filterwarnings("ignore")

from ultralytics import RTDETR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train RT-DETR (Ultralytics) on a custom dataset (YOLO format dataset yaml)."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="ultralytics/cfg/datasets/COCO-ANT-UAV.yaml",
        help="Dataset YAML path, e.g. coco8.yaml or your custom xxx.yaml",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ultralytics/cfg/models/rt-detr/rtdetr-l.yaml",
        help="RT-DETR model: .yaml (from scratch) or .pt (pretrained), e.g. rtdetr-l.pt",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="Optional: load weights on top of a YAML model (e.g. runs/train/exp/weights/last.pt)",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="0", help="0, 0,1,2,3 or cpu")
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Cache images for faster training (uses RAM/disk).",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="SGD",
        help="Optimizer: SGD, Adam, AdamW, auto ...",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last checkpoint (requires correct runs directory).",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable AMP mixed precision (RT-DETR sometimes NaN; use carefully).",
    )
    parser.add_argument("--project", type=str, default="runs/train")
    parser.add_argument("--name", type=str, default="rtdetr_exp")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    model = RTDETR(args.model)
    if args.weights:
        model.load(args.weights)

    model.train(
        data=args.data,
        task="detect",
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        cache=args.cache,
        optimizer=args.optimizer,
        resume=args.resume,
        amp=args.amp,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
