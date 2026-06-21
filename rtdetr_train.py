import argparse

from ultralytics import RTDETR


def parse_args():
    parser = argparse.ArgumentParser(description="Train RT-DETR on a YOLO-format dataset.")
    parser.add_argument(
        "--model",
        default="ultralytics/cfg/models/rt-detr/rtdetr-l.yaml",
        help="RT-DETR model yaml or pretrained weights, for example rtdetr-l.pt.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Dataset yaml path, for example D:/XM/MBZZ/datasets/VisDrone-MOT-YOLO/VisDrone-MOT.yaml.",
    )
    parser.add_argument("--pretrained", default="", help="Optional pretrained weights to load before training.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=4, help="Batch size. RT-DETR is heavier than YOLO.")
    parser.add_argument("--device", default=0, help="Device, for example 0 or cpu.")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--project", default="runs/rtdetr_train", help="Output project directory.")
    parser.add_argument("--name", default="visdrone_mot", help="Run name.")
    return parser.parse_args()


def main():
    args = parse_args()
    model = RTDETR(args.model)

    if args.pretrained:
        model.load(args.pretrained)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
