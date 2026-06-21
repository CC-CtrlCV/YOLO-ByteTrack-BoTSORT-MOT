import argparse
from pathlib import Path

from ultralytics import RTDETR


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description="Run RT-DETR + ByteTrack/BoT-SORT tracking and save MOT txt.")
    parser.add_argument(
        "--weights",
        default="runs/rtdetr_train/visdrone_mot/weights/best.pt",
        help="Path to trained RT-DETR weights.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Video file, VisDrone-MOT sequence folder, or VisDrone-MOT sequences folder.",
    )
    parser.add_argument(
        "--tracker",
        default="ultralytics/cfg/trackers/bytetrack.yaml",
        help="Tracker config path, such as bytetrack.yaml or botsort.yaml.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Device, for example 0 or cpu.")
    parser.add_argument("--project", default="runs/rtdetr_track_visdrone", help="Output project directory.")
    parser.add_argument("--name", default="rtdetr_bytetrack", help="Output run name.")
    parser.add_argument("--show", action="store_true", help="Show tracking window while running.")
    parser.add_argument("--save-txt", action="store_true", help="Save Ultralytics txt results.")
    parser.add_argument("--save-mot", action="store_true", help="Save MOTChallenge-format tracking txt.")
    parser.add_argument(
        "--mot-out",
        default="runs/rtdetr_track_visdrone/mot_results",
        help="MOT txt output directory.",
    )
    parser.add_argument(
        "--class-offset",
        type=int,
        default=1,
        help="Add this value to RT-DETR class ids when saving MOT txt. Use 1 for VisDrone classes 1-10.",
    )
    parser.add_argument(
        "--all-sequences",
        action="store_true",
        help="Treat --source as a VisDrone-MOT sequences directory and run every subfolder.",
    )
    return parser.parse_args()


def is_image_sequence_dir(path):
    if not path.is_dir():
        return False
    return any(p.suffix.lower() in IMAGE_SUFFIXES for p in path.iterdir() if p.is_file())


def get_frame_id(result, fallback_frame_id):
    image_path = Path(result.path)
    if image_path.suffix.lower() in IMAGE_SUFFIXES:
        try:
            return int(image_path.stem)
        except ValueError:
            return fallback_frame_id
    return fallback_frame_id


def result_to_mot_lines(result, fallback_frame_id, class_offset):
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []

    frame_id = get_frame_id(result, fallback_frame_id)
    xywh = boxes.xywh.cpu().tolist()
    track_ids = boxes.id.int().cpu().tolist()
    confs = boxes.conf.cpu().tolist()
    classes = boxes.cls.int().cpu().tolist()

    lines = []
    for (x_center, y_center, width, height), track_id, conf, cls_id in zip(xywh, track_ids, confs, classes):
        x = x_center - width / 2
        y = y_center - height / 2
        class_id = cls_id + class_offset
        lines.append(
            f"{frame_id},{track_id},{x:.2f},{y:.2f},{width:.2f},{height:.2f},{conf:.6f},{class_id},-1,-1"
        )
    return lines


def run_tracking(model, args, source, run_name):
    source = Path(source)
    mot_lines = []

    results = model.track(
        source=str(source),
        tracker=args.tracker,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        persist=True,
        stream=True,
        save=True,
        save_txt=args.save_txt,
        show=args.show,
        project=args.project,
        name=run_name,
        exist_ok=True,
    )

    for frame_idx, result in enumerate(results, start=1):
        if args.save_mot:
            mot_lines.extend(result_to_mot_lines(result, frame_idx, args.class_offset))

    if args.save_mot:
        mot_out = Path(args.mot_out)
        mot_out.mkdir(parents=True, exist_ok=True)
        result_name = source.stem if source.is_file() else source.name
        mot_path = mot_out / f"{result_name}.txt"
        mot_path.write_text("\n".join(mot_lines), encoding="utf-8")
        print(f"Saved MOT results: {mot_path}")


def main():
    args = parse_args()
    source = Path(args.source)

    if not source.exists():
        raise FileNotFoundError(f"{source} does not exist")

    model = RTDETR(args.weights)

    if args.all_sequences:
        sequences = sorted(p for p in source.iterdir() if is_image_sequence_dir(p))
        if not sequences:
            raise FileNotFoundError(f"No image sequence folders found in {source}")

        for seq in sequences:
            print(f"Tracking sequence: {seq.name}")
            run_tracking(model, args, seq, seq.name)
        return

    run_tracking(model, args, source, args.name)


if __name__ == "__main__":
    main()
