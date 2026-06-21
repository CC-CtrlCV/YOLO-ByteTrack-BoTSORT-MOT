import argparse
from pathlib import Path

import motmetrics as mm
import numpy as np


VALID_VISDRONE_CLASSES = set(range(1, 11))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MOTChallenge-format results on VisDrone-MOT.")
    parser.add_argument(
        "--gt-dir",
        required=True,
        help="Path to VisDrone-MOT annotations directory, for example VisDrone2019-MOT-val/annotations.",
    )
    parser.add_argument(
        "--pred-dir",
        default="runs/track_visdrone/mot_results",
        help="Path to predicted MOT txt directory.",
    )
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="IoU threshold for matching.")
    parser.add_argument(
        "--classes",
        default="1,2,3,4,5,6,7,8,9,10",
        help="Comma-separated VisDrone class ids to evaluate.",
    )
    return parser.parse_args()


def parse_classes(classes_text):
    classes = {int(x.strip()) for x in classes_text.split(",") if x.strip()}
    invalid = classes - VALID_VISDRONE_CLASSES
    if invalid:
        raise ValueError(f"Unsupported VisDrone class ids: {sorted(invalid)}")
    return classes


def xywh_to_xyxy(box):
    x, y, w, h = box
    return np.array([x, y, x + w, y + h], dtype=float)


def iou_matrix(gt_boxes, pred_boxes):
    if not gt_boxes or not pred_boxes:
        return np.empty((len(gt_boxes), len(pred_boxes)))

    gt = np.array([xywh_to_xyxy(b) for b in gt_boxes], dtype=float)
    pred = np.array([xywh_to_xyxy(b) for b in pred_boxes], dtype=float)

    gt_area = np.maximum(0, gt[:, 2] - gt[:, 0]) * np.maximum(0, gt[:, 3] - gt[:, 1])
    pred_area = np.maximum(0, pred[:, 2] - pred[:, 0]) * np.maximum(0, pred[:, 3] - pred[:, 1])

    lt = np.maximum(gt[:, None, :2], pred[None, :, :2])
    rb = np.minimum(gt[:, None, 2:], pred[None, :, 2:])
    wh = np.maximum(0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = gt_area[:, None] + pred_area[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def load_mot_file(path, classes, is_gt):
    frames = {}
    if not path.exists():
        return frames

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue

            frame_id = int(float(parts[0]))
            object_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            score = float(parts[6])
            class_id = int(float(parts[7]))

            if class_id not in classes or w <= 0 or h <= 0:
                continue
            if is_gt and score <= 0:
                continue

            frames.setdefault(frame_id, []).append((object_id, [x, y, w, h]))

    return frames


def evaluate_sequence(gt_path, pred_path, classes, iou_thresh):
    gt_frames = load_mot_file(gt_path, classes, is_gt=True)
    pred_frames = load_mot_file(pred_path, classes, is_gt=False)
    frame_ids = sorted(set(gt_frames) | set(pred_frames))
    acc = mm.MOTAccumulator(auto_id=True)

    for frame_id in frame_ids:
        gt_items = gt_frames.get(frame_id, [])
        pred_items = pred_frames.get(frame_id, [])
        gt_ids = [item[0] for item in gt_items]
        pred_ids = [item[0] for item in pred_items]
        gt_boxes = [item[1] for item in gt_items]
        pred_boxes = [item[1] for item in pred_items]

        ious = iou_matrix(gt_boxes, pred_boxes)
        distances = 1 - ious
        distances[ious < iou_thresh] = np.nan
        acc.update(gt_ids, pred_ids, distances)

    return acc


def main():
    args = parse_args()
    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    classes = parse_classes(args.classes)

    if not gt_dir.exists():
        raise FileNotFoundError(f"GT directory does not exist: {gt_dir}")
    if not pred_dir.exists():
        raise FileNotFoundError(f"Prediction directory does not exist: {pred_dir}")

    pred_files = sorted(pred_dir.glob("*.txt"))
    if not pred_files:
        raise FileNotFoundError(f"No prediction txt files found in {pred_dir}")

    accs = []
    names = []
    missing_gt = []
    for pred_path in pred_files:
        gt_path = gt_dir / pred_path.name
        if not gt_path.exists():
            missing_gt.append(pred_path.name)
            continue
        accs.append(evaluate_sequence(gt_path, pred_path, classes, args.iou_thresh))
        names.append(pred_path.stem)

    if not accs:
        raise FileNotFoundError(f"No matching prediction/GT pairs found. Missing GT: {missing_gt[:5]}")

    metrics = [
        "num_frames",
        "mota",
        "motp",
        "idf1",
        "idp",
        "idr",
        "mostly_tracked",
        "mostly_lost",
        "num_false_positives",
        "num_misses",
        "num_switches",
        "num_fragmentations",
    ]
    mh = mm.metrics.create()
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    print(mm.io.render_summary(summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))

    if missing_gt:
        print(f"\nSkipped {len(missing_gt)} predictions without matching GT, for example: {missing_gt[:5]}")


if __name__ == "__main__":
    main()
