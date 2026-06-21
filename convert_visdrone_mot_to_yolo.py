import argparse
import shutil
from collections import defaultdict
from pathlib import Path

import cv2


VISDRONE_NAMES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Convert VisDrone-MOT to YOLO detection format.")
    parser.add_argument("--mot-train", required=True, help="Path to VisDrone2019-MOT-train.")
    parser.add_argument("--mot-val", required=True, help="Path to VisDrone2019-MOT-val.")
    parser.add_argument("--out", required=True, help="Output dataset path.")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy images instead of creating hard links. Use this if hard links fail.",
    )
    return parser.parse_args()


def read_image_size(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    height, width = image.shape[:2]
    return width, height


def link_or_copy(src, dst, copy=False):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)


def load_annotations(annotation_path):
    frame_labels = defaultdict(list)
    if not annotation_path.exists():
        return frame_labels

    with annotation_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 10:
                continue

            frame_id = int(float(parts[0]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            score = float(parts[6])
            class_id = int(float(parts[7]))

            if score <= 0 or class_id not in VISDRONE_NAMES or w <= 1 or h <= 1:
                continue

            yolo_class = class_id - 1
            frame_labels[frame_id].append((yolo_class, x, y, w, h))

    return frame_labels


def convert_split(mot_root, out_root, split, copy=False):
    mot_root = Path(mot_root)
    sequences_dir = mot_root / "sequences"
    annotations_dir = mot_root / "annotations"
    if not sequences_dir.exists():
        raise FileNotFoundError(f"Missing sequences directory: {sequences_dir}")
    if not annotations_dir.exists():
        raise FileNotFoundError(f"Missing annotations directory: {annotations_dir}")

    out_images = out_root / "images" / split
    out_labels = out_root / "labels" / split
    sequence_dirs = sorted(p for p in sequences_dir.iterdir() if p.is_dir())

    total_images = 0
    total_boxes = 0
    for seq_dir in sequence_dirs:
        annotation_path = annotations_dir / f"{seq_dir.name}.txt"
        frame_labels = load_annotations(annotation_path)
        image_paths = sorted(seq_dir.glob("*.jpg"))

        for image_path in image_paths:
            frame_id = int(image_path.stem)
            out_name = f"{seq_dir.name}_{image_path.name}"
            out_image_path = out_images / out_name
            out_label_path = out_labels / f"{seq_dir.name}_{image_path.stem}.txt"

            link_or_copy(image_path, out_image_path, copy=copy)
            image_width, image_height = read_image_size(image_path)

            lines = []
            for class_id, x, y, w, h in frame_labels.get(frame_id, []):
                x1 = max(0.0, x)
                y1 = max(0.0, y)
                x2 = min(float(image_width), x + w)
                y2 = min(float(image_height), y + h)
                box_w = x2 - x1
                box_h = y2 - y1
                if box_w <= 1 or box_h <= 1:
                    continue

                x_center = (x1 + box_w / 2) / image_width
                y_center = (y1 + box_h / 2) / image_height
                norm_w = box_w / image_width
                norm_h = box_h / image_height
                lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

            out_label_path.parent.mkdir(parents=True, exist_ok=True)
            out_label_path.write_text("\n".join(lines), encoding="utf-8")
            total_images += 1
            total_boxes += len(lines)

    print(f"{split}: converted {total_images} images, {total_boxes} boxes")


def write_yaml(out_root):
    names = "\n".join(f"  {i - 1}: {name}" for i, name in VISDRONE_NAMES.items())
    yaml_text = f"""path: {out_root.as_posix()}
train: images/train
val: images/val

names:
{names}
"""
    yaml_path = out_root / "VisDrone-MOT.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"Wrote {yaml_path}")


def main():
    args = parse_args()
    out_root = Path(args.out)
    convert_split(args.mot_train, out_root, "train", copy=args.copy)
    convert_split(args.mot_val, out_root, "val", copy=args.copy)
    write_yaml(out_root)


if __name__ == "__main__":
    main()
