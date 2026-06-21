import os
from pathlib import Path
from PIL import Image


def convert_visdrone_to_yolo(dataset_root):
    """
    完整的VisDrone到YOLO格式转换器
    自动读取每张图片的实际尺寸，确保坐标转换准确
    """
    # 处理训练集和验证集
    for split in [ 'val']:
        img_dir = Path(dataset_root) / f"VisDrone2019-DET-{split}" / "images"
        anno_dir = Path(dataset_root) / f"VisDrone2019-DET-{split}" / "annotations"
        label_dir = Path(dataset_root) / f"VisDrone2019-DET-{split}" / "labels"

        # 创建labels文件夹
        label_dir.mkdir(parents=True, exist_ok=True)

        print(f"正在转换 {split} 集...")

        # 遍历所有标注文件
        converted_count = 0
        for anno_file in anno_dir.glob("*.txt"):
            # 对应的图片文件
            img_file = img_dir / f"{anno_file.stem}.jpg"

            # 如果图片不存在，跳过
            if not img_file.exists():
                print(f"警告：图片不存在 {img_file}")
                continue

            # 读取图片实际尺寸
            with Image.open(img_file) as img:
                img_width, img_height = img.size

            # 转换标注
            yolo_file = label_dir / anno_file.name
            with open(anno_file, 'r') as f_in, open(yolo_file, 'w') as f_out:
                for line in f_in:
                    parts = line.strip().split(',')
                    if len(parts) < 6:
                        continue

                    # VisDrone格式: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
                    bbox_left = float(parts[0])
                    bbox_top = float(parts[1])
                    bbox_width = float(parts[2])
                    bbox_height = float(parts[3])
                    class_id = int(parts[5]) - 1  # VisDrone类别从1开始，YOLO从0开始

                    # 忽略类别0（ignored regions）和无效边界框
                    if class_id < 0 or bbox_width <= 0 or bbox_height <= 0:
                        continue

                    # 转换为YOLO归一化坐标
                    x_center = (bbox_left + bbox_width / 2) / img_width
                    y_center = (bbox_top + bbox_height / 2) / img_height
                    width = bbox_width / img_width
                    height = bbox_height / img_height

                    # 确保坐标在0-1范围内
                    x_center = max(0.0, min(1.0, x_center))
                    y_center = max(0.0, min(1.0, y_center))
                    width = max(0.0, min(1.0, width))
                    height = max(0.0, min(1.0, height))

                    f_out.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

            converted_count += 1

        print(f"{split} 集转换完成：共转换 {converted_count} 个文件")


if __name__ == '__main__':
    # 你的VisDrone数据集根目录
    dataset_root = "D:/XM/SJJ"
    convert_visdrone_to_yolo(dataset_root)
    print("\n所有转换完成！现在可以开始训练了")