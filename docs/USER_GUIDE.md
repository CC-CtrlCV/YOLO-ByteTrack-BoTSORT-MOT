# 环境配置与操作说明

本文档给出从零开始运行项目的完整步骤，包括环境配置、数据放置、参数修改、训练、跟踪、评估和图形界面运行。

## 1. 环境要求

推荐环境：

- Windows 10/11 或 Linux。
- Python 3.10。
- NVIDIA GPU + CUDA，推荐用于训练；CPU 也可以用于小规模推理测试。
- Conda 或 Miniconda。

## 2. 创建 Conda 环境

```powershell
conda create -n yolo-mot python=3.10 -y
conda activate yolo-mot
```

安装 PyTorch。请根据自己的 CUDA 版本选择命令。示例：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

如果只用 CPU：

```powershell
pip install torch torchvision
```

安装项目依赖：

```powershell
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` 会把当前项目以可编辑方式安装，方便 Python 正确导入本地 `ultralytics` 包。

## 3. 数据放在哪里

建议在项目根目录新建 `datasets/`：

```text
YOLO-ByteTrack-BoTSORT-MOT/
  datasets/
    VisDrone2019-MOT-train/
      sequences/
      annotations/
    VisDrone2019-MOT-val/
      sequences/
      annotations/
```

也可以放在其他磁盘，只要命令中的路径写对即可。

## 4. 转换 VisDrone-MOT 数据

运行：

```powershell
python convert_visdrone_mot_to_yolo.py `
  --mot-train datasets\VisDrone2019-MOT-train `
  --mot-val datasets\VisDrone2019-MOT-val `
  --out datasets\VisDrone-MOT-YOLO
```

如果硬链接失败，使用复制模式：

```powershell
python convert_visdrone_mot_to_yolo.py `
  --mot-train datasets\VisDrone2019-MOT-train `
  --mot-val datasets\VisDrone2019-MOT-val `
  --out datasets\VisDrone-MOT-YOLO `
  --copy
```

转换后结构：

```text
datasets/VisDrone-MOT-YOLO/
  images/
    train/
    val/
  labels/
    train/
    val/
  VisDrone-MOT.yaml
```

## 5. 修改数据配置

项目自带示例配置：

```text
data/VisDrone-MOT.yaml
```

如果使用自己转换出的数据，推荐直接使用转换脚本自动生成的：

```text
datasets/VisDrone-MOT-YOLO/VisDrone-MOT.yaml
```

内容示例：

```yaml
path: datasets/VisDrone-MOT-YOLO
train: images/train
val: images/val

names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
```

## 6. 训练 YOLO 检测器

### 6.1 使用脚本训练

打开 `yolov11_train.py`，重点修改：

```python
model = YOLO(r'ultralytics/cfg/models/26/yolo26.yaml')
model.load(r'yolo26n.pt')
data=r'data/VisDrone-MOT.yaml'
epochs=1
batch=8
imgsz=640
device=0
```

建议正式训练时把 `epochs=1` 改为 `100` 或更高：

```powershell
python yolov11_train.py
```

### 6.2 使用命令训练

```powershell
yolo detect train `
  model=ultralytics/cfg/models/26/yolo26.yaml `
  data=datasets/VisDrone-MOT-YOLO/VisDrone-MOT.yaml `
  pretrained=yolo26n.pt `
  epochs=100 `
  imgsz=640 `
  batch=8 `
  device=0 `
  workers=4
```

训练结果默认保存到：

```text
runs/detect/train/weights/best.pt
runs/detect/train/weights/last.pt
```

## 7. 验证和预测

验证：

```powershell
python yolov11_val.py
```

需要在 `yolov11_val.py` 中修改：

- `model`: 权重路径。
- `data`: 数据集 yaml。
- `split`: `val` 或 `test`。

单张图片或文件夹预测：

```powershell
python yolov11_predict.py
```

需要在 `yolov11_predict.py` 中修改：

- `model = YOLO(...)`
- `source = ...`

## 8. 运行 YOLO 跟踪

### 8.1 单个视频

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source test.mp4 `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --conf 0.25 `
  --iou 0.5 `
  --imgsz 640 `
  --device 0 `
  --save-mot
```

### 8.2 单个 VisDrone 图片序列

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot
```

### 8.3 批量运行所有验证序列

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot `
  --all-sequences
```

### 8.4 使用 BoT-SORT

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\botsort.yaml `
  --save-mot `
  --mot-out runs\track_visdrone\mot_results_botsort
```

## 9. 运行 RT-DETR

训练：

```powershell
python rtdetr_train.py `
  --model ultralytics/cfg/models/rt-detr/rtdetr-l.yaml `
  --data datasets/VisDrone-MOT-YOLO/VisDrone-MOT.yaml `
  --epochs 100 `
  --imgsz 640 `
  --batch 4 `
  --device 0
```

跟踪：

```powershell
python rtdetr_track_demo_mot.py `
  --weights runs\rtdetr_train\visdrone_mot\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot
```

## 10. 评估 MOT 指标

```powershell
python evaluate_mot.py `
  --gt-dir datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\track_visdrone\mot_results `
  --iou-thresh 0.5
```

只评估车辆相关类别，例如 car、van、truck、bus、motor：

```powershell
python evaluate_mot.py `
  --gt-dir datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\track_visdrone\mot_results `
  --classes 4,5,6,9,10
```

## 11. 常用参数说明

### 11.1 跟踪脚本参数

| 参数 | 说明 |
|---|---|
| `--weights` | 检测模型权重路径 |
| `--source` | 视频文件、图片序列文件夹或 sequences 总文件夹 |
| `--tracker` | 跟踪器配置，ByteTrack 或 BoT-SORT |
| `--conf` | 检测置信度阈值 |
| `--iou` | NMS IoU 阈值 |
| `--imgsz` | 输入图像尺寸 |
| `--device` | 推理设备，`0` 表示第 1 张 GPU，`cpu` 表示 CPU |
| `--project` | 可视化结果保存根目录 |
| `--name` | 本次运行名称 |
| `--save-txt` | 保存 Ultralytics 原始 txt |
| `--save-mot` | 保存 MOTChallenge 格式 txt |
| `--mot-out` | MOT txt 输出目录 |
| `--class-offset` | 类别 ID 偏移，VisDrone 默认用 `1` |
| `--all-sequences` | 批量处理 source 下所有序列文件夹 |

### 11.2 训练参数

| 参数 | 说明 |
|---|---|
| `model` | 模型 yaml 或权重 |
| `data` | 数据集 yaml |
| `epochs` | 训练轮数 |
| `batch` | 批大小，显存不足时调小 |
| `imgsz` | 训练输入尺寸 |
| `device` | 训练设备 |
| `workers` | 数据加载进程数 |
| `optimizer` | 优化器，例如 SGD、AdamW、auto |
| `amp` | 是否启用混合精度 |

## 12. PyQt5 图形界面

启动：

```powershell
python frontend\pyqt5_app.py
```

详细说明见：

```text
docs/PYQT5_GUI.md
```

## 13. GitHub 发布建议

发布前建议检查：

- 不上传大型数据集。
- 不上传训练产生的大量图片和日志。
- 权重文件如果过大，建议放到 GitHub Release、网盘或 Hugging Face。
- 保留 `LICENSE`。
- README 中写清楚数据集下载方式和权重获取方式。

推荐忽略：

```text
datasets/
runs/
*.pt
*.onnx
*.engine
*.mp4
*.avi
```
