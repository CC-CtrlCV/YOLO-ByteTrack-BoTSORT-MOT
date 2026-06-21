# PyQt5 前端使用说明

本项目提供 `frontend/pyqt5_app.py` 作为图形化运行界面。它用于帮助使用者不用手写命令，也能运行 YOLO / RT-DETR + ByteTrack / BoT-SORT 跟踪流程。

## 1. 前端作用

PyQt5 前端负责：

- 选择检测器类型：YOLO 或 RT-DETR。
- 选择模型权重文件。
- 选择输入源：视频、图片序列文件夹或 sequences 总目录。
- 导入视频到项目的 `uploads/videos/`。
- 导入图片到项目的 `uploads/images/`。
- 选择跟踪器配置：ByteTrack 或 BoT-SORT。
- 设置 `conf`、`iou`、`imgsz`、`device` 等参数。
- 设置是否实时显示 OpenCV 推理窗口。
- 在页面右侧预览带检测框和跟踪 ID 的结果图片或视频。
- 选择输出目录和运行名称。
- 控制是否保存 MOTChallenge 格式 txt。
- 自动拼接命令并运行。
- 在界面中显示实时日志。

前端不改变算法逻辑，实际运行的仍然是：

- `track_demo_mot.py`
- `rtdetr_track_demo_mot.py`

## 2. 安装依赖

```powershell
pip install PyQt5
```

如果已经执行过：

```powershell
pip install -r requirements.txt
```

则不需要单独安装。

## 3. 启动方式

在项目根目录运行：

```powershell
python frontend\pyqt5_app.py
```

Linux 或 macOS：

```bash
python frontend/pyqt5_app.py
```

## 4. 页面区域说明

### 4.1 检测器类型

可选：

- `YOLO`: 调用 `track_demo_mot.py`。
- `RT-DETR`: 调用 `rtdetr_track_demo_mot.py`。

如果使用普通 YOLO 权重，例如 `best.pt`、`yolo11n.pt`、`yolo26n.pt`，选择 YOLO。

如果使用 RT-DETR 训练出的权重，选择 RT-DETR。

### 4.2 权重文件

填写或选择 `.pt` 权重文件，例如：

```text
runs/detect/train/weights/best.pt
yolo26n.pt
runs/rtdetr_train/visdrone_mot/weights/best.pt
```

### 4.3 输入源

可以选择：

1. 视频文件，例如：

```text
test.mp4
D:/data/uav.mp4
```

页面提供两种视频选择方式：

- `选择视频`：直接使用原始视频路径。
- `导入视频`：复制视频到项目目录 `uploads/videos/`，然后自动把导入后的视频路径填入输入源。
- `导入图片`：复制图片到项目目录 `uploads/images/`，然后自动把导入后的图片路径填入输入源。

`uploads/` 目录不会上传到 GitHub，适合本地临时测试。

2. 单个 VisDrone 图片序列文件夹，例如：

```text
datasets/VisDrone2019-MOT-val/sequences/uav0000086_00000_v
```

3. sequences 总文件夹，例如：

```text
datasets/VisDrone2019-MOT-val/sequences
```

如果选择的是 sequences 总文件夹，需要勾选“批量处理所有序列”。

### 4.4 跟踪器配置

ByteTrack：

```text
ultralytics/cfg/trackers/bytetrack.yaml
```

BoT-SORT：

```text
ultralytics/cfg/trackers/botsort.yaml
```

### 4.5 输出设置

`project` 是可视化结果保存目录，例如：

```text
runs/track_visdrone
```

`name` 是本次运行名称，例如：

```text
bytetrack
botsort
rtdetr_bytetrack
```

`mot-out` 是 MOT txt 保存目录，例如：

```text
runs/track_visdrone/mot_results
```

## 5. 参数说明

| 参数 | 页面字段 | 说明 |
|---|---|---|
| `--conf` | 置信度阈值 | 检测框最低置信度 |
| `--iou` | IoU 阈值 | NMS IoU 阈值 |
| `--imgsz` | 图像尺寸 | 推理输入尺寸 |
| `--device` | 设备 | `0` 表示 GPU，`cpu` 表示 CPU |
| `--show` | 实时显示窗口 | 勾选后弹出 OpenCV 窗口显示检测和跟踪结果 |
| `--save-mot` | 保存 MOT txt | 是否导出 MOTChallenge 格式 |
| `--save-txt` | 保存 YOLO txt | 是否保存 Ultralytics 原始 txt |
| `--all-sequences` | 批量处理所有序列 | source 是 sequences 总目录时使用 |

## 6. 如何看结果

新版 PyQt5 页面右侧有 `结果预览` 区域：

- 运行图片或图片序列时，会自动显示输出目录中最新的带框结果图。
- 运行视频时，任务结束后如果保存了结果视频，会在页面中循环播放。
- 如果没有生成视频，但生成了结果帧图片，会显示最新的结果图片。
- 点击 `刷新结果预览` 可以手动重新查找结果文件。
- 点击 `打开结果目录` 可以打开 Ultralytics 保存结果的文件夹。

### 6.1 可视化结果

默认保存到：

```text
runs/track_visdrone/<name>/
```

例如：

```text
runs/track_visdrone/bytetrack/
```

如果输入是视频，通常会保存带检测框和 ID 的视频或帧结果。

### 6.2 MOT txt

默认保存到：

```text
runs/track_visdrone/mot_results/
```

文件名通常与输入视频或序列名一致，例如：

```text
uav0000086_00000_v.txt
```

### 6.3 日志

界面下方日志区域会显示：

- 实际运行的命令。
- Ultralytics 推理输出。
- 保存路径。
- 报错信息。

如果运行失败，优先看日志最后几行。

## 7. 常见问题

### 7.1 点击运行后提示找不到权重

检查权重路径是否存在。可以点击“浏览”重新选择 `.pt` 文件。

### 7.2 提示找不到输入源

检查输入视频或文件夹路径是否存在。路径中有中文或空格时，一般也能运行；如果异常，建议换成纯英文路径。

如果使用“导入视频”，检查 `uploads/videos/` 下是否已经复制出视频文件。
如果使用“导入图片”，检查 `uploads/images/` 下是否已经复制出图片文件。

### 7.3 页面中没有显示结果

检查：

- 任务是否已经运行完成或正在生成输出。
- `project` 和 `name` 是否对应实际输出目录。
- 输出目录中是否存在 `.jpg`、`.png`、`.mp4`、`.avi` 等结果文件。
- 如果只保存了 MOT txt，没有保存可视化图像或视频，页面不会有可视化内容可显示。

### 7.4 没有生成 MOT txt

检查是否勾选“保存 MOT txt”。

### 7.5 批量处理失败

只有当输入源是 `sequences/` 总目录时才勾选“批量处理所有序列”。如果输入源已经是单个序列文件夹，不要勾选。

### 7.6 显存不足

可以尝试：

- 把 `imgsz` 从 `640` 改成 `512`。
- 使用更小模型。
- 把 `device` 改成 `cpu` 做小规模测试。

## 8. 命令预览

界面会自动生成类似命令：

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --conf 0.25 `
  --iou 0.5 `
  --imgsz 640 `
  --device 0 `
  --project runs\track_visdrone `
  --name bytetrack `
  --save-mot `
  --mot-out runs\track_visdrone\mot_results
```

如果运行 RT-DETR，则会调用：

```powershell
python rtdetr_track_demo_mot.py ...
```
