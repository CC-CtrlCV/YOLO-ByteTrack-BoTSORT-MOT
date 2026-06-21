# YOLO-ByteTrack-BoTSORT-MOT

基于 Ultralytics YOLO / RT-DETR 与 ByteTrack / BoT-SORT 的无人机视频多目标跟踪项目。项目面向 VisDrone-MOT 场景，提供从数据转换、检测器训练、跟踪推理、MOT 格式结果导出、指标评估到 PyQt5 图形界面运行的一套完整流程。

## 项目特点

- 支持 YOLO11、YOLO26、RT-DETR 等检测器。
- 支持 ByteTrack 和 BoT-SORT 两种 tracking-by-detection 跟踪器。
- 支持 VisDrone-MOT 原始标注转换为 YOLO 检测训练格式。
- 支持视频文件、图片序列文件夹、批量序列文件夹作为输入。
- 支持导出 MOTChallenge 格式跟踪结果。
- 支持使用 motmetrics 计算 MOTA、MOTP、IDF1、ID Switch、FP、FN 等指标。
- 提供 PyQt5 前端页面，方便非命令行用户选择模型、输入源、跟踪器和参数。

## 技术路线

```text
VisDrone-MOT 数据
    -> convert_visdrone_mot_to_yolo.py 转换为 YOLO 检测格式
    -> 训练 YOLO 或 RT-DETR 检测器
    -> 对视频/连续帧逐帧检测
    -> ByteTrack 或 BoT-SORT 进行跨帧目标关联
    -> 输出 bbox、class、confidence、track_id
    -> 保存 MOTChallenge txt
    -> evaluate_mot.py 计算跟踪指标
```

## 快速开始

### 0. 权重说明

仓库默认不提交 `.pt` 权重文件。请自行下载或训练后放到项目根目录或 `runs/` 目录，例如：

```text
yolo26n.pt
yolo11n.pt
runs/detect/train/weights/best.pt
```

如果你把训练好的权重放在 GitHub Release、网盘或 Hugging Face，可以在这里补充下载链接。

### 1. 创建环境

```powershell
conda create -n yolo-mot python=3.10 -y
conda activate yolo-mot
pip install -r requirements.txt
pip install -e .
```

如果需要 GPU，请先根据 CUDA 版本安装对应的 PyTorch。

### 2. 准备 VisDrone-MOT 数据

推荐把原始数据放在项目外或项目内的 `datasets/` 目录，例如：

```text
datasets/
  VisDrone2019-MOT-train/
    sequences/
    annotations/
  VisDrone2019-MOT-val/
    sequences/
    annotations/
```

转换为 YOLO 检测格式：

```powershell
python convert_visdrone_mot_to_yolo.py `
  --mot-train datasets\VisDrone2019-MOT-train `
  --mot-val datasets\VisDrone2019-MOT-val `
  --out datasets\VisDrone-MOT-YOLO
```

### 3. 训练 YOLO 检测器

```powershell
python yolov11_train.py
```

或直接使用 Ultralytics CLI：

```powershell
yolo detect train `
  model=ultralytics/cfg/models/26/yolo26.yaml `
  data=datasets/VisDrone-MOT-YOLO/VisDrone-MOT.yaml `
  epochs=100 `
  imgsz=640 `
  batch=8 `
  device=0
```

### 4. 运行 YOLO + ByteTrack 跟踪

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot
```

切换 BoT-SORT：

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\botsort.yaml `
  --save-mot `
  --mot-out runs\track_visdrone\mot_results_botsort
```

### 5. 评估跟踪指标

```powershell
python evaluate_mot.py `
  --gt-dir datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\track_visdrone\mot_results
```

### 6. 启动 PyQt5 前端

```powershell
python frontend\pyqt5_app.py
```

在页面中依次选择模型权重、输入视频或图片序列、跟踪器配置和输出目录，然后点击运行。

## 文档入口

- [项目技术与算法说明](docs/PROJECT_OVERVIEW.md)
- [环境配置与操作说明](docs/USER_GUIDE.md)
- [目录和代码文件说明](docs/PROJECT_STRUCTURE.md)
- [PyQt5 前端使用说明](docs/PYQT5_GUI.md)
- [项目面试问答参考](docs/INTERVIEW_QA.md)
- [算法工程师面试专项问答](docs/ALGORITHM_INTERVIEW_QA.md)
- [GitHub 上传前本地运行操作说明书](docs/RUN_BEFORE_GITHUB.md)
- [GitHub 发布说明](docs/GITHUB_RELEASE_GUIDE.md)
- [RT-DETR 跟踪说明](RTDETR_TRACKING_GUIDE.md)
- [博客说明稿](CSDN_BLOG.md)
- [贡献指南](CONTRIBUTING.md)

## 核心文件

| 文件 | 作用 |
|---|---|
| `convert_visdrone_mot_to_yolo.py` | 将 VisDrone-MOT 原始数据转换为 YOLO 检测训练格式 |
| `yolov11_train.py` | YOLO 检测训练示例 |
| `yolov11_val.py` | YOLO 检测验证示例 |
| `yolov11_predict.py` | YOLO 检测推理示例 |
| `track_demo.py` | YOLO + ByteTrack/BoT-SORT 跟踪推理 |
| `track_demo_mot.py` | YOLO 跟踪推理并导出 MOT 格式结果 |
| `evaluate_mot.py` | 使用 motmetrics 评估 MOT 指标 |
| `rtdetr_train.py` | RT-DETR 检测训练入口 |
| `rtdetr_track_demo_mot.py` | RT-DETR + ByteTrack/BoT-SORT 跟踪入口 |
| `frontend/pyqt5_app.py` | PyQt5 图形化运行界面 |

## 开源说明

本项目基于 Ultralytics 开源代码构建，保留原项目 AGPL-3.0 许可证。发布到 GitHub 时请保留 `LICENSE`、原始版权声明和上游项目信息。

## 适用场景

- 无人机航拍视频目标跟踪。
- VisDrone-MOT 数据集复现实验。
- YOLO / RT-DETR 检测器与 ByteTrack / BoT-SORT 跟踪器对比。
- 多目标跟踪算法学习、课程设计、毕业设计和工程原型。
