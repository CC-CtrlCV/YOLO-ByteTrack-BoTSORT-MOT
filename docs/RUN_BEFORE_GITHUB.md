# GitHub 上传前本地运行操作说明书


推荐按本文档顺序执行。第一次跑建议完整执行；如果只是快速检查，可以跳过正式训练，直接使用已有 `.pt` 权重跑跟踪和前端。

## 0. 进入项目目录

所有命令都在项目根目录执行：

```powershell
cd D:\XM\MBZZ\YOLO-ByteTrack-BoTSORT-MOT
```

确认当前目录下能看到这些文件：

```text
README.md
convert_visdrone_mot_to_yolo.py
track_demo_mot.py
evaluate_mot.py
rtdetr_train.py
rtdetr_track_demo_mot.py
frontend/pyqt5_app.py
```

## 1. 创建并激活环境

### 1.1 创建 Conda 环境

```powershell
conda create -n yolo-mot python=3.10 -y
conda activate yolo-mot
```

### 1.2 安装 PyTorch

如果使用 NVIDIA GPU，根据 CUDA 版本安装对应 PyTorch。示例：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

如果暂时只用 CPU 测试：

```powershell
pip install torch torchvision
```

### 1.3 安装项目依赖

```powershell
pip install -r requirements.txt
pip install -e .
```

这一步做什么：

- 安装 OpenCV、motmetrics、PyQt5 等依赖。
- 用可编辑方式安装本地 `ultralytics` 包。

成功标准：

```powershell
python -c "import ultralytics, cv2, motmetrics, PyQt5; print('env ok')"
```

输出：

```text
env ok
```

## 2. 检查 Python 文件语法

先做静态语法检查，不需要数据和权重：

```powershell
python -c "from pathlib import Path; files=['convert_visdrone_mot_to_yolo.py','track_demo_mot.py','evaluate_mot.py','rtdetr_train.py','rtdetr_track_demo_mot.py','frontend/pyqt5_app.py']; [compile(Path(f).read_text(encoding='utf-8'), f, 'exec') for f in files]; print('syntax ok')"
```

这一步做什么：

- 检查核心脚本有没有语法错误。
- 不会运行训练或推理。

成功标准：

```text
syntax ok
```

## 3. 准备数据

推荐把数据放到项目根目录下的 `datasets/`：

```text
datasets/
  VisDrone2019-MOT-train/
    sequences/
    annotations/
  VisDrone2019-MOT-val/
    sequences/
    annotations/
```

如果你的数据在其他位置，也可以不移动，后续命令改成你的实际路径。

检查数据目录：

```powershell
dir datasets\VisDrone2019-MOT-train
dir datasets\VisDrone2019-MOT-val
```

至少应看到：

```text
sequences
annotations
```

## 4. 转换 VisDrone-MOT 数据为 YOLO 格式

运行：

```powershell
python convert_visdrone_mot_to_yolo.py `
  --mot-train datasets\VisDrone2019-MOT-train `
  --mot-val datasets\VisDrone2019-MOT-val `
  --out datasets\VisDrone-MOT-YOLO
```

如果硬链接失败，改用复制：

```powershell
python convert_visdrone_mot_to_yolo.py `
  --mot-train datasets\VisDrone2019-MOT-train `
  --mot-val datasets\VisDrone2019-MOT-val `
  --out datasets\VisDrone-MOT-YOLO `
  --copy
```

这一步做什么：

- 读取 VisDrone-MOT 的 `annotations/*.txt`。
- 提取类别和 bbox。
- 把 VisDrone 类别 `1-10` 转成 YOLO 类别 `0-9`。
- 生成 YOLO 标签文件和数据集 yaml。

成功标准：

```text
datasets/VisDrone-MOT-YOLO/
  images/train/
  images/val/
  labels/train/
  labels/val/
  VisDrone-MOT.yaml
```

检查：

```powershell
dir datasets\VisDrone-MOT-YOLO
dir datasets\VisDrone-MOT-YOLO\labels\val | select -First 5
```

## 5. 快速训练检查

上传 GitHub 前不一定要完整训练 100 轮。建议先做 1 轮快速训练，确认训练流程能跑通。

### 5.1 推荐使用命令方式快速训练

```powershell
yolo detect train `
  model=ultralytics/cfg/models/26/yolo26.yaml `
  data=datasets/VisDrone-MOT-YOLO/VisDrone-MOT.yaml `
  pretrained=yolo26n.pt `
  epochs=1 `
  imgsz=640 `
  batch=4 `
  device=0 `
  workers=4 `
  name=github_check_yolo
```

如果没有 GPU：

```powershell
yolo detect train `
  model=ultralytics/cfg/models/26/yolo26.yaml `
  data=datasets/VisDrone-MOT-YOLO/VisDrone-MOT.yaml `
  pretrained=yolo26n.pt `
  epochs=1 `
  imgsz=640 `
  batch=2 `
  device=cpu `
  workers=2 `
  name=github_check_yolo_cpu
```

这一步做什么：

- 加载 YOLO26 模型结构和 `yolo26n.pt` 预训练权重。
- 用转换后的 VisDrone-MOT-YOLO 数据训练 1 轮。
- 验证训练入口、数据 yaml、依赖和 GPU/CPU 是否正常。

成功标准：

```text
runs/detect/github_check_yolo/weights/best.pt
runs/detect/github_check_yolo/weights/last.pt
```

### 5.2 如果你已有训练权重

如果已经有可用权重，可以跳过训练，直接把后续命令中的：

```text
runs\detect\github_check_yolo\weights\best.pt
```

替换成你的权重路径，例如：

```text
runs\detect\train\weights\best.pt
```

或：

```text
yolo26n.pt
```

## 6. 运行 YOLO + ByteTrack 跟踪

先选一个验证集序列，例如：

```text
datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v
```

如果你的验证集没有这个序列，进入 `sequences/` 目录任选一个文件夹。

运行：

```powershell
python track_demo_mot.py `
  --weights runs\detect\github_check_yolo\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --conf 0.25 `
  --iou 0.5 `
  --imgsz 640 `
  --device 0 `
  --project runs\track_visdrone `
  --name github_check_bytetrack `
  --save-mot `
  --mot-out runs\track_visdrone\mot_results
```

如果使用 CPU：

```powershell
python track_demo_mot.py `
  --weights runs\detect\github_check_yolo\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --device cpu `
  --save-mot
```

这一步做什么：

- 使用 YOLO 检测每一帧目标。
- 使用 ByteTrack 维护跨帧 ID。
- 保存可视化结果。
- 保存 MOTChallenge 格式 txt。

成功标准：

```text
runs/track_visdrone/github_check_bytetrack/
runs/track_visdrone/mot_results/uav0000086_00000_v.txt
```

如果你换了序列，txt 文件名也会对应变化。

## 7. 运行 YOLO + BoT-SORT 跟踪

```powershell
python track_demo_mot.py `
  --weights runs\detect\github_check_yolo\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\botsort.yaml `
  --conf 0.25 `
  --iou 0.5 `
  --imgsz 640 `
  --device 0 `
  --project runs\track_visdrone `
  --name github_check_botsort `
  --save-mot `
  --mot-out runs\track_visdrone\mot_results_botsort
```

这一步做什么：

- 使用同一个检测器。
- 把跟踪器从 ByteTrack 切换为 BoT-SORT。
- 用于验证两种跟踪器配置都能正常运行。

成功标准：

```text
runs/track_visdrone/github_check_botsort/
runs/track_visdrone/mot_results_botsort/uav0000086_00000_v.txt
```

## 8. 评估 MOT 指标

评估 ByteTrack：

```powershell
python evaluate_mot.py `
  --gt-dir datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\track_visdrone\mot_results `
  --iou-thresh 0.5
```

评估 BoT-SORT：

```powershell
python evaluate_mot.py `
  --gt-dir datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\track_visdrone\mot_results_botsort `
  --iou-thresh 0.5
```

这一步做什么：

- 读取预测 MOT txt。
- 读取 VisDrone-MOT 原始 GT。
- 按 IoU 匹配预测和真实框。
- 输出 MOTA、MOTP、IDF1、FP、FN、ID Switch 等指标。

成功标准：

终端能看到类似指标表：

```text
num_frames
MOTA
MOTP
IDF1
FP
FN
ID Switches
```

如果提示找不到匹配 GT：

- 检查预测 txt 文件名是否和 GT txt 文件名一致。
- 检查 `--gt-dir` 是否指向 `annotations` 目录。

## 9. 可选：批量跑所有验证序列

如果单序列已经跑通，可以批量处理所有验证序列：

```powershell
python track_demo_mot.py `
  --weights runs\detect\github_check_yolo\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot `
  --all-sequences `
  --mot-out runs\track_visdrone\mot_results_all
```

这一步做什么：

- 自动遍历 `sequences/` 下所有视频序列文件夹。
- 每个序列生成一个同名 MOT txt。

成功标准：

```powershell
dir runs\track_visdrone\mot_results_all
```

能看到多个 `.txt` 文件。

## 10. 可选：运行 RT-DETR 流程

如果你准备在 GitHub 项目里展示 RT-DETR，也建议跑一下。

### 10.1 快速训练 RT-DETR

RT-DETR 相对更吃显存，快速检查可以设置小 batch：

```powershell
python rtdetr_train.py `
  --model ultralytics/cfg/models/rt-detr/rtdetr-l.yaml `
  --data datasets\VisDrone-MOT-YOLO\VisDrone-MOT.yaml `
  --epochs 1 `
  --imgsz 640 `
  --batch 1 `
  --device 0 `
  --name github_check_rtdetr
```

成功标准：

```text
runs/rtdetr_train/github_check_rtdetr/weights/best.pt
```

### 10.2 RT-DETR + ByteTrack 跟踪

```powershell
python rtdetr_track_demo_mot.py `
  --weights runs\rtdetr_train\github_check_rtdetr\weights\best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot `
  --mot-out runs\rtdetr_track_visdrone\mot_results
```

成功标准：

```text
runs/rtdetr_track_visdrone/mot_results/uav0000086_00000_v.txt
```

如果显存不足，可以先跳过 RT-DETR，把 README 中 RT-DETR 写成可选功能。

## 11. 运行 PyQt5 前端

启动：

```powershell
python frontend\pyqt5_app.py
```

在页面中填写：


| 页面项       | 示例                                                         |
| ------------ | ------------------------------------------------------------ |
| 检测器       | YOLO                                                         |
| 权重文件     | `runs/detect/github_check_yolo/weights/best.pt`              |
| 输入源       | `datasets/VisDrone2019-MOT-val/sequences/uav0000086_00000_v` |
| 跟踪器       | ByteTrack                                                    |
| conf         | `0.25`                                                       |
| iou          | `0.5`                                                        |
| imgsz        | `640`                                                        |
| device       | `0` 或 `cpu`                                                 |
| 保存 MOT txt | 勾选                                                         |

点击“运行”。

这一步做什么：

- 验证 PyQt5 页面能打开。
- 验证页面能正确调用后端脚本。
- 验证日志输出正常。

成功标准：

- 页面不崩溃。
- 日志区域显示运行命令和推理输出。
- 输出目录中生成可视化结果和 MOT txt。

## 12. 检查文档入口

确认主要文档都存在：

```powershell
dir docs\PROJECT_OVERVIEW.md
dir docs\USER_GUIDE.md
dir docs\PROJECT_STRUCTURE.md
dir docs\PYQT5_GUI.md
dir docs\INTERVIEW_QA.md
dir docs\ALGORITHM_INTERVIEW_QA.md
dir docs\GITHUB_RELEASE_GUIDE.md
```

确认 README 中有文档入口：

```powershell
Select-String -Path README.md -Pattern "PROJECT_OVERVIEW|USER_GUIDE|PROJECT_STRUCTURE|PYQT5_GUI|GITHUB_RELEASE_GUIDE"
```


## 14. 推荐的完整验证顺序

第一次完整检查建议按这个顺序：

```text
1. 激活环境
2. 安装依赖
3. Python 语法检查
4. 转换 VisDrone-MOT 数据
5. YOLO 快速训练 1 轮
6. YOLO + ByteTrack 单序列跟踪
7. YOLO + BoT-SORT 单序列跟踪
8. evaluate_mot.py 评估指标
9. PyQt5 前端运行一次
10. 检查 README 和 docs
11. 检查 .gitignore 和 git status
12. 上传 GitHub
```

## 15. 最小快速验证流程

如果你已经有权重，只想确认项目能运行，执行：

```powershell
cd D:\XM\MBZZ\YOLO-ByteTrack-BoTSORT-MOT
conda activate yolo-mot
python -c "from pathlib import Path; files=['track_demo_mot.py','evaluate_mot.py','frontend/pyqt5_app.py']; [compile(Path(f).read_text(encoding='utf-8'), f, 'exec') for f in files]; print('syntax ok')"
python track_demo_mot.py `
  --weights your_best.pt `
  --source datasets\VisDrone2019-MOT-val\sequences\your_sequence `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot
python frontend\pyqt5_app.py
```

把 `your_best.pt` 和 `your_sequence` 改成你的实际路径。

## 16. 常见问题

### 16.1 找不到 `ultralytics`

执行：

```powershell
pip install -e .
```

### 16.2 找不到 `motmetrics`

执行：

```powershell
pip install motmetrics
```

### 16.3 找不到 `PyQt5`

执行：

```powershell
pip install PyQt5
```

### 16.4 CUDA 显存不足

尝试：

```text
batch 调小
imgsz 调小
device=cpu 做快速检查
使用更小模型
```

### 16.5 评估结果为空

检查：

- `pred-dir` 下是否有 `.txt`。
- 预测 txt 文件名是否和 GT 一致。
- `gt-dir` 是否指向 `annotations`。
- 类别 ID 是否正确，VisDrone 应为 `1-10`。
