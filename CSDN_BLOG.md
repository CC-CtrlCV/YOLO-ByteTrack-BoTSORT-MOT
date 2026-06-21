# 从零跑通 YOLO + ByteTrack 多目标跟踪：基于 VisDrone-MOT 的无人机视频目标追踪实战

## 前言

最近做了一个基于 **YOLO + ByteTrack / BoT-SORT** 的无人机视频多目标跟踪项目。刚开始我也有几个很典型的问题：

- YOLO 明明是目标检测模型，为什么也能做目标追踪？
- 目标追踪训练时到底用图片还是视频？
- VisDrone-DET 和 VisDrone-MOT 有什么区别？
- ByteTrack 到底做了什么？
- 推理时需不需要标签？
- MOTA、IDF1、ID Switch 这些指标又是什么意思？

这篇文章就从小白视角出发，完整讲一遍 **tracking-by-detection** 多目标跟踪流程，并基于 VisDrone-MOT 数据集跑通：

```text
数据集处理 -> YOLO 检测模型训练 -> ByteTrack/BoT-SORT 跟踪推理 -> MOT 格式结果保存 -> 跟踪指标评估
```

项目地址：

```text
GitHub：https://github.com/你的用户名/YOLO-ByteTrack-BoTSORT-MOT
```

这里把 `你的用户名` 换成自己的 GitHub 用户名即可。

## 一、目标检测和目标追踪有什么区别？

很多人刚开始会把目标检测和目标追踪混在一起，其实它们关注的问题不一样。

目标检测解决的是：

```text
这一张图片里有什么目标？
目标在哪里？
目标是什么类别？
```

例如 YOLO 对一帧图像输出：

```text
car: x1, y1, x2, y2, confidence
person: x1, y1, x2, y2, confidence
```

目标追踪解决的是：

```text
视频中同一个目标在不同帧里是不是同一个？
这个目标的 ID 能不能一直保持稳定？
```

例如：

```text
第 1 帧：car id=3
第 2 帧：car id=3
第 3 帧：car id=3
```

如果同一辆车在第 4 帧突然变成了：

```text
car id=9
```

那就发生了 ID Switch，也就是 ID 切换。

一句话总结：

```text
目标检测：只看单帧
目标追踪：看连续帧，并维护目标 ID
```

## 二、YOLO 和 ByteTrack 分别做什么？

YOLO 本身是检测模型，不是天然的目标追踪模型。

但是在工程中，经常使用：

```text
YOLO + ByteTrack
```

这种方式叫：

```text
tracking-by-detection
```

也就是：

```text
先检测，再关联
```

具体分工如下：

```text
YOLO：
负责每一帧检测目标，输出 bbox、class、confidence

ByteTrack：
负责把不同帧中的检测框关联起来，给同一个目标分配稳定 track_id
```

整体流程：

```text
视频帧 1 -> YOLO 检测 -> ByteTrack 初始化 ID
视频帧 2 -> YOLO 检测 -> ByteTrack 和上一帧目标匹配
视频帧 3 -> YOLO 检测 -> ByteTrack 继续维护 ID
```

最终输出：

```text
bbox + class + confidence + track_id
```

也就是说，YOLO 负责“看见目标”，ByteTrack 负责“认出这是不是同一个目标”。

## 三、训练目标追踪时，到底用图片还是视频？

这个问题很容易困惑。

对于 **YOLO + ByteTrack** 这种 tracking-by-detection 方法：

```text
训练阶段：训练 YOLO 检测模型
推理阶段：YOLO 检测 + ByteTrack 跟踪
```

ByteTrack 通常不需要训练，它是一个基于检测结果的数据关联算法。

所以训练 YOLO 时用的是：

```text
图片/视频抽帧图片 + 检测标签
```

YOLO 标签格式是：

```text
class x_center y_center width height
```

而真正的 MOT 跟踪数据集标签一般是：

```text
frame_id, object_id, x, y, w, h, score, class_id, truncation, occlusion
```

其中：

- `frame_id` 表示第几帧
- `object_id` 表示同一个目标在不同帧中的真实 ID
- `x, y, w, h` 是目标框
- `class_id` 是类别

训练 YOLO 检测器时，不需要 `object_id`，只需要 `bbox + class`。

但是评估目标追踪效果时，必须用 `object_id`，因为要判断预测 ID 是否和真实 ID 对得上。

可以这样理解：

```text
YOLO 训练：用 bbox + class
ByteTrack 推理：不需要标签
MOT 评估：需要 frame_id + object_id
```

## 四、为什么选择 VisDrone-MOT？

VisDrone 是无人机视角数据集，目标通常比较小，场景也更接近真实低空视频监控。

常见数据集任务包括：

```text
VisDrone-DET：图片目标检测
VisDrone-MOT：视频多目标跟踪
```

如果只是训练 YOLO 检测器，DET 和 MOT 都可以用。

但如果最终目标是多目标追踪，MOT 更合适，因为它有：

```text
连续帧图片
目标框 bbox
类别 class
跨帧目标 ID object_id
```

也就是说，VisDrone-MOT 既可以转成 YOLO 格式训练检测器，也可以保留原始标注用于跟踪评估。

## 五、VisDrone-MOT 数据结构

VisDrone-MOT 下载后一般是这样的结构：

```text
VisDrone2019-MOT-train/
├── sequences/
│   ├── uav0000013_00000_v/
│   │   ├── 0000001.jpg
│   │   ├── 0000002.jpg
│   │   ├── 0000003.jpg
│   │   └── ...
│   └── ...
└── annotations/
    ├── uav0000013_00000_v.txt
    └── ...

VisDrone2019-MOT-val/
├── sequences/
└── annotations/
```

其中：

```text
sequences：连续帧图片，相当于视频
annotations：每个序列对应一个标注文件
```

标注文件每一行格式：

```text
frame_id, target_id, bbox_left, bbox_top, bbox_width, bbox_height, score, class_id, truncation, occlusion
```

例如：

```text
1,3,542,238,41,36,1,4,0,0
```

表示：

```text
第 1 帧
目标 ID = 3
左上角 x = 542
左上角 y = 238
宽 = 41
高 = 36
类别 = 4
```

VisDrone 常见类别：

```text
0 ignored region
1 pedestrian
2 people
3 bicycle
4 car
5 van
6 truck
7 tricycle
8 awning-tricycle
9 bus
10 motor
11 others
```

训练 YOLO 时通常去掉：

```text
0 ignored region
11 others
```

保留 `1-10`，并映射成 YOLO 的 `0-9`。

## 六、项目整体流程

本项目完整流程如下：

```text
VisDrone-MOT 数据集
    ↓
MOT 标注转 YOLO 检测格式
    ↓
训练 YOLO 检测模型
    ↓
输入视频或连续帧序列
    ↓
YOLO 逐帧检测目标
    ↓
ByteTrack / BoT-SORT 跨帧关联
    ↓
输出带 track_id 的视频和 MOT txt
    ↓
使用 motmetrics 计算跟踪指标
```

## 七、环境安装

建议使用 Conda：

```bash
conda create -n yolo11 python=3.10 -y
conda activate yolo11
```

安装项目：

```bash
pip install -e .
pip install opencv-python motmetrics
```

如果需要 GPU，需要根据自己的 CUDA 版本安装对应 PyTorch。

## 八、MOT 标注转换为 YOLO 格式

因为 YOLO 不能直接使用 VisDrone-MOT 原始标签，所以需要先转换。

原始 MOT 标签：

```text
frame_id, object_id, x, y, w, h, score, class_id, truncation, occlusion
```

YOLO 标签：

```text
class x_center y_center width height
```

坐标需要归一化到 `0-1`：

```text
x_center = (x + w / 2) / image_width
y_center = (y + h / 2) / image_height
width = w / image_width
height = h / image_height
```

运行转换：

```powershell
python convert_visdrone_mot_to_yolo.py `
  --mot-train D:\XM\MBZZ\datasets\VisDrone2019-MOT-train `
  --mot-val D:\XM\MBZZ\datasets\VisDrone2019-MOT-val `
  --out D:\XM\MBZZ\datasets\VisDrone-MOT-YOLO
```

转换后的结构：

```text
VisDrone-MOT-YOLO/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── VisDrone-MOT.yaml
```

其中 `VisDrone-MOT.yaml` 会作为 YOLO 训练的数据配置文件。

## 九、训练 YOLO 检测模型

训练命令：

```powershell
yolo detect train `
  model=yolo11n.pt `
  data=D:\XM\MBZZ\datasets\VisDrone-MOT-YOLO\VisDrone-MOT.yaml `
  epochs=100 `
  imgsz=640 `
  batch=8
```

训练完成后会得到：

```text
runs/detect/train/weights/best.pt
```

这个 `best.pt` 就是后续做目标跟踪时使用的检测模型。

注意：

```text
这里训练的是 YOLO 检测器，不是训练 ByteTrack。
```

## 十、使用 ByteTrack 做目标追踪

### 1. 跑视频文件

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source D:\XM\MBZZ\test.mp4 `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot
```

### 2. 跑 VisDrone-MOT 图片序列

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot
```

这里的 `sequences/uavxxx` 虽然是一堆 `.jpg`，但它们本质上就是一个视频序列。

推理阶段不需要标签，只需要：

```text
best.pt
输入视频/连续帧
tracker 配置文件
```

### 3. 输出结果

可视化结果一般保存在：

```text
runs/track_visdrone/bytetrack/
```

MOT 格式结果保存在：

```text
runs/track_visdrone/mot_results/
```

MOT 输出格式：

```text
frame_id, track_id, x, y, w, h, score, class_id, -1, -1
```

## 十一、ByteTrack 和 BoT-SORT 对比

ByteTrack：

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot `
  --mot-out runs\track_visdrone\mot_results_bytetrack
```

BoT-SORT：

```powershell
python track_demo_mot.py `
  --weights runs\detect\train\weights\best.pt `
  --source D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\botsort.yaml `
  --save-mot `
  --mot-out runs\track_visdrone\mot_results_botsort
```

这样就可以比较两个跟踪器在同一个序列上的表现。

## 十二、跟踪指标评估

推理阶段不需要标签，但评估阶段必须使用真实标注。

运行评估：

```powershell
python evaluate_mot.py `
  --gt-dir D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\track_visdrone\mot_results
```

如果只想评估车辆相关类别：

```powershell
python evaluate_mot.py `
  --gt-dir D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\track_visdrone\mot_results `
  --classes 4,5,6,9
```

常见输出：

```text
num_frames  MOTA  MOTP  IDF1   IDP   IDR MT ML   FP   FN IDs   FM
uavxxxx        464 77.3% 0.214 72.5% 75.7% 69.6% 51  7 1561 3430 252  461
OVERALL        464 77.3% 0.214 72.5% 75.7% 69.6% 51  7 1561 3430 252  461
```

## 十三、指标怎么理解？

### MOTA

综合跟踪准确率，考虑：

```text
漏检 FN
误检 FP
ID 切换 IDs
```

MOTA 越高，整体跟踪效果越好。

### IDF1

衡量目标 ID 保持得好不好。

如果同一个目标在视频中一直保持同一个 ID，IDF1 就会更高。

### FP

False Positive，误检。

模型把不存在的目标检测出来了。

### FN

False Negative，漏检。

真实存在的目标没有检测出来。

在 YOLO + ByteTrack 里，FN 通常非常关键：

```text
YOLO 漏检多 -> ByteTrack 没有框可以关联 -> 跟踪效果变差
```

### IDs

ID Switch，ID 切换次数。

比如同一辆车前几帧是 `id=3`，后面变成 `id=8`，就会产生 ID Switch。

### FM

Fragmentation，轨迹断裂次数。

轨迹断裂越多，说明目标跟踪不够连续。

## 十四、调参经验

VisDrone 无人机视角有几个难点：

```text
小目标多
目标密集
遮挡明显
尺度变化大
运动速度快
```

可以优先调这些参数。

### 1. conf

推理时的检测置信度：

```powershell
--conf 0.25
```

如果漏检很多，可以降低：

```powershell
--conf 0.1
```

但 conf 太低可能会增加误检 FP。

### 2. track_buffer

ByteTrack 配置：

```text
ultralytics/cfg/trackers/bytetrack.yaml
```

`track_buffer` 表示目标丢失后保留轨迹的帧数。

增大它可以让遮挡后的目标更容易接回原 ID，但也可能带来错误关联。

### 3. track_high_thresh / track_low_thresh

ByteTrack 会利用高分框和低分框进行两阶段关联。

无人机小目标置信度往往不高，可以适当降低阈值，让更多小目标参与跟踪。

### 4. match_thresh

影响检测框和已有轨迹匹配的严格程度。

如果 ID 切换很多，可以尝试调整这个值。

## 十五、我踩过的坑

### 1. PowerShell 多行命令不是 `^`

Windows PowerShell 里换行符是反引号：

```powershell
`
```

不是 cmd 里的：

```text
^
```

### 2. 推理阶段不需要标签

推理只需要：

```text
best.pt
video / image sequence
tracker yaml
```

标签只在训练和评估时需要。

### 3. MOT 数据不能直接训练 YOLO

VisDrone-MOT 原始标签不是 YOLO 格式，需要先转换。

### 4. 类别顺序必须对齐

YOLO 类别 `0-9` 和 VisDrone 类别 `1-10` 要正确映射。

如果类别错位，评估结果会非常低。

### 5. 一个序列结果不能代表全部

不同无人机视频难度差异很大。

有的序列可能 MOTA 很高，有的序列因为目标小、遮挡多、镜头运动大，MOTA 会明显下降。

所以最好跑多个序列看整体结果。

## 十六、总结

通过这个项目，可以比较完整地理解多目标跟踪的工程流程：

```text
YOLO 负责检测
ByteTrack / BoT-SORT 负责跨帧关联
MOT 标签负责评估 ID 是否正确
MOTA / IDF1 / ID Switch 负责量化跟踪效果
```

这类方法在实际工程中很常见，因为它结构清晰、容易替换检测器，也方便进行参数调优和指标评估。

最后再次总结整个流程：

```text
VisDrone-MOT
    -> 转 YOLO 格式
    -> 训练 YOLO 检测模型
    -> 输入视频/连续帧
    -> YOLO 检测
    -> ByteTrack/BoT-SORT 跟踪
    -> 保存 MOT 结果
    -> 计算 MOTA、IDF1、ID Switch
```

项目地址：

```text
GitHub：https://github.com/你的用户名/YOLO-ByteTrack-BoTSORT-MOT
```

如果你也是刚开始学习目标追踪，可以先从 YOLO + ByteTrack 这条路线入手。它不会一上来就陷入复杂的端到端跟踪模型训练，但又能把目标追踪里最重要的检测、数据关联、ID 维护和指标评估都跑通一遍。
