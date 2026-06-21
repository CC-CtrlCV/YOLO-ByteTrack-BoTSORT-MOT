# RT-DETR + ByteTrack/BoT-SORT 目标追踪项目说明书

## 1. 项目概述

本说明书介绍如何在当前项目中使用 **RT-DETR + ByteTrack/BoT-SORT** 实现无人机视频多目标跟踪。

RT-DETR 是一种实时端到端目标检测模型，主要负责单帧目标检测；ByteTrack/BoT-SORT 是多目标跟踪器，主要负责跨帧目标关联与 `track_id` 维护。

因此，本项目中的 RT-DETR 目标追踪流程本质上仍然是：

```text
tracking-by-detection
```

即：

```text
先检测，再跟踪
```

整体流程：

```text
VisDrone-MOT 数据集
    -> MOT 标注转 YOLO 检测格式
    -> 训练 RT-DETR 检测模型
    -> 输入视频或连续帧序列
    -> RT-DETR 逐帧检测目标
    -> ByteTrack / BoT-SORT 跨帧关联
    -> 输出 bbox、class、confidence、track_id
    -> 保存 MOTChallenge 格式结果
    -> 计算 MOTA、IDF1、ID Switch 等指标
```

## 2. RT-DETR 和 YOLO 在本项目中的区别

在原 YOLO + ByteTrack 流程中：

```text
YOLO：检测器
ByteTrack/BoT-SORT：跟踪器
```

在 RT-DETR + ByteTrack 流程中：

```text
RT-DETR：检测器
ByteTrack/BoT-SORT：跟踪器
```

两者的跟踪部分不变，区别主要在检测器：

| 方案 | 检测器 | 跟踪器 | 是否端到端跟踪 |
|---|---|---|---|
| YOLO + ByteTrack | YOLO | ByteTrack | 否 |
| YOLO + BoT-SORT | YOLO | BoT-SORT | 否 |
| RT-DETR + ByteTrack | RT-DETR | ByteTrack | 否 |
| RT-DETR + BoT-SORT | RT-DETR | BoT-SORT | 否 |

需要注意：

```text
RT-DETR 是检测模型，不是原生目标追踪模型。
```

它不会自己产生长期稳定的目标 ID。目标 ID 仍然由 ByteTrack 或 BoT-SORT 生成。

## 3. 数据集准备

推荐使用 VisDrone-MOT 数据集。

原始结构：

```text
VisDrone2019-MOT-train/
├── sequences/
│   ├── uav0000013_00000_v/
│   │   ├── 0000001.jpg
│   │   ├── 0000002.jpg
│   │   └── ...
│   └── ...
└── annotations/
    ├── uav0000013_00000_v.txt
    └── ...

VisDrone2019-MOT-val/
├── sequences/
└── annotations/
```

标注格式：

```text
frame_id, target_id, bbox_left, bbox_top, bbox_width, bbox_height, score, class_id, truncation, occlusion
```

RT-DETR 训练时和 YOLO 一样，需要检测格式标签：

```text
class x_center y_center width height
```

所以需要先把 VisDrone-MOT 原始标签转换成 YOLO 检测格式。

## 4. 数据格式转换

使用项目中的转换脚本：

```text
convert_visdrone_mot_to_yolo.py
```

示例命令：

```powershell
python convert_visdrone_mot_to_yolo.py `
  --mot-train D:\XM\MBZZ\datasets\VisDrone2019-MOT-train `
  --mot-val D:\XM\MBZZ\datasets\VisDrone2019-MOT-val `
  --out D:\XM\MBZZ\datasets\VisDrone-MOT-YOLO
```

转换后结构：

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

类别映射：

```text
VisDrone 1 pedestrian        -> YOLO 0
VisDrone 2 people            -> YOLO 1
VisDrone 3 bicycle           -> YOLO 2
VisDrone 4 car               -> YOLO 3
VisDrone 5 van               -> YOLO 4
VisDrone 6 truck             -> YOLO 5
VisDrone 7 tricycle          -> YOLO 6
VisDrone 8 awning-tricycle   -> YOLO 7
VisDrone 9 bus               -> YOLO 8
VisDrone 10 motor            -> YOLO 9
```

## 5. 训练 RT-DETR 检测模型

本项目新增训练脚本：

```text
rtdetr_train.py
```

训练命令：

```powershell
python rtdetr_train.py `
  --model ultralytics/cfg/models/rt-detr/rtdetr-l.yaml `
  --data D:\XM\MBZZ\datasets\VisDrone-MOT-YOLO\VisDrone-MOT.yaml `
  --epochs 100 `
  --imgsz 640 `
  --batch 4 `
  --device 0
```

训练完成后，权重通常保存在：

```text
runs/rtdetr_train/visdrone_mot/weights/best.pt
```

如果显存不足，可以降低 batch：

```powershell
--batch 2
```

或者：

```powershell
--batch 1
```

RT-DETR 相比 YOLO 通常更重，训练和推理显存占用更高。

## 6. 使用 RT-DETR 进行目标追踪

本项目新增 RT-DETR 跟踪脚本：

```text
rtdetr_track_demo_mot.py
```

### 6.1 使用 ByteTrack

```powershell
python rtdetr_track_demo_mot.py `
  --weights runs\rtdetr_train\visdrone_mot\weights\best.pt `
  --source D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot
```

### 6.2 使用 BoT-SORT

```powershell
python rtdetr_track_demo_mot.py `
  --weights runs\rtdetr_train\visdrone_mot\weights\best.pt `
  --source D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\sequences\uav0000086_00000_v `
  --tracker ultralytics\cfg\trackers\botsort.yaml `
  --save-mot `
  --mot-out runs\rtdetr_track_visdrone\mot_results_botsort
```

### 6.3 视频文件输入

```powershell
python rtdetr_track_demo_mot.py `
  --weights runs\rtdetr_train\visdrone_mot\weights\best.pt `
  --source D:\XM\MBZZ\test.mp4 `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot
```

### 6.4 批量运行所有验证序列

```powershell
python rtdetr_track_demo_mot.py `
  --weights runs\rtdetr_train\visdrone_mot\weights\best.pt `
  --source D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\sequences `
  --tracker ultralytics\cfg\trackers\bytetrack.yaml `
  --save-mot `
  --all-sequences
```

## 7. 输出结果

可视化结果默认保存到：

```text
runs/rtdetr_track_visdrone/
```

MOT 格式结果默认保存到：

```text
runs/rtdetr_track_visdrone/mot_results/
```

MOTChallenge 输出格式：

```text
frame_id, track_id, x, y, w, h, score, class_id, -1, -1
```

例如：

```text
1,3,542.00,238.00,41.00,36.00,0.873421,4,-1,-1
```

含义：

```text
第 1 帧
预测轨迹 ID = 3
目标框左上角 x=542, y=238
目标框宽高 w=41, h=36
置信度 0.873421
类别 class_id=4
```

## 8. 跟踪指标评估

使用已有评估脚本：

```text
evaluate_mot.py
```

评估 RT-DETR + ByteTrack：

```powershell
python evaluate_mot.py `
  --gt-dir D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\rtdetr_track_visdrone\mot_results
```

评估 RT-DETR + BoT-SORT：

```powershell
python evaluate_mot.py `
  --gt-dir D:\XM\MBZZ\datasets\VisDrone2019-MOT-val\annotations `
  --pred-dir runs\rtdetr_track_visdrone\mot_results_botsort
```

常见指标：

| 指标 | 含义 |
|---|---|
| MOTA | 综合考虑漏检、误检和 ID 切换的整体跟踪准确率 |
| MOTP | 检测框定位匹配质量 |
| IDF1 | 目标 ID 保持能力 |
| FP | 误检数量 |
| FN | 漏检数量 |
| IDs | ID Switch，ID 切换次数 |
| FM | Fragmentation，轨迹断裂次数 |
| MT | Mostly Tracked，大部分时间被成功跟踪的轨迹数 |
| ML | Mostly Lost，大部分时间丢失的轨迹数 |

## 9. 推荐实验对比

建议至少做以下四组实验：

| 检测器 | 跟踪器 | 说明 |
|---|---|---|
| YOLO | ByteTrack | 原始基线 |
| YOLO | BoT-SORT | 对比更强跟踪器 |
| RT-DETR | ByteTrack | 对比不同检测器 |
| RT-DETR | BoT-SORT | 检测器和跟踪器组合对比 |

对比指标：

```text
MOTA
IDF1
FP
FN
ID Switch
Fragmentation
推理速度
显存占用
```

需要重点观察：

```text
RT-DETR 是否降低 FN
RT-DETR 是否提高 MOTA
RT-DETR 是否影响 FPS
BoT-SORT 是否降低 ID Switch
不同检测器对 ByteTrack 的影响
```

## 10. RT-DETR 方案的优缺点

### 优点

- RT-DETR 是 Transformer-based 检测器，检测框质量可能更稳定。
- 不依赖 NMS 的传统 YOLO 后处理逻辑，检测范式不同，适合作为 YOLO 的对比检测器。
- 可以用于分析“检测器质量对跟踪结果的影响”。

### 缺点

- 相比轻量 YOLO，RT-DETR 通常更重。
- 训练和推理显存占用更高。
- FPS 可能低于 YOLO。
- 在小目标密集场景下效果仍然依赖训练数据和输入分辨率。

## 11. 常见问题

### 11.1 RT-DETR 是目标追踪模型吗？

不是。

RT-DETR 是目标检测模型。它负责逐帧输出目标框、类别和置信度。

目标 ID 由 ByteTrack 或 BoT-SORT 维护。

### 11.2 RT-DETR 推理时需要标签吗？

不需要。

推理只需要：

```text
RT-DETR best.pt
输入视频或连续帧
tracker yaml
```

评估时才需要：

```text
VisDrone-MOT annotations
```

### 11.3 RT-DETR 和 YOLO 可以用同一个数据集吗？

可以。

二者都是检测器，都可以使用 YOLO 检测格式数据训练。

### 11.4 为什么 RT-DETR 跟踪结果可能比 YOLO 慢？

因为 RT-DETR 模型结构通常更重，Transformer 编码器/解码器计算量较大。

### 11.5 如果 MOTA 不高，应该先优化哪里？

优先看 FN 和 FP：

```text
FN 高：检测器漏检多，优先优化 RT-DETR 检测效果
FP 高：误检多，可以提高 conf 或优化训练数据
IDs 高：ID 切换多，可以调 tracker 参数或使用 BoT-SORT
FM 高：轨迹断裂多，可以调 track_buffer 或降低检测阈值
```

## 12. 项目总结

RT-DETR + ByteTrack/BoT-SORT 的核心是：

```text
RT-DETR 负责检测
ByteTrack/BoT-SORT 负责跟踪
motmetrics 负责评估
```

该方案可以用来研究：

```text
不同检测器对目标跟踪结果的影响
不同跟踪器对 ID 稳定性的影响
无人机小目标场景下检测质量和跟踪质量之间的关系
```

完整技术路线：

```text
VisDrone-MOT
    -> MOT 转 YOLO 检测格式
    -> 训练 RT-DETR
    -> RT-DETR 逐帧检测
    -> ByteTrack/BoT-SORT 关联轨迹
    -> 导出 MOT txt
    -> 计算 MOTA、IDF1、ID Switch
    -> 与 YOLO 检测器方案对比
```
