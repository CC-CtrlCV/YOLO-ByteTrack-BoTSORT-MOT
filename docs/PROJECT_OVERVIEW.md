# 项目技术与算法说明

本文档说明本项目使用的技术、算法和整体工作流。

## 1. 项目目标

本项目用于完成无人机视角视频中的多目标跟踪任务。输入可以是视频文件、连续帧图片文件夹或 VisDrone-MOT 序列文件夹，输出包括带跟踪 ID 的可视化结果和 MOTChallenge 格式的 txt 文件。

项目主要解决三个问题：

1. 如何把 VisDrone-MOT 数据转换成检测模型可训练的格式。
2. 如何训练 YOLO 或 RT-DETR 检测器。
3. 如何把检测结果交给 ByteTrack 或 BoT-SORT，得到稳定的目标 ID 并计算跟踪指标。

## 2. 整体技术路线

```text
原始 VisDrone-MOT 数据
    -> 数据格式转换
    -> YOLO / RT-DETR 检测器训练
    -> 视频或连续帧推理
    -> ByteTrack / BoT-SORT 数据关联
    -> 生成 track_id
    -> 导出 MOTChallenge txt
    -> 使用 motmetrics 评估
```

本项目采用 tracking-by-detection 范式，即先检测，再跟踪。

## 3. 数据集

推荐使用 VisDrone2019-MOT 数据集。其原始结构通常如下：

```text
VisDrone2019-MOT-train/
  sequences/
    uav0000013_00000_v/
      0000001.jpg
      0000002.jpg
  annotations/
    uav0000013_00000_v.txt

VisDrone2019-MOT-val/
  sequences/
  annotations/
```

VisDrone-MOT 原始标注格式：

```text
frame_id, target_id, bbox_left, bbox_top, bbox_width, bbox_height, score, class_id, truncation, occlusion
```

YOLO 检测训练需要的标签格式：

```text
class x_center y_center width height
```

因此训练检测器前，需要用 `convert_visdrone_mot_to_yolo.py` 做格式转换。

## 4. 检测算法

### 4.1 YOLO

YOLO 是单阶段目标检测算法，负责在每一帧中输出目标类别、位置和置信度。本项目保留 Ultralytics 的 YOLO 系列模型配置，常用入口包括：

- `ultralytics/cfg/models/11/yolo11.yaml`
- `ultralytics/cfg/models/26/yolo26.yaml`
- `yolo11n.pt`
- `yolo26n.pt`

YOLO 在本项目中只负责检测，不负责跨帧 ID 维护。

### 4.2 RT-DETR

RT-DETR 是实时端到端检测器。项目提供 RT-DETR 训练和跟踪脚本：

- `rtdetr_train.py`
- `rtdetr_track_demo_mot.py`

RT-DETR 在这里同样作为检测器使用，后续 ID 关联仍由 ByteTrack 或 BoT-SORT 完成。

## 5. 跟踪算法

### 5.1 ByteTrack

ByteTrack 是一种基于检测结果的数据关联算法。它的核心思想是充分利用高分框和低分框，通过两阶段匹配减少漏检带来的轨迹断裂。

本项目默认跟踪器配置：

```text
ultralytics/cfg/trackers/bytetrack.yaml
```

常调参数包括：

- `track_high_thresh`: 高置信度匹配阈值。
- `track_low_thresh`: 低置信度候选阈值。
- `new_track_thresh`: 新建轨迹阈值。
- `track_buffer`: 轨迹保留帧数。
- `match_thresh`: 匹配阈值。

### 5.2 BoT-SORT

BoT-SORT 在 SORT/ByteTrack 思路上加入更强的运动建模和可选外观特征匹配，适合目标遮挡、镜头运动更明显的场景。

配置文件：

```text
ultralytics/cfg/trackers/botsort.yaml
```

常调参数包括：

- `track_high_thresh`
- `track_low_thresh`
- `new_track_thresh`
- `track_buffer`
- `match_thresh`
- `gmc_method`
- `with_reid`

当前项目默认使用 Ultralytics 内置 BoT-SORT 配置。

## 6. MOT 结果格式

`track_demo_mot.py` 和 `rtdetr_track_demo_mot.py` 可以导出 MOTChallenge 格式：

```text
frame_id, track_id, x, y, w, h, score, class_id, -1, -1
```

其中：

- `frame_id`: 帧编号。
- `track_id`: 跟踪器分配的目标 ID。
- `x, y, w, h`: 左上角坐标、宽、高。
- `score`: 检测置信度。
- `class_id`: VisDrone 类别 ID。脚本默认使用 `class_offset=1`，将 YOLO 的 `0-9` 转回 VisDrone 的 `1-10`。

## 7. 评价指标

`evaluate_mot.py` 使用 `motmetrics` 计算多目标跟踪指标：

| 指标 | 含义 |
|---|---|
| MOTA | 综合考虑漏检、误检和 ID Switch 的跟踪准确率 |
| MOTP | 匹配目标框的位置精度 |
| IDF1 | 目标身份保持能力 |
| IDP | ID precision |
| IDR | ID recall |
| FP | False positives，误检数量 |
| FN | False negatives，漏检数量 |
| ID Switch | 同一目标 ID 发生切换的次数 |
| Fragmentations | 轨迹碎片数量 |

## 8. PyQt5 前端

项目新增 `frontend/pyqt5_app.py`，用于图形化运行跟踪脚本。它不会改变算法逻辑，只是把命令行参数可视化：

- 选择 YOLO 或 RT-DETR。
- 选择权重文件。
- 选择视频或图片序列。
- 选择 ByteTrack 或 BoT-SORT 配置。
- 设置置信度、IoU、图像尺寸、设备。
- 选择是否保存 MOT txt。
- 查看实时命令输出。

详细说明见 `docs/PYQT5_GUI.md`。

## 9. 适合扩展的方向

- 替换更强的检测模型。
- 调整 ByteTrack / BoT-SORT 参数。
- 加入 ReID 模型提升遮挡场景下的 ID 稳定性。
- 增加更多数据集适配脚本。
- 在 PyQt5 页面中增加结果播放、指标可视化和批量评估功能。
