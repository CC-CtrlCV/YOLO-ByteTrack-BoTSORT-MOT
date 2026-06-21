# 目录和代码文件说明

本文档用于帮助使用者快速理解项目中每个文件夹和主要代码文件的作用。项目基于 Ultralytics，因此包含大量上游框架文件。日常使用时优先关注根目录脚本、`data/`、`frontend/`、`ultralytics/cfg/trackers/` 和 `ultralytics/cfg/models/`。

## 1. 根目录结构

| 路径 | 作用 |
|---|---|
| `.github/` | GitHub 工作流和 issue/PR 配置目录，来自上游 Ultralytics |
| `.idea/` | JetBrains/PyCharm 项目配置，发布开源时可删除或加入 `.gitignore` |
| `.vscode/` | VS Code 配置，发布开源时可保留推荐配置或删除 |
| `ceshi/` | 临时测试脚本目录 |
| `data/` | 项目数据集配置示例 |
| `docker/` | Docker 相关文件，来自上游 Ultralytics |
| `docs/` | 项目说明文档和上游文档 |
| `examples/` | 上游 Ultralytics 示例代码 |
| `frontend/` | 本项目新增 PyQt5 图形界面 |
| `runs/` | 训练、推理、跟踪输出目录，运行后自动生成结果 |
| `tests/` | 上游 Ultralytics 测试用例 |
| `ultralytics/` | 核心算法包，包括模型、数据、训练、推理、跟踪器等 |

## 2. 根目录文件说明

| 文件 | 作用 |
|---|---|
| `.dockerignore` | Docker 构建忽略规则 |
| `.gitignore` | Git 忽略规则，建议忽略数据集、运行结果和大权重 |
| `CITATION.cff` | 引用信息 |
| `LICENSE` | 开源许可证，当前为 AGPL-3.0 |
| `README.md` | 项目首页说明 |
| `requirements.txt` | 本项目常用依赖列表 |
| `pyproject.toml` | Python 包配置，安装 `ultralytics` 命令入口 |
| `mkdocs.yml` | 上游文档站点配置 |
| `CSDN_BLOG.md` | 面向博客发布的项目说明稿 |
| `RTDETR_TRACKING_GUIDE.md` | RT-DETR + ByteTrack/BoT-SORT 跟踪专题说明 |
| `convert_visdrone_mot_to_yolo.py` | VisDrone-MOT 到 YOLO 检测格式转换脚本 |
| `evaluate_mot.py` | MOT 跟踪指标评估脚本 |
| `track_demo.py` | YOLO + ByteTrack/BoT-SORT 跟踪推理脚本 |
| `track_demo_mot.py` | YOLO 跟踪推理并导出 MOTChallenge 格式结果 |
| `rtdetr_train.py` | RT-DETR 检测训练脚本 |
| `rtdetr_track_demo_mot.py` | RT-DETR + 跟踪器推理并导出 MOT 格式结果 |
| `train26.py` | YOLO26 训练示例脚本 |
| `yolov11_train.py` | YOLO 检测训练示例脚本 |
| `yolov11_val.py` | YOLO 检测验证示例脚本 |
| `yolov11_predict.py` | YOLO 检测预测示例脚本 |
| `yolo11n.pt` | YOLO11 nano 预训练权重 |
| `yolo26n.pt` | YOLO26 nano 预训练权重 |

## 3. 自写核心代码文件

### 3.1 `convert_visdrone_mot_to_yolo.py`

作用：把 VisDrone-MOT 数据集转换成 YOLO 检测训练格式。

主要函数：

| 函数 | 说明 |
|---|---|
| `parse_args()` | 读取命令行参数 |
| `read_image_size()` | 使用 OpenCV 读取图片宽高 |
| `link_or_copy()` | 对图片创建硬链接或复制 |
| `load_annotations()` | 读取 VisDrone-MOT 标注 txt |
| `convert_split()` | 转换 train 或 val 子集 |
| `write_yaml()` | 生成 YOLO 数据集 yaml |
| `main()` | 程序入口 |

输入：

```text
VisDrone2019-MOT-train/
VisDrone2019-MOT-val/
```

输出：

```text
images/train
images/val
labels/train
labels/val
VisDrone-MOT.yaml
```

### 3.2 `track_demo_mot.py`

作用：使用 YOLO 检测器加 ByteTrack 或 BoT-SORT 跟踪器运行多目标跟踪，并保存 MOTChallenge 格式 txt。

主要函数：

| 函数 | 说明 |
|---|---|
| `parse_args()` | 读取权重、输入源、跟踪器、阈值、输出路径等参数 |
| `is_image_sequence_dir()` | 判断一个文件夹是否是图片序列 |
| `get_frame_id()` | 从图片文件名中提取帧号 |
| `result_to_mot_lines()` | 把 Ultralytics 跟踪结果转换为 MOT 行 |
| `run_tracking()` | 调用 `model.track()` 运行跟踪 |
| `main()` | 程序入口 |

常用场景：

- 单视频跟踪。
- 单 VisDrone 序列跟踪。
- `--all-sequences` 批量处理验证集所有序列。

### 3.3 `track_demo.py`

作用：与 `track_demo_mot.py` 基本一致，也支持 MOT 输出。可以作为跟踪推理脚本使用。

建议：后续维护时优先使用 `track_demo_mot.py`，因为文件名更明确。

### 3.4 `evaluate_mot.py`

作用：对预测 MOT txt 与 VisDrone-MOT 原始标注进行匹配，计算跟踪指标。

主要函数：

| 函数 | 说明 |
|---|---|
| `parse_args()` | 读取 GT 路径、预测路径、IoU 阈值、类别等参数 |
| `parse_classes()` | 解析需要评估的 VisDrone 类别 |
| `xywh_to_xyxy()` | 框格式转换 |
| `iou_matrix()` | 计算 GT 与预测框 IoU 矩阵 |
| `load_mot_file()` | 读取 MOT 格式 txt |
| `evaluate_sequence()` | 评估单个序列 |
| `main()` | 汇总多个序列指标 |

### 3.5 `rtdetr_train.py`

作用：训练 RT-DETR 检测器。

关键参数：

- `--model`: RT-DETR yaml 或权重。
- `--data`: 数据集 yaml。
- `--pretrained`: 可选预训练权重。
- `--epochs`: 训练轮数。
- `--imgsz`: 输入尺寸。
- `--batch`: 批大小。
- `--device`: 训练设备。

### 3.6 `rtdetr_track_demo_mot.py`

作用：使用 RT-DETR 检测器加 ByteTrack 或 BoT-SORT 进行跟踪，输出 MOT txt。

代码结构与 `track_demo_mot.py` 基本一致，区别是：

```python
from ultralytics import RTDETR
model = RTDETR(args.weights)
```

### 3.7 `yolov11_train.py`

作用：YOLO 检测训练示例。虽然文件名叫 `yolov11_train.py`，当前默认模型配置是 `ultralytics/cfg/models/26/yolo26.yaml`，加载 `yolo26n.pt`。

正式训练前建议检查：

- `model`
- `model.load(...)`
- `data`
- `epochs`
- `batch`
- `device`

### 3.8 `yolov11_val.py`

作用：YOLO 检测验证示例。

需要修改：

- 权重路径。
- 数据 yaml 路径。
- `split` 为 `val` 或 `test`。

### 3.9 `yolov11_predict.py`

作用：YOLO 检测推理示例。

需要修改：

- `model = YOLO(...)`
- `source = ...`

### 3.10 `train26.py`

作用：YOLO26 训练示例脚本。可作为 `yolov11_train.py` 的备用入口。

### 3.11 `frontend/pyqt5_app.py`

作用：PyQt5 图形界面入口。界面会根据用户选择拼接命令，并调用 `track_demo_mot.py` 或 `rtdetr_track_demo_mot.py`。

详细使用方式见 `docs/PYQT5_GUI.md`。

## 4. `data/` 目录

| 文件 | 说明 |
|---|---|
| `data/VisDrone-MOT.yaml` | VisDrone-MOT 转换后数据的示例配置 |

如果你的数据路径不同，需要修改 `path` 字段，或直接使用转换脚本自动生成的 yaml。

## 5. `frontend/` 目录

| 文件 | 说明 |
|---|---|
| `frontend/pyqt5_app.py` | PyQt5 图形化跟踪运行界面 |
| `frontend/README.md` | 前端目录说明 |

## 6. `ultralytics/` 核心目录

这是上游 Ultralytics 框架主体。普通用户不需要逐个修改，除非要研究或改算法。

| 子目录 | 说明 |
|---|---|
| `ultralytics/cfg/` | 配置系统，包括模型 yaml、数据集 yaml、跟踪器 yaml |
| `ultralytics/data/` | 数据加载、增强、格式转换、数据集构建 |
| `ultralytics/engine/` | 通用训练、预测、验证、导出引擎 |
| `ultralytics/hub/` | Ultralytics HUB 相关功能 |
| `ultralytics/models/` | YOLO、RT-DETR、SAM、FastSAM、NAS 等模型封装 |
| `ultralytics/nn/` | 网络结构、模块、后端和模型解析 |
| `ultralytics/optim/` | 优化器相关代码 |
| `ultralytics/solutions/` | 上游提供的应用方案，如计数、热力图、速度估计等 |
| `ultralytics/trackers/` | ByteTrack、BoT-SORT 和跟踪工具 |
| `ultralytics/utils/` | 日志、绘图、指标、下载、导出、torch 工具等通用工具 |

## 7. 重点配置文件

| 文件 | 说明 |
|---|---|
| `ultralytics/cfg/trackers/bytetrack.yaml` | ByteTrack 参数配置 |
| `ultralytics/cfg/trackers/botsort.yaml` | BoT-SORT 参数配置 |
| `ultralytics/cfg/models/11/yolo11.yaml` | YOLO11 检测模型配置 |
| `ultralytics/cfg/models/26/yolo26.yaml` | YOLO26 检测模型配置 |
| `ultralytics/cfg/models/rt-detr/rtdetr-l.yaml` | RT-DETR-L 模型配置 |
| `ultralytics/cfg/default.yaml` | Ultralytics 默认训练、验证、预测参数 |

## 8. `ultralytics/trackers/` 跟踪相关代码

| 文件 | 说明 |
|---|---|
| `ultralytics/trackers/track.py` | Ultralytics 跟踪入口与回调注册 |
| `ultralytics/trackers/byte_tracker.py` | ByteTrack 实现 |
| `ultralytics/trackers/bot_sort.py` | BoT-SORT 实现 |
| `ultralytics/trackers/basetrack.py` | 跟踪基础类 |
| `ultralytics/trackers/utils/kalman_filter.py` | 卡尔曼滤波 |
| `ultralytics/trackers/utils/matching.py` | 匹配、距离和 IoU 工具 |
| `ultralytics/trackers/utils/gmc.py` | 全局运动补偿 |

## 9. `examples/` 目录

该目录来自上游 Ultralytics，包含多种部署或应用示例，例如：

| 子目录 | 说明 |
|---|---|
| `YOLO-Interactive-Tracking-UI/` | 上游交互式跟踪示例，不是本项目新增 PyQt5 前端 |
| `RTDETR-ONNXRuntime-Python/` | RT-DETR ONNXRuntime 示例 |
| `YOLOv8-ONNXRuntime/` | YOLO ONNXRuntime 推理示例 |
| `YOLOv8-OpenCV-ONNX-Python/` | OpenCV DNN + ONNX 示例 |
| `YOLOv8-Region-Counter/` | 区域计数示例 |
| `YOLOv8-SAHI-Inference-Video/` | SAHI 切片推理示例 |

如果只复现本项目的 VisDrone-MOT 跟踪流程，可以先不看 `examples/`。

## 10. `docs/` 目录

| 文件或目录 | 说明 |
|---|---|
| `docs/PROJECT_OVERVIEW.md` | 本项目技术与算法说明 |
| `docs/USER_GUIDE.md` | 环境配置与操作说明 |
| `docs/PROJECT_STRUCTURE.md` | 当前文件，目录和文件说明 |
| `docs/PYQT5_GUI.md` | PyQt5 前端使用说明 |
| `docs/en/` | 上游 Ultralytics 英文文档 |
| `docs/macros/` | 上游文档宏 |
| `docs/build_docs.py` | 上游文档构建脚本 |
| `docs/build_reference.py` | 上游 API 文档生成脚本 |
| `docs/model_data.py` | 上游文档模型数据 |

## 11. `tests/` 目录

该目录来自上游 Ultralytics，用于框架级测试。

| 文件 | 说明 |
|---|---|
| `tests/test_cli.py` | CLI 测试 |
| `tests/test_engine.py` | 训练、验证、预测引擎测试 |
| `tests/test_exports.py` | 模型导出测试 |
| `tests/test_integrations.py` | 第三方集成测试 |
| `tests/test_python.py` | Python API 测试 |
| `tests/test_solutions.py` | solutions 功能测试 |
| `tests/test_cuda.py` | CUDA 相关测试 |
| `tests/conftest.py` | pytest 配置 |

普通使用者不需要运行全部测试。

## 12. 发布到 GitHub 前建议

建议保留：

- 根目录核心脚本。
- `frontend/`。
- `docs/PROJECT_OVERVIEW.md`、`docs/USER_GUIDE.md`、`docs/PROJECT_STRUCTURE.md`、`docs/PYQT5_GUI.md`。
- `ultralytics/`。
- `data/VisDrone-MOT.yaml`。
- `LICENSE`。

建议不要上传：

- 大型数据集。
- 大量训练输出。
- 临时 IDE 文件。
- 大权重文件，除非仓库使用 Git LFS。

可考虑删除或忽略：

```text
.idea/
.vscode/
runs/
datasets/
__pycache__/
*.pt
*.onnx
*.engine
```
