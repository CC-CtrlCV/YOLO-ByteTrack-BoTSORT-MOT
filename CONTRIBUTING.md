# 贡献指南

感谢你关注 YOLO-ByteTrack-BoTSORT-MOT。本项目面向无人机视频多目标跟踪，欢迎提交问题、改进文档、优化算法和补充实验结果。

## 1. 提交 Issue

提交问题时建议包含：

- 操作系统和 Python 版本。
- PyTorch、CUDA、显卡型号。
- 运行的完整命令。
- 报错日志。
- 使用的是 YOLO、RT-DETR、ByteTrack 还是 BoT-SORT。
- 数据路径和权重路径可以脱敏，但需要说明目录结构。

## 2. 提交代码

建议流程：

```bash
git checkout -b feature/your-feature-name
```

修改后请至少检查：

```bash
python -c "p='frontend/pyqt5_app.py'; compile(open(p, encoding='utf-8').read(), p, 'exec')"
```

如果改动了核心跟踪脚本，建议用一个小视频或一个 VisDrone 序列跑通：

```bash
python track_demo_mot.py --weights your.pt --source your_video.mp4 --save-mot
```

## 3. 代码风格

- 新增脚本尽量使用清晰的命令行参数。
- 路径参数不要写死到个人电脑路径。
- 输出结果默认放到 `runs/`。
- 数据集默认建议放到 `datasets/`，但不要提交数据集。
- 大权重不要直接提交到 GitHub，建议放到 Release、网盘或 Hugging Face。

## 4. 文档要求

如果新增功能，请同步更新：

- `README.md`
- `docs/USER_GUIDE.md`
- `docs/PROJECT_STRUCTURE.md`

如果新增前端功能，请同步更新：

- `docs/PYQT5_GUI.md`
- `frontend/README.md`

## 5. 许可证

本项目基于 Ultralytics，保留 AGPL-3.0 许可证。贡献代码默认遵循同一许可证。
