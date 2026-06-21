# GitHub 发布说明

本文档用于发布项目前的检查。

## 1. 推荐仓库名称

```text
YOLO-ByteTrack-BoTSORT-MOT
```

## 2. 发布前检查

确认以下文件存在：

- `README.md`
- `LICENSE`
- `CONTRIBUTING.md`
- `requirements.txt`
- `docs/PROJECT_OVERVIEW.md`
- `docs/USER_GUIDE.md`
- `docs/PROJECT_STRUCTURE.md`
- `docs/PYQT5_GUI.md`
- `frontend/pyqt5_app.py`

## 3. 不建议提交的内容

不要提交：

- `datasets/`
- `runs/`
- `__pycache__/`
- 大型 `.pt` 权重
- 视频文件
- 临时 IDE 文件

如果必须发布权重，建议使用：

- GitHub Release
- Hugging Face
- 百度网盘或其他网盘
- Git LFS

## 4. README 中建议补充的信息

发布到 GitHub 后，可以在 README 顶部补充：

```text
GitHub: https://github.com/your-name/YOLO-ByteTrack-BoTSORT-MOT
```

如果你提供训练好的权重，也可以补充：

```text
权重下载: https://...
```

## 5. 首次提交示例

```bash
git init
git add README.md LICENSE CONTRIBUTING.md requirements.txt
git add convert_visdrone_mot_to_yolo.py evaluate_mot.py track_demo.py track_demo_mot.py
git add rtdetr_train.py rtdetr_track_demo_mot.py yolov11_train.py yolov11_val.py yolov11_predict.py train26.py
git add data docs frontend ultralytics tests examples docker .github .gitignore pyproject.toml mkdocs.yml CITATION.cff
git commit -m "Initial open-source release"
git branch -M main
git remote add origin https://github.com/your-name/YOLO-ByteTrack-BoTSORT-MOT.git
git push -u origin main
```

如果仓库很大，建议先确认没有误提交数据、结果和权重：

```bash
git status
git ls-files
```

## 6. 许可证提醒

本项目保留 Ultralytics AGPL-3.0 许可证。公开发布时请保留 `LICENSE` 和源码中的原始版权声明。
