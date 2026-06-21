import shutil
import sys
from pathlib import Path

import cv2
from PyQt5.QtCore import QProcess, QTimer, Qt, QUrl
from PyQt5.QtGui import QDesktopServices, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QWidget,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_VIDEO_DIR = PROJECT_ROOT / "uploads" / "videos"
UPLOAD_IMAGE_DIR = PROJECT_ROOT / "uploads" / "images"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


APP_STYLE = """
QMainWindow {
    background: #eef4ff;
}
QWidget {
    font-family: "Microsoft YaHei", "Segoe UI", Arial;
    font-size: 13px;
    color: #172033;
}
QLabel#TitleLabel {
    font-size: 23px;
    font-weight: 800;
    color: #ffffff;
}
QLabel#SubtitleLabel {
    color: #dbeafe;
}
QFrame#HeaderFrame {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1d4ed8, stop:0.55 #2563eb, stop:1 #0891b2);
    border-radius: 10px;
}
QGroupBox {
    background: #ffffff;
    border: 1px solid #d8dee9;
    border-radius: 10px;
    margin-top: 14px;
    padding: 16px 12px 12px 12px;
    font-weight: 700;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 7px;
    color: #1d4ed8;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background: #ffffff;
    border: 1px solid #cfd6e4;
    border-radius: 7px;
    padding: 7px;
    selection-background-color: #2f6fed;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {
    border: 1px solid #2563eb;
}
QPushButton {
    background: #ecfeff;
    color: #155e75;
    border: 1px solid #67e8f9;
    border-radius: 7px;
    padding: 8px 12px;
    font-weight: 700;
}
QPushButton:hover {
    background: #cffafe;
}
QPushButton:pressed {
    background: #a5f3fc;
}
QPushButton#RunButton {
    background: #2563eb;
    color: #ffffff;
    border: 1px solid #2563eb;
}
QPushButton#RunButton:hover {
    background: #1d4ed8;
}
QPushButton#StopButton {
    background: #fff1f3;
    color: #c01048;
    border: 1px solid #fda4af;
}
QPushButton#StopButton:hover {
    background: #ffe4e8;
}
QPushButton#OpenButton {
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #fbbf24;
}
QPushButton:disabled {
    background: #eef0f4;
    color: #98a2b3;
    border: 1px solid #d0d5dd;
}
QCheckBox {
    spacing: 8px;
}
QLabel#PreviewLabel {
    background: #0f172a;
    color: #dbeafe;
    border: 2px solid #38bdf8;
    border-radius: 10px;
    qproperty-alignment: AlignCenter;
}
QLabel#StatusLabel {
    color: #475467;
}
QPlainTextEdit#LogBox {
    background: #101828;
    color: #d0d5dd;
    border: 1px solid #101828;
    font-family: Consolas, "Courier New", monospace;
}
QPlainTextEdit#CommandBox {
    background: #f8fafc;
    color: #344054;
    font-family: Consolas, "Courier New", monospace;
}
"""


def to_display_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_user_path(text):
    text = text.strip()
    if text == "0":
        return None
    path = Path(text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


class PathRow(QWidget):
    def __init__(self, placeholder="", browse_mode="file", file_filter="All files (*)", parent=None):
        super().__init__(parent)
        self.browse_mode = browse_mode
        self.file_filter = file_filter

        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.button = QPushButton("Browse")
        self.button.clicked.connect(self.browse)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.button)

    def text(self):
        return self.edit.text().strip()

    def setText(self, value):
        self.edit.setText(value)

    def browse(self):
        if self.browse_mode == "directory":
            path = QFileDialog.getExistingDirectory(self, "选择文件夹", str(PROJECT_ROOT))
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择文件", str(PROJECT_ROOT), self.file_filter)
        if path:
            self.edit.setText(to_display_path(path))


class TrackerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.process = None
        self.video_capture = None
        self.current_preview_file = None

        self.preview_poll_timer = QTimer(self)
        self.preview_poll_timer.timeout.connect(self.refresh_result_preview)
        self.video_timer = QTimer(self)
        self.video_timer.timeout.connect(self.read_video_frame)

        self.setWindowTitle("YOLO / RT-DETR 多目标跟踪可视化工具")
        self.resize(1280, 860)

        self.detector_type = QComboBox()
        self.detector_type.addItems(["YOLO", "RT-DETR"])
        self.detector_type.currentTextChanged.connect(self.update_defaults)

        self.weights = PathRow("例如 yolo26n.pt 或 runs/detect/train/weights/best.pt", "file", "Weights (*.pt);;All files (*)")
        self.source = QLineEdit()
        self.source.setPlaceholderText("视频、图片、图片序列文件夹、sequences 总目录，或摄像头编号 0")

        self.pick_video_button = QPushButton("选择视频")
        self.pick_video_button.clicked.connect(self.pick_video)
        self.import_video_button = QPushButton("导入视频")
        self.import_video_button.clicked.connect(self.import_video)
        self.pick_image_button = QPushButton("导入图片")
        self.pick_image_button.clicked.connect(self.import_image)
        self.pick_dir_button = QPushButton("选择序列文件夹")
        self.pick_dir_button.clicked.connect(self.pick_source_dir)
        self.camera_button = QPushButton("摄像头")
        self.camera_button.clicked.connect(lambda: self.source.setText("0"))

        self.tracker = QComboBox()
        self.tracker.addItem("ByteTrack", "ultralytics/cfg/trackers/bytetrack.yaml")
        self.tracker.addItem("BoT-SORT", "ultralytics/cfg/trackers/botsort.yaml")

        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.0, 1.0)
        self.conf.setSingleStep(0.01)
        self.conf.setValue(0.25)

        self.iou = QDoubleSpinBox()
        self.iou.setRange(0.0, 1.0)
        self.iou.setSingleStep(0.01)
        self.iou.setValue(0.50)

        self.imgsz = QSpinBox()
        self.imgsz.setRange(64, 4096)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(640)

        self.device = QLineEdit()
        self.device.setPlaceholderText("0 或 cpu；留空表示自动选择")

        self.project = PathRow("runs/track_visdrone", "directory")
        self.project.setText("runs/track_visdrone")
        self.run_name = QLineEdit("bytetrack")
        self.mot_out = PathRow("runs/track_visdrone/mot_results", "directory")
        self.mot_out.setText("runs/track_visdrone/mot_results")

        self.show_window = QCheckBox("额外弹出 OpenCV 实时窗口")
        self.save_mot = QCheckBox("保存 MOT txt")
        self.save_mot.setChecked(True)
        self.save_txt = QCheckBox("保存 YOLO txt")
        self.all_sequences = QCheckBox("批量处理所有序列")

        self.command_preview = QPlainTextEdit()
        self.command_preview.setObjectName("CommandBox")
        self.command_preview.setReadOnly(True)
        self.command_preview.setMaximumHeight(100)

        self.preview_label = QLabel("运行后会在这里显示带框的检测/跟踪结果")
        self.preview_label.setObjectName("PreviewLabel")
        self.preview_label.setMinimumSize(520, 320)
        self.preview_label.setScaledContents(False)
        self.preview_status = QLabel("预览状态：等待运行")
        self.preview_status.setObjectName("StatusLabel")
        self.refresh_preview_button = QPushButton("刷新结果预览")
        self.refresh_preview_button.clicked.connect(self.refresh_result_preview)
        self.open_output_button = QPushButton("打开结果目录")
        self.open_output_button.setObjectName("OpenButton")
        self.open_output_button.clicked.connect(self.open_output_dir)

        self.log = QPlainTextEdit()
        self.log.setObjectName("LogBox")
        self.log.setReadOnly(True)

        self.preview_button = QPushButton("刷新命令")
        self.preview_button.clicked.connect(self.refresh_command_preview)
        self.run_button = QPushButton("开始运行")
        self.run_button.setObjectName("RunButton")
        self.run_button.clicked.connect(self.run_tracking)
        self.stop_button = QPushButton("停止任务")
        self.stop_button.setObjectName("StopButton")
        self.stop_button.clicked.connect(self.stop_tracking)
        self.stop_button.setEnabled(False)

        self.build_ui()
        self.connect_signals()
        self.update_defaults()
        self.refresh_command_preview()

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        header = QFrame()
        header.setObjectName("HeaderFrame")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(18, 14, 18, 14)
        title = QLabel("YOLO / RT-DETR 多目标跟踪可视化工具")
        title.setObjectName("TitleLabel")
        subtitle = QLabel("导入视频或图片，一键运行 ByteTrack / BoT-SORT，并在页面中预览带框结果。")
        subtitle.setObjectName("SubtitleLabel")
        header_layout.addWidget(title)
        header_layout.addWidget(subtitle)
        root.addWidget(header)

        main_row = QHBoxLayout()
        main_row.setSpacing(14)
        left = QVBoxLayout()
        right = QVBoxLayout()
        main_row.addLayout(left, 3)
        main_row.addLayout(right, 2)

        model_group = QGroupBox("1. 模型与输入")
        model_form = QFormLayout(model_group)
        model_form.setLabelAlignment(Qt.AlignRight)
        model_form.setHorizontalSpacing(14)
        model_form.setVerticalSpacing(10)
        model_form.addRow("检测器", self.detector_type)
        model_form.addRow("权重文件", self.weights)

        source_buttons = QHBoxLayout()
        source_buttons.setSpacing(8)
        for button in [
            self.pick_video_button,
            self.import_video_button,
            self.pick_image_button,
            self.pick_dir_button,
            self.camera_button,
        ]:
            source_buttons.addWidget(button)

        source_box = QVBoxLayout()
        source_box.setSpacing(8)
        source_box.addWidget(self.source)
        source_box.addLayout(source_buttons)
        source_widget = QWidget()
        source_widget.setLayout(source_box)
        model_form.addRow("输入源", source_widget)
        model_form.addRow("跟踪器", self.tracker)

        param_group = QGroupBox("2. 推理参数")
        param_grid = QGridLayout(param_group)
        param_grid.setHorizontalSpacing(12)
        param_grid.setVerticalSpacing(10)
        param_grid.addWidget(QLabel("置信度 conf"), 0, 0)
        param_grid.addWidget(self.conf, 0, 1)
        param_grid.addWidget(QLabel("NMS IoU"), 0, 2)
        param_grid.addWidget(self.iou, 0, 3)
        param_grid.addWidget(QLabel("图像尺寸 imgsz"), 1, 0)
        param_grid.addWidget(self.imgsz, 1, 1)
        param_grid.addWidget(QLabel("设备 device"), 1, 2)
        param_grid.addWidget(self.device, 1, 3)
        param_grid.addWidget(self.show_window, 2, 0)
        param_grid.addWidget(self.save_mot, 2, 1)
        param_grid.addWidget(self.save_txt, 2, 2)
        param_grid.addWidget(self.all_sequences, 2, 3)

        output_group = QGroupBox("3. 输出设置")
        output_form = QFormLayout(output_group)
        output_form.setLabelAlignment(Qt.AlignRight)
        output_form.setHorizontalSpacing(14)
        output_form.setVerticalSpacing(10)
        output_form.addRow("可视化目录 project", self.project)
        output_form.addRow("运行名称 name", self.run_name)
        output_form.addRow("MOT 输出 mot-out", self.mot_out)

        preview_group = QGroupBox("4. 结果预览")
        preview_layout = QVBoxLayout(preview_group)
        preview_layout.addWidget(self.preview_label, 1)
        preview_layout.addWidget(self.preview_status)
        preview_actions = QHBoxLayout()
        preview_actions.addWidget(self.refresh_preview_button)
        preview_actions.addWidget(self.open_output_button)
        preview_layout.addLayout(preview_actions)

        left.addWidget(model_group)
        left.addWidget(param_group)
        left.addWidget(output_group)
        right.addWidget(preview_group, 1)
        root.addLayout(main_row, 2)

        actions = QHBoxLayout()
        actions.addWidget(self.preview_button)
        actions.addStretch(1)
        actions.addWidget(self.run_button)
        actions.addWidget(self.stop_button)

        root.addWidget(QLabel("命令预览"))
        root.addWidget(self.command_preview)
        root.addLayout(actions)
        root.addWidget(QLabel("运行日志"))
        root.addWidget(self.log, 1)

    def connect_signals(self):
        widgets = [
            self.detector_type,
            self.weights.edit,
            self.source,
            self.tracker,
            self.conf,
            self.iou,
            self.imgsz,
            self.device,
            self.project.edit,
            self.run_name,
            self.mot_out.edit,
            self.show_window,
            self.save_mot,
            self.save_txt,
            self.all_sequences,
        ]
        for widget in widgets:
            if hasattr(widget, "textChanged"):
                widget.textChanged.connect(self.refresh_command_preview)
            elif hasattr(widget, "currentTextChanged"):
                widget.currentTextChanged.connect(self.refresh_command_preview)
            elif hasattr(widget, "valueChanged"):
                widget.valueChanged.connect(self.refresh_command_preview)
            elif hasattr(widget, "stateChanged"):
                widget.stateChanged.connect(self.refresh_command_preview)

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频文件",
            str(PROJECT_ROOT),
            "Video files (*.mp4 *.avi *.mov *.mkv *.webm);;All files (*)",
        )
        if path:
            self.source.setText(to_display_path(path))

    def import_video(self):
        self.import_media(UPLOAD_VIDEO_DIR, "选择并导入视频", "Video files (*.mp4 *.avi *.mov *.mkv *.webm);;All files (*)")

    def import_image(self):
        self.import_media(UPLOAD_IMAGE_DIR, "选择并导入图片", "Image files (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;All files (*)")

    def import_media(self, target_dir, title, file_filter):
        path, _ = QFileDialog.getOpenFileName(self, title, str(PROJECT_ROOT), file_filter)
        if not path:
            return
        src = Path(path)
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = target_dir / src.name
        if dst.exists():
            stem, suffix, idx = src.stem, src.suffix, 1
            while dst.exists():
                dst = target_dir / f"{stem}_{idx}{suffix}"
                idx += 1
        try:
            shutil.copy2(src, dst)
        except OSError as exc:
            QMessageBox.critical(self, "导入失败", f"文件复制失败：\n{exc}")
            return
        self.source.setText(to_display_path(dst))
        self.append_log(f"已导入: {dst}")

    def pick_source_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择图片序列或 sequences 文件夹", str(PROJECT_ROOT))
        if path:
            self.source.setText(to_display_path(path))

    def update_defaults(self):
        if self.detector_type.currentText() == "RT-DETR":
            if not self.weights.text() or "yolo" in self.weights.text().lower():
                self.weights.setText("runs/rtdetr_train/visdrone_mot/weights/best.pt")
            self.run_name.setText("rtdetr_bytetrack")
            self.mot_out.setText("runs/rtdetr_track_visdrone/mot_results")
            self.project.setText("runs/rtdetr_track_visdrone")
        else:
            if not self.weights.text() or "rtdetr" in self.weights.text().lower():
                self.weights.setText("yolo26n.pt")
            self.run_name.setText("bytetrack")
            self.mot_out.setText("runs/track_visdrone/mot_results")
            self.project.setText("runs/track_visdrone")
        self.refresh_command_preview()

    def script_name(self):
        if self.detector_type.currentText() == "RT-DETR":
            return "rtdetr_track_demo_mot.py"
        return "track_demo_mot.py"

    def build_command(self):
        command = [
            sys.executable,
            self.script_name(),
            "--weights",
            self.weights.text(),
            "--source",
            self.source.text(),
            "--tracker",
            self.tracker.currentData(),
            "--conf",
            f"{self.conf.value():.3f}",
            "--iou",
            f"{self.iou.value():.3f}",
            "--imgsz",
            str(self.imgsz.value()),
            "--project",
            self.project.text(),
            "--name",
            self.run_name.text().strip() or "track",
        ]
        device = self.device.text().strip()
        if device:
            command.extend(["--device", device])
        if self.show_window.isChecked():
            command.append("--show")
        if self.save_txt.isChecked():
            command.append("--save-txt")
        if self.save_mot.isChecked():
            command.extend(["--save-mot", "--mot-out", self.mot_out.text()])
        if self.all_sequences.isChecked():
            command.append("--all-sequences")
        return command

    def refresh_command_preview(self):
        command = self.build_command()
        self.command_preview.setPlainText(" ".join(f'"{part}"' if " " in part else part for part in command))

    def validate_inputs(self):
        if not self.weights.text():
            QMessageBox.warning(self, "缺少权重", "请选择或填写模型权重文件。")
            return False
        if not self.source.text():
            QMessageBox.warning(self, "缺少输入源", "请选择视频、图片、图片序列、sequences 目录，或填写摄像头编号 0。")
            return False
        if self.save_mot.isChecked() and not self.mot_out.text():
            QMessageBox.warning(self, "缺少 MOT 输出目录", "请填写 MOT txt 输出目录。")
            return False
        return True

    def run_tracking(self):
        if self.process is not None:
            QMessageBox.information(self, "正在运行", "当前已有任务正在运行。")
            return
        if not self.validate_inputs():
            return

        self.stop_video_preview()
        self.preview_label.setText("正在运行，等待生成带框结果...")
        self.preview_status.setText("预览状态：运行中")
        self.log.clear()
        command = self.build_command()
        self.refresh_command_preview()
        self.append_log("工作目录: " + str(PROJECT_ROOT))
        self.append_log("运行命令: " + self.command_preview.toPlainText())
        self.append_log("")

        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(PROJECT_ROOT))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_process_output)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(self.process_error)

        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.preview_poll_timer.start(1200)
        self.process.start(command[0], command[1:])

    def stop_tracking(self):
        if self.process is not None:
            self.append_log("正在停止任务...")
            self.process.kill()

    def read_process_output(self):
        if self.process is None:
            return
        data = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data:
            self.append_log(data.rstrip())

    def process_finished(self, exit_code, exit_status):
        status = "正常结束" if exit_code == 0 and exit_status == QProcess.NormalExit else "异常结束"
        self.append_log("")
        self.append_log(f"任务{status}，退出码: {exit_code}")
        self.process = None
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.preview_poll_timer.stop()
        self.refresh_result_preview(prefer_video=True)

    def process_error(self, error):
        self.append_log(f"进程错误: {error}")

    def append_log(self, text):
        self.log.appendPlainText(text)
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def output_dir_candidates(self):
        project_text = self.project.text().strip()
        run_name = self.run_name.text().strip() or "track"
        project_path = resolve_user_path(project_text) if project_text else PROJECT_ROOT / "runs" / "track_visdrone"
        candidates = []
        if project_path is not None:
            candidates.append(project_path / run_name)
            if not project_path.is_absolute():
                candidates.append(PROJECT_ROOT / "runs" / "detect" / project_path / run_name)
            else:
                try:
                    rel = project_path.relative_to(PROJECT_ROOT)
                    candidates.append(PROJECT_ROOT / "runs" / "detect" / rel / run_name)
                except ValueError:
                    pass

        runs_dir = PROJECT_ROOT / "runs"
        if runs_dir.exists():
            candidates.extend([p for p in runs_dir.rglob(run_name) if p.is_dir()])

        unique = []
        seen = set()
        for item in candidates:
            try:
                key = item.resolve()
            except OSError:
                key = item
            if key not in seen:
                seen.add(key)
                unique.append(item)
        return unique

    def find_result_media(self):
        images, videos = [], []
        for folder in self.output_dir_candidates():
            if not folder.exists():
                continue
            for file in folder.rglob("*"):
                if not file.is_file():
                    continue
                suffix = file.suffix.lower()
                if suffix in IMAGE_SUFFIXES:
                    images.append(file)
                elif suffix in VIDEO_SUFFIXES:
                    videos.append(file)
        images.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        videos.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return images, videos

    def refresh_result_preview(self, prefer_video=False):
        images, videos = self.find_result_media()
        if prefer_video and videos:
            self.start_video_preview(videos[0])
            return
        if images:
            self.stop_video_preview()
            self.show_image_file(images[0])
            return
        if videos:
            self.start_video_preview(videos[0])
            return
        self.preview_status.setText("预览状态：尚未找到结果文件")

    def show_image_file(self, path):
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self.preview_status.setText(f"预览状态：无法读取图片 {path.name}")
            return
        scaled = pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(scaled)
        self.current_preview_file = path
        self.preview_status.setText(f"预览状态：显示图片 {path.name}")

    def start_video_preview(self, path):
        if self.current_preview_file == path and self.video_capture is not None:
            return
        self.stop_video_preview()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self.preview_status.setText(f"预览状态：无法打开视频 {path.name}")
            return
        self.video_capture = cap
        self.current_preview_file = path
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        interval = max(20, int(1000 / fps))
        self.preview_status.setText(f"预览状态：播放视频 {path.name}")
        self.video_timer.start(interval)

    def stop_video_preview(self):
        self.video_timer.stop()
        if self.video_capture is not None:
            self.video_capture.release()
        self.video_capture = None

    def read_video_frame(self):
        if self.video_capture is None:
            return
        ok, frame = self.video_capture.read()
        if not ok:
            self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.video_capture.read()
            if not ok:
                self.stop_video_preview()
                return
        self.show_cv_frame(frame)

    def show_cv_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image).scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(pixmap)

    def open_output_dir(self):
        candidates = [p for p in self.output_dir_candidates() if p.exists()]
        if not candidates:
            QMessageBox.information(self, "未找到目录", "还没有找到结果目录，请先运行一次推理。")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(candidates[0].resolve())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.current_preview_file and self.video_capture is None and self.current_preview_file.suffix.lower() in IMAGE_SUFFIXES:
            self.show_image_file(self.current_preview_file)

    def closeEvent(self, event):
        self.preview_poll_timer.stop()
        self.stop_video_preview()
        if self.process is not None:
            self.process.kill()
        super().closeEvent(event)


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLE)
    window = TrackerWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
