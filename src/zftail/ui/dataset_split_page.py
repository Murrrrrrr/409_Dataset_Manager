"""数据集划分工作台。"""
from pathlib import Path

from PySide6.QtCore import QThread, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QProgressBar, QSpinBox, QTabWidget,
    QTableWidget, QTableWidgetItem, QHeaderView, QVBoxLayout, QWidget,
)
from zftail.services.dataset_splitter import DatasetSplitter, IMAGE_EXTENSIONS, FORMATS


class SplitTask(QThread):
    def __init__(self, operation, arguments, parent=None):
        super().__init__(parent)
        self.operation = operation
        self.arguments = arguments
        self.result = None
        self.error = None

    def run(self):
        try:
            splitter = DatasetSplitter()
            if self.operation == "preview":
                self.result = splitter.build_plan(**self.arguments)
            else:
                self.result = splitter.execute_plan(**self.arguments)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"


class DatasetSplitPage(QDialog):
    """先预览划分，再安全复制图片和原始标注。"""

    def __init__(self, image_folder=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("409数据集管理器 —— 数据集划分")
        self.resize(1080, 780)
        self.setMinimumSize(820, 600)
        self.setModal(False)
        self.setSizeGripEnabled(True)
        self.project_root = Path(__file__).resolve().parents[3]
        self.task = None
        self.plan = None
        self.last_output = None
        self.controls = []
        self.init_ui()
        for edit, name in ((self.labels, "labels.json"),
                           (self.library, "category_library.json")):
            default = self.project_root / "configs" / name
            if default.is_file():
                edit.setText(str(default))
        if image_folder:
            self.set_image_folder(image_folder)
        self.update_controls()

    @property
    def busy(self):
        return self.task is not None

    def path_row(self, form, title, kind="folder", callback=None):
        edit = QLineEdit()
        edit.setReadOnly(kind != "output")
        button = QPushButton("浏览…")
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        form.addRow(title, row)
        self.controls.extend((edit, button))

        def choose():
            path = Path(edit.text()).expanduser() if edit.text() else Path.home()
            start = str(path if path.is_dir() else path.parent)
            if kind in ("folder", "output"):
                value = QFileDialog.getExistingDirectory(self, title, start)
            else:
                pattern = "CSV 文件 (*.csv)" if kind == "csv" else "JSON 文件 (*.json)"
                value, _ = QFileDialog.getOpenFileName(self, title, start, pattern)
            if value:
                if callback:
                    callback(value)
                else:
                    edit.setText(value)
        button.clicked.connect(choose)
        if kind != "output":
            edit.textChanged.connect(self.invalidate_plan)
        return edit, button

    def init_ui(self):
        root = QVBoxLayout(self)
        config = QGroupBox("数据来源")
        form = QFormLayout(config)
        self.images, _ = self.path_row(form, "图片目录", callback=self.set_image_folder)
        self.annotations, _ = self.path_row(form, "标注目录")
        self.format = QComboBox()
        for label, key in (("LabelMe JSON", "labelme_json"),
                           ("YOLO Detection TXT", "yolo_detection"),
                           ("YOLO Segmentation TXT", "yolo_segmentation")):
            self.format.addItem(label, key)
        form.addRow("标注格式", self.format)
        self.controls.append(self.format)
        self.format.currentIndexChanged.connect(self.invalidate_plan)
        self.labels, _ = self.path_row(form, "数据集类别配置", "json")
        self.library, _ = self.path_row(form, "全局类别库", "json")
        root.addWidget(config)

        settings = QGroupBox("划分设置")
        form = QFormLayout(settings)
        ratio_row = QWidget()
        layout = QHBoxLayout(ratio_row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.ratios = {}
        for name, title, default in (("train", "训练集", 70), ("val", "验证集", 20),
                                     ("test", "测试集", 10)):
            spin = QDoubleSpinBox()
            spin.setRange(0, 100)
            spin.setDecimals(1)
            spin.setSuffix(" %")
            spin.setValue(default)
            spin.valueChanged.connect(self.invalidate_plan)
            layout.addWidget(QLabel(title))
            layout.addWidget(spin)
            self.ratios[name] = spin
            self.controls.append(spin)
        layout.addStretch()
        form.addRow("划分比例", ratio_row)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(42)
        self.seed.valueChanged.connect(self.invalidate_plan)
        self.controls.append(self.seed)
        form.addRow("随机种子", self.seed)
        self.mode = QComboBox()
        self.mode.addItem("随机划分（独立图片）", "random")
        self.mode.addItem("按鱼体/实验批次分组", "group")
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.controls.append(self.mode)
        form.addRow("划分方式", self.mode)
        self.group_csv, self.group_button = self.path_row(form, "分组 CSV", "csv")
        self.template = QPushButton("生成分组 CSV 模板")
        self.template.clicked.connect(self.generate_template)
        self.controls.append(self.template)
        form.addRow("", self.template)
        self.review = QComboBox()
        self.review.addItem("排除审核拒绝图片", "exclude_rejected")
        self.review.addItem("仅审核通过图片", "approved_only")
        self.review.addItem("不筛选审核状态", "all")
        self.review.currentIndexChanged.connect(self.invalidate_plan)
        self.controls.append(self.review)
        form.addRow("人工审核", self.review)
        self.missing = QCheckBox("保留缺少标注文件的图片（须先人工确认）")
        self.missing.toggled.connect(self.invalidate_plan)
        self.controls.append(self.missing)
        form.addRow("缺少标注", self.missing)
        self.output, _ = self.path_row(form, "输出目录", "output")
        root.addWidget(settings)

        action_row = QHBoxLayout()
        self.preview_button = QPushButton("预览划分")
        self.execute_button = QPushButton("执行划分")
        self.open_button = QPushButton("打开结果目录")
        for b, slot in ((self.preview_button, self.start_preview),
                        (self.execute_button, self.start_execute),
                        (self.open_button, self.open_output)):
            b.clicked.connect(slot)
            action_row.addWidget(b)
        action_row.addStretch()
        root.addLayout(action_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        root.addWidget(self.progress)
        self.status = QLabel("设置目录和比例后，先预览划分。")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.tabs = QTabWidget()
        self.summary = self.make_table(
            ["子集", "目标比例", "实际比例", "图片量", "标注文件",
             "空标注", "缺标注", "分组数"])
        self.details = self.make_table(["图片", "标注", "审核状态", "分组 ID", "子集"])
        self.issues = self.make_table(["文件", "问题/排除原因"])
        for table, title in ((self.summary, "划分预览"), (self.details, "每张图片归属"),
                             (self.issues, "扫描问题")):
            self.tabs.addTab(table, title)
        root.addWidget(self.tabs, 1)

    @staticmethod
    def make_table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return table

    @staticmethod
    def fill_table(table, rows):
        table.setUpdatesEnabled(False)
        try:
            table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    item = QTableWidgetItem(str(value))
                    item.setToolTip(str(value))
                    table.setItem(i, j, item)
        finally:
            table.setUpdatesEnabled(True)

    def invalidate_plan(self, *args):
        self.plan = None
        if hasattr(self, "summary"):
            for table in (self.summary, self.details, self.issues):
                table.setRowCount(0)
            self.status.setText("参数已改变，请重新预览。")
            self.update_controls()

    def update_controls(self):
        if not hasattr(self, "execute_button"):
            return
        for control in self.controls:
            control.setEnabled(not self.busy)
        is_group = self.mode.currentData() == "group"
        self.group_csv.setEnabled(not self.busy and is_group)
        self.group_button.setEnabled(not self.busy and is_group)
        self.template.setEnabled(not self.busy and bool(self.images.text()))
        self.preview_button.setEnabled(not self.busy)
        self.execute_button.setEnabled(not self.busy and self.plan is not None)
        self.open_button.setEnabled(not self.busy and self.last_output is not None)
        self.progress.setVisible(self.busy)

    def mode_changed(self, *args):
        self.invalidate_plan()

    def set_image_folder(self, folder):
        if self.busy or not folder:
            return
        p = Path(folder).expanduser().resolve()
        if not p.is_dir() or self.images.text() == str(p):
            return
        self.images.setText(str(p))
        ext = FORMATS[self.format.currentData()]
        stems = {x.stem.casefold() for x in p.iterdir()
                 if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS}
        candidates = [p, p.parent / "annotations" / "labelme",
                      p.parent / "annotations", p.parent / "labels",
                      p.parent / "annotation"]
        guess = next((d for d in candidates if d.is_dir() and any(
            x.is_file() and x.suffix.lower() == ext and x.stem.casefold() in stems
            for x in d.iterdir())), None)
        self.annotations.setText(str(guess) if guess else "")
        self.output.setText(str(p.parent / "exports" / "dataset_split"))
        self.update_controls()

    def generate_template(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "生成分组模板", str(Path(self.images.text()).parent / "image_groups.csv"),
            "CSV 文件 (*.csv)")
        if not path:
            return
        try:
            DatasetSplitter.write_group_template(self.images.text(), path)
        except Exception as e:
            QMessageBox.warning(self, "生成失败", str(e))
            return
        self.mode.setCurrentIndex(self.mode.findData("group"))
        self.group_csv.setText(path)
        QMessageBox.information(self, "模板已生成",
                                "请填写 group_id：同一鱼体或同一实验批次的图片使用相同 ID。保存后再预览。")

    def start_preview(self):
        if self.busy:
            return
        if not all(edit.text().strip() for edit in
                   (self.images, self.annotations, self.labels, self.library)):
            QMessageBox.warning(self, "缺少配置", "请填写图片、标注及两个类别配置路径。")
            return
        args = dict(image_folder=self.images.text(), annotation_folder=self.annotations.text(),
                    annotation_format=self.format.currentData(),
                    ratios={key: spin.value() for key, spin in self.ratios.items()},
                    seed=self.seed.value(), mode=self.mode.currentData(),
                    group_csv=self.group_csv.text(), review_filter=self.review.currentData(),
                    include_missing=self.missing.isChecked(), labels_path=self.labels.text(),
                    category_library_path=self.library.text())
        self.invalidate_plan()
        self.launch("preview", args)

    def start_execute(self):
        if self.busy or not self.plan:
            return
        if not self.output.text().strip():
            QMessageBox.warning(self, "缺少路径", "请选择输出目录。")
            return
        if any(x.annotation is None for x in self.plan.items):
            answer = QMessageBox.question(
                self, "确认缺标注图片",
                "当前方案包含缺少标注文件的图片。只有确认其中没有待标注的目标时，才能作为背景样本使用。"
                "本步骤不会自动生成空标注。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.launch("execute", dict(plan=self.plan, output_dir=self.output.text()))

    def launch(self, operation, args):
        self.task = SplitTask(operation, args, self)
        self.task.finished.connect(self.task_finished)
        self.status.setText("正在扫描及生成预览……" if operation == "preview" else "正在复制并验证文件……")
        self.update_controls()
        self.task.start()

    def task_finished(self):
        task = self.task
        self.task = None
        try:
            if task.error:
                self.status.setText("任务失败：" + task.error)
                QMessageBox.warning(self, "任务失败", task.error)
            elif task.operation == "preview":
                self.show_plan(task.result)
            else:
                self.last_output = task.result.parent.parent
                self.status.setText("划分完成：" + str(self.last_output))
                QMessageBox.information(self, "划分完成",
                                        "原始文件未修改。划分清单：\n" + str(task.result))
        finally:
            task.deleteLater()
            self.update_controls()

    def show_plan(self, plan):
        self.plan = plan
        self.fill_table(self.summary, [
            [name, f"{s['target']:.1f}%", f"{s['actual']:.1f}%",
             s["images"], s["annotations"], s["empty_annotations"], s["missing"],
             s["groups"] if plan.mode == "group" else "—"]
            for name, s in plan.preview().items()])
        self.fill_table(self.details, [
            [x.image.name, x.annotation.name if x.annotation else "—",
             x.review_status, x.group_id if plan.mode == "group" else "—", x.split]
            for x in plan.items])
        self.fill_table(self.issues, [[x["file"], x["reason"]] for x in plan.issues])
        self.tabs.setCurrentIndex(0)
        self.status.setText(f"预览完成：原始图片 {plan.source_count} 张，"
                            f"纳入 {len(plan.items)} 张，排除 {plan.source_count-len(plan.items)} 张。"
                            "请检查扫描问题和实际比例后执行。")

    def open_output(self):
        if self.last_output and self.last_output.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_output)))

    def closeEvent(self, event):
        if self.busy:
            QMessageBox.warning(self, "任务进行中", "请等待划分任务结束后再关闭。")
            event.ignore()
        else:
            super().closeEvent(event)
