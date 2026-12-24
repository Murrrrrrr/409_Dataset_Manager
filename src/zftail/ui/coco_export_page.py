
import csv
from pathlib import Path

from PySide6.QtCore import (
    Qt,
    QObject,
    QThread,
    Signal,
    Slot,
    QUrl,
)

from PySide6.QtGui import QDesktopServices

from PySide6.QtWidgets import (
    QDialog,
    QWidget,
    QLabel,
    QPushButton,
    QLineEdit,
    QFileDialog,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QComboBox,
    QCheckBox,
    QProgressBar,
    QGridLayout,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
)

from zftail.services.dataset_exporter import (
    DatasetExporter,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class CocoExportWorker(QObject):
    """在后台线程执行 COCO 数据集导出。"""

    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        image_folder,
        annotation_folder,
        labels_path,
        category_library_path,
        output_dir,
        annotation_format,
        include_unannotated,
        copy_images,
    ):
        super().__init__()

        self.image_folder = image_folder
        self.annotation_folder = annotation_folder
        self.labels_path = labels_path
        self.category_library_path = category_library_path
        self.output_dir = output_dir
        self.annotation_format = annotation_format
        self.include_unannotated = include_unannotated
        self.copy_images = copy_images

    @Slot()
    def run(self):

        try:

            exporter = DatasetExporter(
                labels_path=self.labels_path,
                category_library_path=self.category_library_path,
            )

            result = exporter.export_dataset(
                image_folder=self.image_folder,
                output_dir=self.output_dir,
                annotation_folder=self.annotation_folder,
                annotation_format=self.annotation_format,
                include_unannotated=self.include_unannotated,
                copy_images=self.copy_images,
            )

            self.completed.emit(result)

        except Exception as error:

            self.failed.emit(
                f"{type(error).__name__}: {error}"
            )


class CocoExportPage(QDialog):
    """ZFTail Studio COCO 数据集导出工作台。"""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle(
            "COCO 格式导出"
        )

        self.setMinimumSize(900, 650)
        self.resize(1120, 820)

        self.setWindowModality(
            Qt.WindowModality.NonModal
        )

        self.project_root = Path(__file__).resolve().parents[3]

        self._thread = None
        self._worker = None

        self._pending_result = None
        self._pending_error = None

        self._last_result = None

        self._auto_output = False

        self.stat_labels = {}

        self.init_ui()
        self.load_default_config()

    # ==================================================
    # 1. 界面初始化
    # ==================================================

    def init_ui(self):

        main_layout = QVBoxLayout(self)

        main_layout.setContentsMargins(
            12, 12, 12, 12
        )

        main_layout.setSpacing(10)

        # ----------------------------------------------
        # 导出配置区域
        # ----------------------------------------------

        config_group = QGroupBox("COCO 导出配置")

        config_layout = QFormLayout(config_group)

        config_layout.setSpacing(10)

        # 图片目录

        self.image_folder_edit = QLineEdit()
        self.image_folder_edit.setReadOnly(True)
        self.image_folder_edit.setPlaceholderText(
            "请选择原始图片文件夹"
        )

        self.image_folder_button = QPushButton(
            "浏览..."
        )

        self.image_folder_button.clicked.connect(
            self.select_image_folder
        )

        config_layout.addRow(
            "图片目录：",
            self.make_path_widget(
                self.image_folder_edit,
                self.image_folder_button,
            )
        )

        # 标注目录

        self.annotation_folder_edit = QLineEdit()
        self.annotation_folder_edit.setReadOnly(True)
        self.annotation_folder_edit.setPlaceholderText(
            "请选择对应的标注文件夹"
        )

        self.annotation_folder_button = QPushButton(
            "浏览..."
        )

        self.annotation_folder_button.clicked.connect(
            self.select_annotation_folder
        )

        config_layout.addRow(
            "标注目录：",
            self.make_path_widget(
                self.annotation_folder_edit,
                self.annotation_folder_button,
            )
        )

        # 标注格式

        self.format_combo = QComboBox()

        self.format_combo.addItem(
            "LabelMe JSON",
            "labelme_json",
        )

        self.format_combo.addItem(
            "YOLO Detection TXT",
            "yolo_detection",
        )

        self.format_combo.addItem(
            "YOLO Segmentation TXT",
            "yolo_segmentation",
        )

        self.format_combo.currentIndexChanged.connect(
            self.on_format_changed
        )

        config_layout.addRow(
            "标注格式：",
            self.format_combo,
        )

        # 数据集类别映射

        self.labels_path_edit = QLineEdit()
        self.labels_path_edit.setReadOnly(True)
        self.labels_path_edit.setPlaceholderText(
            "请选择当前数据集的 labels.json"
        )

        self.labels_button = QPushButton(
            "浏览..."
        )

        self.labels_button.clicked.connect(
            self.select_labels_file
        )

        config_layout.addRow(
            "数据集类别映射：",
            self.make_path_widget(
                self.labels_path_edit,
                self.labels_button,
            )
        )

        # 软件级全局类别库

        self.category_library_edit = QLineEdit()
        self.category_library_edit.setReadOnly(True)
        self.category_library_edit.setPlaceholderText(
            "请选择 category_library.json"
        )

        self.category_library_button = QPushButton(
            "浏览..."
        )

        self.category_library_button.clicked.connect(
            self.select_category_library
        )

        config_layout.addRow(
            "全局类别库：",
            self.make_path_widget(
                self.category_library_edit,
                self.category_library_button,
            )
        )

        # 输出目录

        self.output_dir_edit = QLineEdit()

        self.output_dir_edit.setPlaceholderText(
            "请输入或选择 COCO 输出目录"
        )

        self.output_dir_edit.textEdited.connect(
            self.on_output_path_edited
        )

        self.output_dir_button = QPushButton(
            "浏览..."
        )

        self.output_dir_button.clicked.connect(
            self.select_output_folder
        )

        config_layout.addRow(
            "导出目录：",
            self.make_path_widget(
                self.output_dir_edit,
                self.output_dir_button,
            )
        )

        main_layout.addWidget(config_group)

        # ----------------------------------------------
        # 格式说明
        # ----------------------------------------------

        self.format_hint = QLabel()

        self.format_hint.setWordWrap(True)

        self.format_hint.setStyleSheet(
            """
            QLabel {
                color: #666666;
                padding: 5px;
                background-color: #f5f5f5;
                border-radius: 4px;
            }
            """
        )

        main_layout.addWidget(self.format_hint)

        # ----------------------------------------------
        # 导出选项
        # ----------------------------------------------

        option_group = QGroupBox("导出选项")

        option_layout = QHBoxLayout(option_group)

        self.include_unannotated_checkbox = QCheckBox(
            "包含无标注图片（负样本）"
        )

        self.include_unannotated_checkbox.setChecked(
            False
        )

        self.copy_images_checkbox = QCheckBox(
            "复制原始图片到 COCO 输出目录"
        )

        self.copy_images_checkbox.setChecked(
            True
        )

        option_layout.addWidget(
            self.include_unannotated_checkbox
        )

        option_layout.addWidget(
            self.copy_images_checkbox
        )

        option_layout.addStretch()

        main_layout.addWidget(option_group)

        # ----------------------------------------------
        # 导出操作
        # ----------------------------------------------

        operation_layout = QHBoxLayout()

        self.export_button = QPushButton(
            "开始 COCO 导出"
        )

        self.export_button.setMinimumHeight(38)

        self.export_button.clicked.connect(
            self.start_export
        )

        operation_layout.addWidget(
            self.export_button
        )

        operation_layout.addStretch()

        main_layout.addLayout(operation_layout)

        # ----------------------------------------------
        # 进度区域
        # ----------------------------------------------

        self.progress_bar = QProgressBar()

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.hide()

        main_layout.addWidget(
            self.progress_bar
        )

        self.status_label = QLabel(
            "请选择图片、标注和类别配置文件。"
        )

        self.status_label.setWordWrap(True)

        main_layout.addWidget(
            self.status_label
        )

        # ----------------------------------------------
        # 统计结果
        # ----------------------------------------------

        result_group = QGroupBox("导出统计结果")

        result_layout = QGridLayout(result_group)

        statistics = [
            ("image_count", "成功导出图片"),
            ("annotation_count", "成功导出标注"),
            ("category_count", "类别数量"),
            ("skipped_images", "跳过图片"),
            ("skipped_annotations", "跳过标注对象"),
            ("invalid_annotations", "异常标注文件"),
            ("orphan_annotation_files", "孤立标注文件"),
        ]

        for index, (key, title) in enumerate(
            statistics
        ):

            card = QGroupBox(title)

            card_layout = QVBoxLayout(card)

            value_label = QLabel("—")

            value_label.setAlignment(
                Qt.AlignmentFlag.AlignCenter
            )

            value_label.setStyleSheet(
                """
                QLabel {
                    font-size: 21px;
                    font-weight: bold;
                    color: #2878b5;
                    padding: 5px;
                }
                """
            )

            card_layout.addWidget(
                value_label
            )

            self.stat_labels[key] = value_label

            row = index // 4
            column = index % 4

            result_layout.addWidget(
                card,
                row,
                column,
            )

        main_layout.addWidget(
            result_group
        )

        # ----------------------------------------------
        # 异常报告
        # ----------------------------------------------

        issue_group = QGroupBox(
            "导出异常与警告"
        )

        issue_layout = QVBoxLayout(issue_group)

        self.issue_table = QTableWidget()

        self.issue_table.setColumnCount(5)

        self.issue_table.setHorizontalHeaderLabels([
            "级别",
            "异常代码",
            "标注文件",
            "对应图片",
            "异常详情",
        ])

        self.issue_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.issue_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        self.issue_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )

        self.issue_table.setAlternatingRowColors(
            True
        )

        self.issue_table.setWordWrap(True)

        header = self.issue_table.horizontalHeader()

        header.setSectionResizeMode(
            0,
            QHeaderView.ResizeMode.ResizeToContents,
        )

        header.setSectionResizeMode(
            1,
            QHeaderView.ResizeMode.ResizeToContents,
        )

        header.setSectionResizeMode(
            2,
            QHeaderView.ResizeMode.ResizeToContents,
        )

        header.setSectionResizeMode(
            3,
            QHeaderView.ResizeMode.ResizeToContents,
        )

        header.setSectionResizeMode(
            4,
            QHeaderView.ResizeMode.Stretch,
        )

        issue_layout.addWidget(
            self.issue_table
        )

        main_layout.addWidget(
            issue_group,
            1,
        )

        # ----------------------------------------------
        # 结果操作按钮
        # ----------------------------------------------

        bottom_layout = QHBoxLayout()

        self.open_json_button = QPushButton(
            "打开 instances.json"
        )

        self.open_output_button = QPushButton(
            "打开导出目录"
        )

        self.export_issues_button = QPushButton(
            "导出异常报告 CSV"
        )

        self.open_json_button.clicked.connect(
            self.open_instances_json
        )

        self.open_output_button.clicked.connect(
            self.open_output_directory
        )

        self.export_issues_button.clicked.connect(
            self.export_issues_csv
        )

        self.open_json_button.setEnabled(False)
        self.open_output_button.setEnabled(False)
        self.export_issues_button.setEnabled(False)

        bottom_layout.addWidget(
            self.open_json_button
        )

        bottom_layout.addWidget(
            self.open_output_button
        )

        bottom_layout.addWidget(
            self.export_issues_button
        )

        bottom_layout.addStretch()

        main_layout.addLayout(
            bottom_layout
        )

        # 所有需要在导出过程中禁用的控件

        self.input_controls = [
            self.image_folder_button,
            self.annotation_folder_button,
            self.labels_button,
            self.category_library_button,
            self.output_dir_button,
            self.image_folder_edit,
            self.annotation_folder_edit,
            self.labels_path_edit,
            self.category_library_edit,
            self.output_dir_edit,
            self.format_combo,
            self.include_unannotated_checkbox,
            self.copy_images_checkbox,
        ]

        self.on_format_changed()

    # ==================================================
    # 2. 通用路径控件
    # ==================================================

    @staticmethod
    def make_path_widget(edit, button):

        widget = QWidget()

        layout = QHBoxLayout(widget)

        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(edit, 1)
        layout.addWidget(button)

        return widget

    def load_default_config(self):

        default_library = (
            self.project_root
            / "configs"
            / "category_library.json"
        )

        if default_library.is_file():

            self.category_library_edit.setText(
                str(default_library)
            )

    @staticmethod
    def dialog_start_path(edit):

        text = edit.text().strip()

        if text:

            path = Path(text).expanduser()

            if path.is_dir():
                return str(path)

            if path.parent.is_dir():
                return str(path.parent)

        return str(Path.home())

    # ==================================================
    # 3. 路径选择
    # ==================================================

    def select_image_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择原始图片文件夹",
            str(Path.home()),
        )

        if not folder:
            return

        self.image_folder_edit.setText(folder)

        self.clear_previous_result()

        if (
            not self.output_dir_edit.text().strip()
            or self._auto_output
        ):
            self.set_suggested_output()

    def select_annotation_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择标注文件夹",
            self.dialog_start_path(
                self.annotation_folder_edit
            ),
        )

        if not folder:
            return

        self.annotation_folder_edit.setText(folder)

        self.clear_previous_result()

    def select_labels_file(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择数据集类别映射文件",
            self.dialog_start_path(
                self.labels_path_edit
            ),
            "JSON 文件 (*.json)",
        )

        if not file_path:
            return

        self.labels_path_edit.setText(file_path)

        self.clear_previous_result()

    def select_category_library(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择软件级全局类别库",
            self.dialog_start_path(
                self.category_library_edit
            ),
            "JSON 文件 (*.json)",
        )

        if not file_path:
            return

        self.category_library_edit.setText(
            file_path
        )

        self.clear_previous_result()

    def select_output_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择 COCO 导出目录",
            self.dialog_start_path(
                self.output_dir_edit
            ),
        )

        if not folder:
            return

        self.output_dir_edit.setText(folder)

        self._auto_output = False

        self.clear_previous_result()

    # ==================================================
    # 4. 导出目录建议
    # ==================================================

    def set_suggested_output(self):

        image_text = self.image_folder_edit.text().strip()

        if not image_text:
            return

        format_name = self.format_combo.currentData()

        folder_names = {
            "labelme_json": "coco_labelme",
            "yolo_detection": "coco_detection",
            "yolo_segmentation": "coco_segmentation",
        }

        output_name = folder_names[format_name]

        image_folder = Path(image_text).expanduser()

        suggested = (
            image_folder.parent
            / "exports"
            / output_name
        )

        self.output_dir_edit.setText(
            str(suggested)
        )

        self._auto_output = True

    def on_output_path_edited(self, text):

        self._auto_output = False

        self.clear_previous_result()

    # ==================================================
    # 5. 格式切换
    # ==================================================

    def on_format_changed(self, *args):

        format_name = self.format_combo.currentData()

        hints = {
            "labelme_json": (
                "LabelMe JSON：请选择存放同名 JSON 文件的目录。"
                "图片与 JSON 根据文件名 stem 匹配。"
            ),

            "yolo_detection": (
                "YOLO Detection：请选择 Detection TXT 目录。"
                "TXT 中使用归一化中心坐标和宽高。"
            ),

            "yolo_segmentation": (
                "YOLO Segmentation：请选择 Segmentation TXT 目录。"
                "TXT 中使用归一化 Polygon 坐标。"
            ),
        }

        self.format_hint.setText(
            hints.get(format_name, "")
        )

        if self._auto_output:
            self.set_suggested_output()

        self.clear_previous_result()

    # ==================================================
    # 6. 清除旧结果
    # ==================================================

    def clear_previous_result(self):

        self._last_result = None

        for label in self.stat_labels.values():
            label.setText("—")

        self.issue_table.setRowCount(0)

        self.open_json_button.setEnabled(False)
        self.open_output_button.setEnabled(False)
        self.export_issues_button.setEnabled(False)

        if self._thread is None:
            self.status_label.setText(
                "配置已更新，准备重新导出。"
            )

    # ==================================================
    # 7. 导出前检查
    # ==================================================

    @staticmethod
    def is_inside(child, parent):

        child = child.resolve()
        parent = parent.resolve()

        return (
            child == parent
            or parent in child.parents
        )

    def validate_inputs(self):

        image_text = self.image_folder_edit.text().strip()
        annotation_text = self.annotation_folder_edit.text().strip()
        labels_text = self.labels_path_edit.text().strip()
        library_text = self.category_library_edit.text().strip()
        output_text = self.output_dir_edit.text().strip()

        required = [
            (image_text, "图片文件夹"),
            (annotation_text, "标注文件夹"),
            (labels_text, "数据集类别映射文件"),
            (library_text, "全局类别库"),
            (output_text, "COCO 输出目录"),
        ]

        for value, name in required:

            if not value:

                QMessageBox.warning(
                    self,
                    "缺少配置",
                    f"请先选择{name}。",
                )

                return None

        image_folder = Path(image_text).expanduser()
        annotation_folder = Path(annotation_text).expanduser()
        labels_path = Path(labels_text).expanduser()
        library_path = Path(library_text).expanduser()
        output_dir = Path(output_text).expanduser()

        if not image_folder.is_dir():

            QMessageBox.warning(
                self,
                "路径错误",
                "图片文件夹不存在。",
            )

            return None

        if not annotation_folder.is_dir():

            QMessageBox.warning(
                self,
                "路径错误",
                "标注文件夹不存在。",
            )

            return None

        if not labels_path.is_file():

            QMessageBox.warning(
                self,
                "路径错误",
                "数据集类别映射文件不存在。",
            )

            return None

        if not library_path.is_file():

            QMessageBox.warning(
                self,
                "路径错误",
                "软件级全局类别库不存在。",
            )

            return None

        if (
            self.is_inside(output_dir, image_folder)
            or self.is_inside(output_dir, annotation_folder)
        ):

            QMessageBox.warning(
                self,
                "输出目录错误",
                "COCO 输出目录不能位于原始图片目录或标注目录内部。\n"
                "建议将输出目录设置在数据集根目录下的 exports 文件夹中。",
            )

            return None

        if (
            self.copy_images_checkbox.isChecked()
            and (output_dir / "images").resolve()
            == image_folder.resolve()
        ):

            QMessageBox.warning(
                self,
                "输出目录冲突",
                "当前输出目录的 images 子目录与原始图片目录相同。\n"
                "请另选一个 COCO 输出目录。",
            )

            return None

        image_paths = [
            path
            for path in image_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not image_paths:

            QMessageBox.warning(
                self,
                "没有图片",
                "所选图片文件夹中没有 JPG、JPEG 或 PNG 图片。",
            )

            return None

        return {
            "image_folder": image_folder,
            "annotation_folder": annotation_folder,
            "labels_path": labels_path,
            "category_library_path": library_path,
            "output_dir": output_dir,
        }

    # ==================================================
    # 8. 开始导出
    # ==================================================

    def start_export(self):

        if self._thread is not None:
            return

        paths = self.validate_inputs()

        if paths is None:
            return

        output_dir = paths["output_dir"]

        existing_json = output_dir / "instances.json"

        if existing_json.exists():

            answer = QMessageBox.question(
                self,
                "确认覆盖",
                "当前输出目录已经存在 instances.json。\n\n"
                "继续导出将覆盖现有 COCO JSON 和同名图片文件；"
                "不会自动删除旧输出目录中的其他文件。\n\n"
                "是否继续？",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

        self._pending_result = None
        self._pending_error = None

        self.clear_previous_result()

        annotation_format = self.format_combo.currentData()

        self.status_label.setText(
            "正在后台执行 COCO 导出，请稍候……"
        )

        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()

        self.set_busy(True)

        self._thread = QThread(self)

        self._worker = CocoExportWorker(
            image_folder=paths["image_folder"],
            annotation_folder=paths["annotation_folder"],
            labels_path=paths["labels_path"],
            category_library_path=paths["category_library_path"],
            output_dir=paths["output_dir"],
            annotation_format=annotation_format,
            include_unannotated=(
                self.include_unannotated_checkbox.isChecked()
            ),
            copy_images=(
                self.copy_images_checkbox.isChecked()
            ),
        )

        self._worker.moveToThread(
            self._thread
        )

        self._thread.started.connect(
            self._worker.run
        )

        self._worker.completed.connect(
            self.on_export_completed
        )

        self._worker.failed.connect(
            self.on_export_failed
        )

        self._thread.finished.connect(
            self._worker.deleteLater
        )

        self._thread.finished.connect(
            self.on_thread_finished
        )

        self._thread.finished.connect(
            self._thread.deleteLater
        )

        self._thread.start()

    # ==================================================
    # 9. 后台线程结果
    # ==================================================

    @Slot(object)
    def on_export_completed(self, result):

        self._pending_result = result

        if self._thread is not None:
            self._thread.quit()

    @Slot(str)
    def on_export_failed(self, message):

        self._pending_error = message

        if self._thread is not None:
            self._thread.quit()

    @Slot()
    def on_thread_finished(self):

        self._thread = None
        self._worker = None

        self.progress_bar.hide()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.set_busy(False)

        if self._pending_error:

            self.status_label.setText(
                "COCO 导出失败。"
            )

            QMessageBox.critical(
                self,
                "导出失败",
                self._pending_error,
            )

            self._pending_error = None
            return

        if self._pending_result is not None:

            self.show_export_result(
                self._pending_result
            )

            self._pending_result = None

    # ==================================================
    # 10. 界面忙碌状态
    # ==================================================

    def set_busy(self, busy):

        for widget in self.input_controls:
            widget.setEnabled(not busy)

        self.export_button.setEnabled(
            not busy
        )

        self.open_json_button.setEnabled(
            not busy and self._last_result is not None
        )

        self.open_output_button.setEnabled(
            not busy and self._last_result is not None
        )

        self.export_issues_button.setEnabled(
            not busy
            and self._last_result is not None
            and bool(self._last_result.get("issues", []))
        )

    # ==================================================
    # 11. 展示导出结果
    # ==================================================

    def show_export_result(self, result):

        self._last_result = result

        statistic_keys = [
            "image_count",
            "annotation_count",
            "category_count",
            "skipped_images",
            "skipped_annotations",
            "invalid_annotations",
            "orphan_annotation_files",
        ]

        for key in statistic_keys:

            self.stat_labels[key].setText(
                str(result.get(key, 0))
            )

        issues = result.get("issues", [])

        self.issue_table.setRowCount(
            len(issues)
        )

        for row, issue in enumerate(issues):

            values = [
                issue.get("level", ""),
                issue.get("code", ""),
                issue.get("file") or "-",
                issue.get("image") or "-",
                issue.get("message", ""),
            ]

            for column, value in enumerate(values):

                item = QTableWidgetItem(
                    str(value)
                )

                item.setToolTip(
                    str(value)
                )

                self.issue_table.setItem(
                    row,
                    column,
                    item,
                )

        self.open_json_button.setEnabled(
            True
        )

        self.open_output_button.setEnabled(
            True
        )

        self.export_issues_button.setEnabled(
            bool(issues)
        )

        output_dir = result["output_dir"]

        self.status_label.setText(
            "COCO 导出完成！\n"
            f"输出目录：{output_dir}\n"
            f"实例文件：{result['json_path']}\n"
            f"异常与警告：{len(issues)} 项"
        )

        QMessageBox.information(
            self,
            "导出完成",
            "COCO 数据集导出成功！\n\n"
            f"图片数量：{result['image_count']}\n"
            f"标注数量：{result['annotation_count']}\n"
            f"类别数量：{result['category_count']}\n"
            f"跳过图片：{result['skipped_images']}\n"
            f"异常与警告：{len(issues)} 项\n\n"
            f"输出位置：\n{output_dir}",
        )

    # ==================================================
    # 12. 打开 COCO JSON
    # ==================================================

    def open_instances_json(self):

        if self._last_result is None:
            return

        path = Path(
            self._last_result["json_path"]
        )

        if not path.is_file():

            QMessageBox.warning(
                self,
                "文件不存在",
                str(path),
            )

            return

        QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(path))
        )

    # ==================================================
    # 13. 打开输出目录
    # ==================================================

    def open_output_directory(self):

        if self._last_result is None:
            return

        path = Path(
            self._last_result["output_dir"]
        )

        if not path.is_dir():

            QMessageBox.warning(
                self,
                "目录不存在",
                str(path),
            )

            return

        QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(path))
        )

    # ==================================================
    # 14. 导出异常报告 CSV
    # ==================================================

    def export_issues_csv(self):

        if self._last_result is None:
            return

        issues = self._last_result.get(
            "issues",
            []
        )

        if not issues:

            QMessageBox.information(
                self,
                "提示",
                "本次导出没有异常或警告记录。",
            )

            return

        output_dir = Path(
            self._last_result["output_dir"]
        )

        default_path = (
            output_dir / "export_issues.csv"
        )

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存 COCO 导出异常报告",
            str(default_path),
            "CSV 文件 (*.csv)",
        )

        if not file_path:
            return

        try:

            with Path(file_path).open(
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as file:

                fieldnames = [
                    "level",
                    "code",
                    "file",
                    "image",
                    "message",
                ]

                writer = csv.DictWriter(
                    file,
                    fieldnames=fieldnames,
                )

                writer.writeheader()

                for issue in issues:

                    writer.writerow({
                        key: issue.get(key, "")
                        for key in fieldnames
                    })

        except OSError as error:

            QMessageBox.critical(
                self,
                "保存失败",
                str(error),
            )

            return

        QMessageBox.information(
            self,
            "保存成功",
            f"异常报告已保存：\n{file_path}",
        )

    # ==================================================
    # 15. 窗口关闭保护
    # ==================================================

    def closeEvent(self, event):

        if (
            self._thread is not None
            and self._thread.isRunning()
        ):

            QMessageBox.warning(
                self,
                "任务正在运行",
                "当前 COCO 导出任务尚未完成。\n"
                "请等待导出结束后再关闭窗口。",
            )

            event.ignore()
            return

        event.accept()
