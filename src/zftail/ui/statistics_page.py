
from pathlib import Path

from PySide6.QtCore import (
    Qt,
    QObject,
    QThread,
    Signal,
    Slot,
)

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
    QProgressBar,
    QGridLayout,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QTabWidget,
)

from zftail.services.dataset_statistics import (
    DatasetStatisticsService,
)


class DatasetStatisticsWorker(QObject):
    """在后台线程执行数据集统计。"""

    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        image_folder,
        annotation_folder,
        labels_path,
        category_library_path,
        annotation_format,
    ):
        super().__init__()

        self.image_folder = image_folder
        self.annotation_folder = annotation_folder
        self.labels_path = labels_path
        self.category_library_path = category_library_path
        self.annotation_format = annotation_format

    @Slot()
    def run(self):

        try:

            service = DatasetStatisticsService(
                labels_path=self.labels_path,
                category_library_path=self.category_library_path,
            )

            result = service.analyze(
                image_folder=self.image_folder,
                annotation_folder=self.annotation_folder,
                annotation_format=self.annotation_format,
            )

            self.completed.emit(result)

        except Exception as error:

            self.failed.emit(
                f"{type(error).__name__}: {error}"
            )


class DatasetStatisticsPage(QDialog):
    """ZFTail Studio 数据集统计工作台。"""

    def __init__(self, image_folder=None, parent=None):

        super().__init__(parent)

        self.setWindowTitle(
            "数据集统计"
        )

        self.setMinimumSize(950, 680)
        self.resize(1180, 820)
        self.setModal(False)

        self.project_root = (
            Path(__file__).resolve().parents[3]
        )

        self._thread = None
        self._worker = None

        self._pending_result = None
        self._pending_error = None

        self._last_result = None

        self.stat_labels = {}

        self.init_ui()
        self.load_default_config()

        if image_folder is not None:
            self.set_image_folder(image_folder)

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
        # 数据集配置
        # ----------------------------------------------

        config_group = QGroupBox("数据集配置")

        config_layout = QFormLayout(config_group)

        config_layout.setSpacing(9)

        # 图片目录

        self.image_folder_edit = QLineEdit()
        self.image_folder_edit.setReadOnly(True)
        self.image_folder_edit.setPlaceholderText(
            "请选择原始图片文件夹"
        )

        self.image_folder_button = QPushButton("浏览...")
        self.image_folder_button.clicked.connect(
            self.select_image_folder
        )

        config_layout.addRow(
            "图片目录：",
            self.make_path_widget(
                self.image_folder_edit,
                self.image_folder_button,
            ),
        )

        # 标注目录

        self.annotation_folder_edit = QLineEdit()
        self.annotation_folder_edit.setReadOnly(True)
        self.annotation_folder_edit.setPlaceholderText(
            "请选择 JSON 或 TXT 标注文件夹"
        )

        self.annotation_folder_button = QPushButton("浏览...")
        self.annotation_folder_button.clicked.connect(
            self.select_annotation_folder
        )

        config_layout.addRow(
            "标注目录：",
            self.make_path_widget(
                self.annotation_folder_edit,
                self.annotation_folder_button,
            ),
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
            self.clear_previous_result
        )

        config_layout.addRow(
            "标注格式：",
            self.format_combo,
        )

        # 数据集类别映射

        self.labels_path_edit = QLineEdit()
        self.labels_path_edit.setReadOnly(True)
        self.labels_path_edit.setPlaceholderText(
            "请选择 labels.json"
        )

        self.labels_button = QPushButton("浏览...")
        self.labels_button.clicked.connect(
            self.select_labels_file
        )

        config_layout.addRow(
            "数据集类别配置：",
            self.make_path_widget(
                self.labels_path_edit,
                self.labels_button,
            ),
        )

        # 全局类别库

        self.category_library_edit = QLineEdit()
        self.category_library_edit.setReadOnly(True)
        self.category_library_edit.setPlaceholderText(
            "请选择 category_library.json"
        )

        self.category_library_button = QPushButton("浏览...")
        self.category_library_button.clicked.connect(
            self.select_category_library
        )

        config_layout.addRow(
            "全局类别库：",
            self.make_path_widget(
                self.category_library_edit,
                self.category_library_button,
            ),
        )

        main_layout.addWidget(config_group)

        # ----------------------------------------------
        # 统计操作
        # ----------------------------------------------

        operation_layout = QHBoxLayout()

        self.analyze_button = QPushButton(
            "开始统计分析"
        )

        self.analyze_button.setMinimumHeight(38)

        self.analyze_button.clicked.connect(
            self.start_analysis
        )

        operation_layout.addWidget(
            self.analyze_button
        )

        operation_layout.addStretch()

        main_layout.addLayout(operation_layout)

        self.progress_bar = QProgressBar()

        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.hide()

        main_layout.addWidget(self.progress_bar)

        self.status_label = QLabel(
            "请选择数据集目录和类别配置，然后开始统计。"
        )

        self.status_label.setWordWrap(True)

        main_layout.addWidget(self.status_label)

        # ----------------------------------------------
        # 核心统计卡片
        # ----------------------------------------------

        result_group = QGroupBox("数据集总体统计")

        result_layout = QGridLayout(result_group)

        statistics = [
            ("image_count", "图片总数"),
            ("annotated_image_count", "有标注图片"),
            ("unannotated_image_count", "无标注图片"),
            ("total_annotation_count", "标注对象总数"),
            ("invalid_annotation_files", "异常标注文件"),
            ("orphan_annotation_files", "孤立标注文件"),
            ("unknown_category_count", "未映射类别对象"),
            ("reviewed_image_count", "已审核图片"),
        ]

        for index, (key, title) in enumerate(statistics):

            card = QGroupBox(title)

            card_layout = QVBoxLayout(card)

            value_label = QLabel("—")

            value_label.setAlignment(
                Qt.AlignmentFlag.AlignCenter
            )

            value_label.setStyleSheet(
                """
                QLabel {
                    font-size: 22px;
                    font-weight: bold;
                    color: #2878b5;
                    padding: 5px;
                }
                """
            )

            card_layout.addWidget(value_label)

            self.stat_labels[key] = value_label

            row = index // 4
            column = index % 4

            result_layout.addWidget(
                card,
                row,
                column,
            )

        main_layout.addWidget(result_group)

        # ----------------------------------------------
        # 详细统计标签页
        # ----------------------------------------------

        self.tabs = QTabWidget()

        # 类别统计

        category_page = QWidget()

        category_layout = QVBoxLayout(category_page)

        category_layout.addWidget(
            QLabel("各类别实例数量")
        )

        self.category_table = self.create_table([
            "类别名称",
            "category_key",
            "实例数量",
        ])

        category_layout.addWidget(
            self.category_table,
            1,
        )

        category_layout.addWidget(
            QLabel("标注几何类型")
        )

        self.shape_table = self.create_table([
            "几何类型",
            "数量",
        ])

        category_layout.addWidget(
            self.shape_table
        )

        self.tabs.addTab(
            category_page,
            "类别统计",
        )

        # 审核统计

        review_page = QWidget()

        review_layout = QVBoxLayout(review_page)

        self.review_table = self.create_table([
            "审核状态",
            "图片数量",
            "占总图片比例",
        ])

        review_layout.addWidget(
            self.review_table
        )

        self.tabs.addTab(
            review_page,
            "人工审核统计",
        )

        # 异常报告

        issue_page = QWidget()

        issue_layout = QVBoxLayout(issue_page)

        self.issue_table = self.create_table([
            "级别",
            "异常代码",
            "标注文件",
            "对应图片",
            "异常详情",
        ])

        issue_layout.addWidget(
            self.issue_table
        )

        self.tabs.addTab(
            issue_page,
            "异常报告",
        )

        main_layout.addWidget(
            self.tabs,
            1,
        )

        # ----------------------------------------------
        # 控件管理
        # ----------------------------------------------

        self.input_controls = [
            self.image_folder_edit,
            self.image_folder_button,
            self.annotation_folder_edit,
            self.annotation_folder_button,
            self.format_combo,
            self.labels_path_edit,
            self.labels_button,
            self.category_library_edit,
            self.category_library_button,
        ]

    # ==================================================
    # 2. 通用控件
    # ==================================================

    @staticmethod
    def make_path_widget(edit, button):

        widget = QWidget()

        layout = QHBoxLayout(widget)

        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(edit, 1)
        layout.addWidget(button)

        return widget

    @staticmethod
    def create_table(headers):

        table = QTableWidget()

        table.setColumnCount(len(headers))

        table.setHorizontalHeaderLabels(headers)

        table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )

        table.setAlternatingRowColors(True)
        table.setWordWrap(True)

        header = table.horizontalHeader()

        for index in range(len(headers) - 1):
            header.setSectionResizeMode(
                index,
                QHeaderView.ResizeMode.ResizeToContents,
            )

        header.setSectionResizeMode(
            len(headers) - 1,
            QHeaderView.ResizeMode.Stretch,
        )

        return table

    def load_default_config(self):

        default_labels = (
            self.project_root
            / "configs"
            / "labels.json"
        )

        default_library = (
            self.project_root
            / "configs"
            / "category_library.json"
        )

        if default_labels.is_file():
            self.labels_path_edit.setText(
                str(default_labels)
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
    # 3. 图片目录设置
    # ==================================================

    def guess_annotation_folder(self, image_folder):

        image_folder = Path(image_folder)

        format_name = self.format_combo.currentData()

        extension = (
            ".json"
            if format_name == "labelme_json"
            else ".txt"
        )

        # 图片和标注在同一目录
        if any(
            path.is_file()
            and path.suffix.lower() == extension
            for path in image_folder.iterdir()
        ):
            return image_folder

        # 图片与标注分开存储
        candidates = [
            image_folder.parent / "annotations" / "labelme",
            image_folder.parent / "annotations",
            image_folder.parent / "annotation" / "labelme",
            image_folder.parent / "annotation",
        ]

        for candidate in candidates:

            if candidate.is_dir():
                return candidate

        return image_folder

    def set_image_folder(self, folder):

        if folder is None:
            return

        folder = Path(folder).expanduser()

        old_path = self.image_folder_edit.text().strip()

        if old_path == str(folder):
            return

        self.image_folder_edit.setText(
            str(folder)
        )

        annotation_folder = self.guess_annotation_folder(
            folder
        )

        self.annotation_folder_edit.setText(
            str(annotation_folder)
        )

        self.clear_previous_result()

    def select_image_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择图片文件夹",
            self.dialog_start_path(
                self.image_folder_edit
            ),
        )

        if not folder:
            return

        self.set_image_folder(folder)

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

    # ==================================================
    # 4. 类别配置选择
    # ==================================================

    def select_labels_file(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择数据集类别配置",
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
            "选择全局类别库",
            self.dialog_start_path(
                self.category_library_edit
            ),
            "JSON 文件 (*.json)",
        )

        if not file_path:
            return

        self.category_library_edit.setText(file_path)

        self.clear_previous_result()

    # ==================================================
    # 5. 清除旧结果
    # ==================================================

    def clear_previous_result(self, *args):

        self._last_result = None

        for label in self.stat_labels.values():
            label.setText("—")

        self.category_table.setRowCount(0)
        self.shape_table.setRowCount(0)
        self.review_table.setRowCount(0)
        self.issue_table.setRowCount(0)

        if self._thread is None:
            self.status_label.setText(
                "配置已更新，可以重新开始统计。"
            )

    # ==================================================
    # 6. 输入检查
    # ==================================================

    def validate_inputs(self):

        image_text = self.image_folder_edit.text().strip()

        annotation_text = (
            self.annotation_folder_edit.text().strip()
        )

        labels_text = self.labels_path_edit.text().strip()

        library_text = (
            self.category_library_edit.text().strip()
        )

        required = [
            (image_text, "图片文件夹"),
            (annotation_text, "标注文件夹"),
            (labels_text, "数据集类别配置"),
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

        annotation_folder = Path(
            annotation_text
        ).expanduser()

        labels_path = Path(labels_text).expanduser()

        library_path = (
            Path(library_text).expanduser()
            if library_text
            else None
        )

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
                "数据集类别配置不存在。",
            )

            return None

        if library_path is not None and not library_path.is_file():

            QMessageBox.warning(
                self,
                "路径错误",
                "全局类别库不存在。",
            )

            return None

        return {
            "image_folder": image_folder,
            "annotation_folder": annotation_folder,
            "labels_path": labels_path,
            "category_library_path": library_path,
        }

    # ==================================================
    # 7. 开始统计
    # ==================================================

    def start_analysis(self):

        if self._thread is not None:
            return

        paths = self.validate_inputs()

        if paths is None:
            return

        self.clear_previous_result()

        self._pending_result = None
        self._pending_error = None

        annotation_format = self.format_combo.currentData()

        self.status_label.setText(
            "正在扫描图片与标注文件，请稍候……"
        )

        self.progress_bar.show()

        self.set_busy(True)

        self._thread = QThread(self)

        self._worker = DatasetStatisticsWorker(
            image_folder=paths["image_folder"],
            annotation_folder=paths["annotation_folder"],
            labels_path=paths["labels_path"],
            category_library_path=paths["category_library_path"],
            annotation_format=annotation_format,
        )

        self._worker.moveToThread(self._thread)

        self._thread.started.connect(
            self._worker.run
        )

        self._worker.completed.connect(
            self.on_analysis_completed
        )

        self._worker.failed.connect(
            self.on_analysis_failed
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
    # 8. 后台线程结果
    # ==================================================

    @Slot(object)
    def on_analysis_completed(self, result):

        self._pending_result = result

        if self._thread is not None:
            self._thread.quit()

    @Slot(str)
    def on_analysis_failed(self, message):

        self._pending_error = message

        if self._thread is not None:
            self._thread.quit()

    @Slot()
    def on_thread_finished(self):

        self._thread = None
        self._worker = None

        self.progress_bar.hide()

        self.set_busy(False)

        if self._pending_error:

            self.status_label.setText(
                "数据集统计失败。"
            )

            QMessageBox.critical(
                self,
                "统计失败",
                self._pending_error,
            )

            self._pending_error = None
            return

        if self._pending_result is not None:

            self.show_result(
                self._pending_result
            )

            self._pending_result = None

    # ==================================================
    # 9. 控件忙碌状态
    # ==================================================

    def set_busy(self, busy):

        for widget in self.input_controls:
            widget.setEnabled(not busy)

        self.analyze_button.setEnabled(not busy)

    # ==================================================
    # 10. 表格填充
    # ==================================================

    @staticmethod
    def fill_table(table, rows):

        table.setRowCount(len(rows))

        for row_index, values in enumerate(rows):

            for column_index, value in enumerate(values):

                item = QTableWidgetItem(
                    str(value)
                )

                item.setToolTip(
                    str(value)
                )

                table.setItem(
                    row_index,
                    column_index,
                    item,
                )

    # ==================================================
    # 11. 展示统计结果
    # ==================================================

    def show_result(self, result):

        self._last_result = result

        # 核心统计卡片

        statistic_keys = [
            "image_count",
            "annotated_image_count",
            "unannotated_image_count",
            "total_annotation_count",
            "invalid_annotation_files",
            "orphan_annotation_files",
            "unknown_category_count",
            "reviewed_image_count",
        ]

        for key in statistic_keys:

            self.stat_labels[key].setText(
                str(result.get(key, 0))
            )

        # 类别统计表

        category_rows = [
            [
                item["display_name"],
                item["category_key"],
                item["count"],
            ]
            for item in result.get("category_counts", [])
        ]

        self.fill_table(
            self.category_table,
            category_rows,
        )

        # 几何类型统计表

        shape_rows = [
            [
                item["shape_type"],
                item["count"],
            ]
            for item in result.get("shape_type_counts", [])
        ]

        self.fill_table(
            self.shape_table,
            shape_rows,
        )

        # 审核统计表

        review_counts = result.get(
            "review_counts",
            {},
        )

        total_images = result.get(
            "image_count",
            0,
        )

        review_rows = []

        status_names = [
            ("APPROVED", "审核通过"),
            ("REJECTED", "审核拒绝"),
            ("PENDING", "待审核"),
        ]

        for key, name in status_names:

            count = review_counts.get(key, 0)

            percentage = (
                count / total_images * 100
                if total_images > 0
                else 0
            )

            review_rows.append([
                name,
                count,
                f"{percentage:.2f}%",
            ])

        self.fill_table(
            self.review_table,
            review_rows,
        )

        # 异常报告表

        issues = result.get("issues", [])

        issue_rows = [
            [
                issue.get("level", ""),
                issue.get("code", ""),
                issue.get("file", "") or "-",
                issue.get("image", "") or "-",
                issue.get("message", ""),
            ]
            for issue in issues
        ]

        self.fill_table(
            self.issue_table,
            issue_rows,
        )

        # 状态信息

        self.status_label.setText(
            "数据集统计完成！\n"
            f"图片目录：{result['image_folder']}\n"
            f"标注目录：{result['annotation_folder']}\n"
            f"标注对象：{result['total_annotation_count']}\n"
            f"发现异常：{len(issues)} 项"
        )

    # ==================================================
    # 12. 窗口关闭保护
    # ==================================================

    def closeEvent(self, event):

        if (
            self._thread is not None
            and self._thread.isRunning()
        ):

            QMessageBox.warning(
                self,
                "任务正在运行",
                "数据集统计尚未完成，请等待任务结束。",
            )

            event.ignore()
            return

        event.accept()
