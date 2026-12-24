import json
from pathlib import Path

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPixmap, QPainter, QColor
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QPushButton,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QFileDialog,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QSplitter,
    QDialog,
    QSizePolicy,
)

from zftail.services.labelme_launcher import LabelMeLauncher
from zftail.ui.review_page import ReviewPage
from zftail.ui.coco_export_page import CocoExportPage
from zftail.ui.statistics_page import DatasetStatisticsPage
from zftail.ui.dataset_split_page import DatasetSplitPage
from zftail.ui.training_export_page import TrainingExportPage


# 支持的图片格式
IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]


class ZoomableImageLabel(QLabel):
    """支持窗口自适应和鼠标滚轮缩放的普通图片预览控件。"""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)

        self._source_pixmap = QPixmap()
        self._zoom_factor = 1.0

        self._zoom_anchor_widget = QPointF(0.5, 0.5)
        self._zoom_anchor_image = QPointF(0.5, 0.5)

        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 180)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("鼠标滚轮：缩放图片；双击：恢复适应窗口")

        self.setStyleSheet(
            """
            QLabel {
                background-color: #252525;
                color: white;
                border: 1px solid #555555;
            }
            """
        )

    def set_source_pixmap(self, pixmap, placeholder=None):
        """设置原图；只有切换到新图片时才重置缩放比例。"""
        new_pixmap = QPixmap(pixmap) if pixmap is not None else QPixmap()

        old_key = (
            self._source_pixmap.cacheKey()
            if not self._source_pixmap.isNull()
            else None
        )
        new_key = (
            new_pixmap.cacheKey()
            if not new_pixmap.isNull()
            else None
        )

        image_changed = old_key != new_key
        self._source_pixmap = new_pixmap

        if image_changed:
            self.reset_zoom()

        if self._source_pixmap.isNull():
            if placeholder is not None:
                self.setText(placeholder)
        else:
            self.setText("")

        self.update()

    def reset_zoom(self):
        """恢复图片适应预览区域的状态。"""
        self._zoom_factor = 1.0
        self._zoom_anchor_widget = QPointF(0.5, 0.5)
        self._zoom_anchor_image = QPointF(0.5, 0.5)
        self.update()

    def _target_image_rect(self):
        """计算图片在当前控件中的绘制区域。"""
        if self._source_pixmap.isNull():
            return QRectF()

        available = self.contentsRect().adjusted(12, 12, -12, -12)

        if available.width() <= 0 or available.height() <= 0:
            return QRectF()

        fit_size = self._source_pixmap.size().scaled(
            available.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
        )

        width = fit_size.width() * self._zoom_factor
        height = fit_size.height() * self._zoom_factor

        anchor_x = (
            available.left()
            + available.width() * self._zoom_anchor_widget.x()
        )
        anchor_y = (
            available.top()
            + available.height() * self._zoom_anchor_widget.y()
        )

        left = anchor_x - width * self._zoom_anchor_image.x()
        top = anchor_y - height * self._zoom_anchor_image.y()

        return QRectF(left, top, width, height)

    def paintEvent(self, event):
        if self._source_pixmap.isNull():
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            True,
        )
        painter.fillRect(self.rect(), QColor("#252525"))

        target_rect = self._target_image_rect()

        if not target_rect.isEmpty():
            painter.drawPixmap(
                target_rect,
                self._source_pixmap,
                QRectF(self._source_pixmap.rect()),
            )

        painter.end()

    def wheelEvent(self, event):
        """以鼠标所在图像位置为中心进行滚轮缩放。"""
        if self._source_pixmap.isNull():
            event.ignore()
            return

        delta = event.angleDelta().y()

        if delta == 0:
            pixel_delta = event.pixelDelta().y()

            if pixel_delta == 0:
                event.ignore()
                return

            steps = pixel_delta / 120.0
        else:
            steps = delta / 120.0

        target_rect = self._target_image_rect()
        cursor_pos = event.position()

        if target_rect.isEmpty():
            event.ignore()
            return

        if target_rect.contains(cursor_pos):
            image_x = (
                (cursor_pos.x() - target_rect.left())
                / target_rect.width()
            )
            image_y = (
                (cursor_pos.y() - target_rect.top())
                / target_rect.height()
            )

            available = self.contentsRect().adjusted(
                12, 12, -12, -12
            )

            widget_x = (
                (cursor_pos.x() - available.left())
                / max(available.width(), 1)
            )
            widget_y = (
                (cursor_pos.y() - available.top())
                / max(available.height(), 1)
            )

            self._zoom_anchor_image = QPointF(
                min(max(image_x, 0.0), 1.0),
                min(max(image_y, 0.0), 1.0),
            )

            self._zoom_anchor_widget = QPointF(
                min(max(widget_x, 0.0), 1.0),
                min(max(widget_y, 0.0), 1.0),
            )

        else:
            self._zoom_anchor_image = QPointF(0.5, 0.5)
            self._zoom_anchor_widget = QPointF(0.5, 0.5)

        self._zoom_factor *= 1.2 ** steps
        self._zoom_factor = min(
            max(self._zoom_factor, 0.1),
            20.0,
        )

        if abs(self._zoom_factor - 1.0) < 0.015:
            self.reset_zoom()
        else:
            self.update()

        event.accept()

    def mouseDoubleClickEvent(self, event):
        """双击图片恢复适应窗口。"""
        self.reset_zoom()
        event.accept()


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("409数据集管理器")
        self.resize(1100, 720)
        self.setMinimumSize(760, 500)

        # 当前图片文件夹
        self.current_folder = None

        # 当前预览图片
        self.current_pixmap = QPixmap()

        # LabelMe 进程
        self.labelme_launcher = LabelMeLauncher(self)
        self.review_dialog = None
        self.review_page = None
        self.coco_export_dialog = None
        self.statistics_dialog = None
        self.dataset_split_dialog = None
        self.training_export_dialog = None
        self.training_export_last_split = None
        self.training_export_folder = None

        self.init_ui()

    def init_ui(self):

        # 顶部工具栏
        self.import_button = QPushButton("导入图片文件夹")
        self.import_button.clicked.connect(
            self.select_image_folder
        )

        self.annotate_button = QPushButton("开始标注")
        self.annotate_button.clicked.connect(
            self.start_labelme
        )

        self.review_button = QPushButton("质量检测")
        self.review_button.clicked.connect(
            self.open_review_page
        )

        self.coco_export_button = QPushButton("COCO导出")
        self.coco_export_button.clicked.connect(
            self.open_coco_export_page
        )

        self.statistics_button = QPushButton("数据集统计")
        self.statistics_button.clicked.connect(
            self.open_statistics_page
        )

        self.dataset_split_button = QPushButton("数据集划分")
        self.dataset_split_button.clicked.connect(self.open_dataset_split_page)

        self.training_export_button = QPushButton("训练集导出与验证")
        self.training_export_button.setToolTip(
            "将划分后的数据集导出为 YOLO / COCO，并进行完整性验证"
        )
        self.training_export_button.clicked.connect(
            self.open_training_export_page
        )

        for button in (
            self.import_button,
            self.annotate_button,
            self.review_button,
            self.coco_export_button,
            self.statistics_button,
            self.dataset_split_button,
            self.training_export_button,
        ):
            button.setSizePolicy(
                QSizePolicy.Policy.Preferred,
                QSizePolicy.Policy.Fixed,
            )

        self.folder_label = QLabel("未选择图片文件夹")
        self.folder_label.setMinimumWidth(0)
        self.folder_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )

        top_layout = QHBoxLayout()
        top_layout.setSpacing(8)

        top_layout.addWidget(self.import_button)
        top_layout.addWidget(self.annotate_button)
        top_layout.addWidget(self.review_button)
        top_layout.addWidget(self.coco_export_button)
        top_layout.addWidget(self.statistics_button)
        top_layout.addWidget(self.dataset_split_button)
        top_layout.addWidget(self.training_export_button)
        top_layout.addWidget(self.folder_label, 1)


        # 左侧图片列表
        self.image_list = QListWidget()
        self.image_list.setMinimumWidth(150)
        self.image_list.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.image_list.currentItemChanged.connect(
            self.show_selected_image
        )

        left_widget = QWidget()
        left_widget.setMinimumWidth(150)
        left_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(4, 4, 4, 4)

        left_title = QLabel("图片列表")

        left_layout.addWidget(left_title)
        left_layout.addWidget(self.image_list)

        # 右侧图片预览：支持滚轮缩放
        self.preview_label = ZoomableImageLabel(
            "请先导入图片文件夹"
        )

        # 主体布局
        splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        splitter.setChildrenCollapsible(False)

        splitter.addWidget(left_widget)
        splitter.addWidget(self.preview_label)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([260, 780])

        # 主窗口布局
        main_widget = QWidget()

        main_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        main_layout.addLayout(top_layout)
        main_layout.addWidget(splitter, 1)

        self.setCentralWidget(main_widget)

        self.statusBar().showMessage(
            "欢迎使用409数据集管理器"
        )

    # 选择图片文件夹
    def select_image_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择图片文件夹",
            str(Path.home()),
        )

        if not folder:
            return

        self.load_image_folder(folder)

    # 加载图片文件夹
    def load_image_folder(self, folder):

        folder_path = Path(folder)

        image_paths = sorted(
            [
                path
                for path in folder_path.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda path: path.name.casefold(),
        )

        self.image_list.clear()
        self.current_pixmap = QPixmap()

        self.preview_label.set_source_pixmap(
            QPixmap(),
            "请先导入图片文件夹",
        )

        self.current_folder = folder_path
        page = self.training_export_dialog
        if page is not None:
            if page.busy:
                # 等页面处理完任务结果，再同步最新选择的目录。
                page.task.finished.connect(self.sync_training_export)
            else:
                self.sync_training_export()
        self.folder_label.setText(str(folder_path))
        self.folder_label.setToolTip(str(folder_path))

        if not image_paths:
            self.preview_label.setText(
                "该文件夹中没有支持的图片（png/jpg/jpeg）"
            )

            self.statusBar().showMessage(
                "没有找到可用图片"
            )
            return

        # 将图片添加到左侧列表
        for image_path in image_paths:

            item = QListWidgetItem(image_path.name)

            item.setData(
                Qt.ItemDataRole.UserRole,
                str(image_path),
            )

            self.image_list.addItem(item)

        # 自动选择第一张图片
        self.image_list.setCurrentRow(0)

        self.statusBar().showMessage(
            f"成功导入 {len(image_paths)} 张图片"
        )

    # 显示选中图片
    def show_selected_image(self, current, previous=None):

        if current is None:
            return

        image_path = current.data(
            Qt.ItemDataRole.UserRole
        )

        self.current_pixmap = QPixmap(image_path)

        if self.current_pixmap.isNull():

            self.preview_label.set_source_pixmap(
                QPixmap(),
                "图片无法读取",
            )

            self.statusBar().showMessage(
                "图片读取失败"
            )
            return

        self.update_preview()

        self.statusBar().showMessage(
            f"当前图片：{Path(image_path).name}"
        )

    def start_labelme(self):
        """使用 LabelMe 打开当前选中的图片。"""

        current_item = self.image_list.currentItem()

        if current_item is None:

            QMessageBox.warning(
                self,
                "提示",
                "请先选择一张图片。",
            )
            return

        image_path = Path(
            current_item.data(Qt.ItemDataRole.UserRole)
        )

        try:
            self.labelme_launcher.start(image_path)

        except FileNotFoundError as error:

            QMessageBox.warning(
                self,
                "文件不存在",
                str(error),
            )
            return

        except RuntimeError as error:

            QMessageBox.warning(
                self,
                "LabelMe 启动提示",
                str(error),
            )
            return

        self.statusBar().showMessage(
            f"已启动 LabelMe：{image_path.name}"
        )

    def open_review_page(self):
        """打开可自由缩放的质量检测窗口。"""

        if self.review_dialog is None:

            self.review_dialog = QDialog(self)

            self.review_dialog.setWindowTitle(
                "409数据集管理器 —— 图像质量检测"
            )

            # 明确启用标题栏、系统菜单、最大化、最小化和关闭按钮
            self.review_dialog.setWindowFlags(
                Qt.WindowType.Window
                | Qt.WindowType.WindowTitleHint
                | Qt.WindowType.WindowSystemMenuHint
                | Qt.WindowType.WindowMinMaxButtonsHint
                | Qt.WindowType.WindowCloseButtonHint
            )

            self.review_dialog.setMinimumSize(850, 600)
            self.review_dialog.resize(1250, 850)
            self.review_dialog.setSizeGripEnabled(True)
            self.review_dialog.setModal(False)

            layout = QVBoxLayout(self.review_dialog)
            layout.setContentsMargins(6, 6, 6, 6)

            self.review_page = ReviewPage(
                self.review_dialog
            )

            layout.addWidget(
                self.review_page,
                1,
            )

        self.review_dialog.show()
        self.review_dialog.raise_()
        self.review_dialog.activateWindow()

    def open_coco_export_page(self):
        """打开 COCO 数据集导出窗口。"""

        if self.coco_export_dialog is None:
            self.coco_export_dialog = CocoExportPage(
                self
            )

        self.coco_export_dialog.show()
        self.coco_export_dialog.raise_()
        self.coco_export_dialog.activateWindow()

    def open_statistics_page(self):
        """打开数据集统计工作台。"""

        if self.statistics_dialog is None:

            self.statistics_dialog = DatasetStatisticsPage(
                image_folder=self.current_folder,
                parent=self,
            )

        elif self.current_folder is not None:

            self.statistics_dialog.set_image_folder(
                self.current_folder
            )

        self.statistics_dialog.show()
        self.statistics_dialog.raise_()
        self.statistics_dialog.activateWindow()

    def open_dataset_split_page(self):
        """打开数据集划分工作台。"""
        if self.dataset_split_dialog is None:
            self.dataset_split_dialog = DatasetSplitPage(
                image_folder=self.current_folder, parent=self
            )
        elif self.current_folder is not None:
            self.dataset_split_dialog.set_image_folder(self.current_folder)

        self.dataset_split_dialog.show()
        self.dataset_split_dialog.raise_()
        self.dataset_split_dialog.activateWindow()

    def latest_split_manifest(self):
        """只有来源匹配当前图片目录的清单才自动带入。"""
        candidates = []
        split = self.dataset_split_dialog
        if split is not None and split.last_output is not None:
            candidates.append(Path(split.last_output))

        folder = self.current_folder
        if folder is not None:
            candidates.append(folder.parent / "exports" / "dataset_split")
        else:
            root = Path(__file__).resolve().parents[3]
            candidates.append(root / "workspace_data" / "exports" / "dataset_split")

        for directory in dict.fromkeys(candidates):
            path = directory / "metadata" / "split_manifest.json"
            try:
                if not path.is_file():
                    continue
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(data, dict):
                    continue
                if folder is not None:
                    source = data.get("source_images")
                    if not isinstance(source, str) or not source.strip():
                        continue
                    if Path(source).resolve() != folder.resolve():
                        continue
                return path.resolve()
            except (OSError, ValueError, RuntimeError):
                continue
        return None

    def sync_training_export(self):
        """换批次时清除旧导出设置，同一批次保留手动选择。"""
        page = self.training_export_dialog
        if page is None or page.busy:
            return

        manifest = self.latest_split_manifest()
        changed = self.training_export_folder != self.current_folder
        previous = self.training_export_last_split
        if changed or (manifest is None and previous is not None
                       and page.manifest.text() == str(previous)):
            page.manifest.clear()
            page.output.clear()
            page.suggested_output = ""
            page.allow_missing.setChecked(False)

        if manifest is not None and (changed or manifest != previous):
            page.set_split_manifest(manifest)

        self.training_export_folder = self.current_folder
        self.training_export_last_split = manifest

    def open_training_export_page(self):
        """打开训练数据集导出与完整性验证工作台。"""
        if self.training_export_dialog is None:
            page = TrainingExportPage(parent=self)
            self.training_export_dialog = page
            # 独立页面可能已自动载入项目默认清单，先核对来源。
            if page.manifest.text():
                self.training_export_last_split = Path(page.manifest.text())

        self.sync_training_export()
        self.training_export_dialog.show()
        self.training_export_dialog.raise_()
        self.training_export_dialog.activateWindow()

    def closeEvent(self, event):
        if self.dataset_split_dialog is not None and self.dataset_split_dialog.busy:
            QMessageBox.warning(self, "任务进行中", "请等待数据集划分任务结束后再退出。")
            event.ignore()
            return

        if self.training_export_dialog is not None and self.training_export_dialog.busy:
            QMessageBox.warning(
                self,
                "任务进行中",
                "请等待训练数据集导出或完整性验证任务结束后再退出。",
            )
            event.ignore()
            return

        super().closeEvent(event)

    # 自适应图片预览
    def update_preview(self):

        if self.current_pixmap.isNull():

            return

        # 同一张图片重复设置不会重置当前滚轮缩放比例
        self.preview_label.set_source_pixmap(
            self.current_pixmap
        )

    def resizeEvent(self, event):

        super().resizeEvent(event)

        self.preview_label.update()
