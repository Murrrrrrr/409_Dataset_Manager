import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPixmap, QColor, QPainter, QPen, QBrush, QPolygonF
from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QFileDialog,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QListWidget,
    QListWidgetItem,
    QGroupBox,
    QProgressDialog,
    QApplication,
    QAbstractItemView,
    QSizePolicy,
    QHeaderView,
)

from zftail.services.quality_checker import QualityChecker, CheckStatus
from zftail.services.review_record_service import (
    ReviewRecordService,
    ReviewRecordError,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

REVIEW_STATUS_LABELS = {
    "PENDING": "待处理",
    "APPROVED": "通过",
    "REJECTED": "不通过",
}


class PolygonPreviewLabel(QLabel):
    """支持滚轮缩放，并同步绘制 LabelMe / YOLO 标注对象。"""

    def __init__(self, parent=None):
        super().__init__("请选择并检测图片", parent)

        self._source_pixmap = QPixmap()
        self._polygon_shapes = []
        self._selected_shape_index = None

        self._zoom_factor = 1.0
        self._zoom_anchor_widget = QPointF(0.5, 0.5)
        self._zoom_anchor_image = QPointF(0.5, 0.5)

        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(220, 180)

        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # 操作提示放在预览区域下方，避免悬浮提示遮挡显微图像。
        self.setToolTip("")

        self.setStyleSheet(
            """
            QLabel {
                background-color: #252525;
                color: white;
                border: 1px solid #555555;
            }
            """
        )

    def set_image(self, pixmap):
        """设置原始图片；切换图片时恢复适应窗口的缩放状态。"""

        new_pixmap = (
            QPixmap(pixmap)
            if pixmap is not None
            else QPixmap()
        )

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
            self.setText("图片无法读取")
        else:
            self.setText("")

        self.update()

    def reset_zoom(self):
        """恢复图片完整适应预览区域。"""

        self._zoom_factor = 1.0

        self._zoom_anchor_widget = QPointF(0.5, 0.5)
        self._zoom_anchor_image = QPointF(0.5, 0.5)

        self.update()

    def set_annotations(self, shapes):
        """设置当前图片的全部标注对象。"""

        self._polygon_shapes = list(shapes or [])
        self.update()

    def set_selected_shape(self, shape_index):
        """设置当前需要突出显示的标注对象编号。"""

        self._selected_shape_index = shape_index
        self.update()

    def _target_image_rect(self):
        """计算原图在预览控件中的显示区域。"""

        if self._source_pixmap.isNull():
            return QRectF()

        available = self.contentsRect().adjusted(
            10, 10, -10, -10
        )

        if available.width() <= 0 or available.height() <= 0:
            return QRectF()

        fit_size = self._source_pixmap.size().scaled(
            available.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
        )

        target_width = fit_size.width() * self._zoom_factor
        target_height = fit_size.height() * self._zoom_factor

        anchor_x = (
            available.left()
            + available.width() * self._zoom_anchor_widget.x()
        )

        anchor_y = (
            available.top()
            + available.height() * self._zoom_anchor_widget.y()
        )

        left = anchor_x - target_width * self._zoom_anchor_image.x()
        top = anchor_y - target_height * self._zoom_anchor_image.y()

        return QRectF(
            left,
            top,
            target_width,
            target_height,
        )

    def _map_point(self, point, target_rect, clamp=False):
        """将原图坐标映射到预览控件坐标。"""

        x, y = point

        image_width = self._source_pixmap.width()
        image_height = self._source_pixmap.height()

        if clamp:
            x = min(max(x, 0), image_width - 1)
            y = min(max(y, 0), image_height - 1)

        return QPointF(
            target_rect.left()
            + x * target_rect.width() / image_width,
            target_rect.top()
            + y * target_rect.height() / image_height,
        )

    def paintEvent(self, event):
        """绘制原图、标注轮廓及异常顶点。"""

        if self._source_pixmap.isNull():
            super().paintEvent(event)
            return

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing,
            True,
        )

        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            True,
        )

        painter.fillRect(
            self.rect(),
            QColor("#252525"),
        )

        target_rect = self._target_image_rect()

        if target_rect.isEmpty():
            painter.end()
            return

        painter.drawPixmap(
            target_rect,
            self._source_pixmap,
            QRectF(self._source_pixmap.rect()),
        )

        painter.save()
        painter.setClipRect(target_rect)

        for shape in self._polygon_shapes:

            points = list(shape.points)

            if not points:
                continue

            is_selected = (
                shape.shape_index == self._selected_shape_index
            )

            if is_selected:
                color = QColor("#FFD54F")

            elif shape.status == CheckStatus.FAIL:
                color = QColor("#FF4D4F")

            elif shape.status == CheckStatus.WARNING:
                color = QColor("#FFB020")

            else:
                color = QColor("#35C46A")

            mapped_points = [
                self._map_point(point, target_rect)
                for point in points
            ]

            painter.setPen(
                QPen(
                    color,
                    3.0 if is_selected else 2.0,
                )
            )

            fill_color = QColor(color)
            fill_color.setAlpha(28)

            painter.setBrush(QBrush(fill_color))

            polygon = QPolygonF(mapped_points)

            if (
                shape.shape_type in ("polygon", "rectangle")
                and len(mapped_points) >= 3
            ):
                painter.drawPolygon(polygon)

            elif len(mapped_points) >= 2:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPolyline(polygon)

            elif len(mapped_points) == 1:
                painter.drawEllipse(
                    mapped_points[0],
                    3.5,
                    3.5,
                )

            # 异常对象顶点标记
            if shape.status != CheckStatus.PASS:

                marker_color = (
                    QColor("#FF4D4F")
                    if shape.status == CheckStatus.FAIL
                    else QColor("#FFB020")
                )

                painter.setPen(
                    QPen(QColor("#FFFFFF"), 1.0)
                )

                painter.setBrush(QBrush(marker_color))

                for point in points:

                    marker_point = self._map_point(
                        point,
                        target_rect,
                        clamp=True,
                    )

                    painter.drawEllipse(
                        marker_point,
                        4.0 if is_selected else 3.0,
                        4.0 if is_selected else 3.0,
                    )

        painter.restore()

        painter.setPen(
            QPen(QColor("#555555"), 1.0)
        )

        painter.setBrush(Qt.BrushStyle.NoBrush)

        painter.drawRect(
            self.rect().adjusted(0, 0, -1, -1)
        )

        painter.end()

    def wheelEvent(self, event):
        """以鼠标所在图像位置为锚点进行滚轮缩放。"""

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
                10, 10, -10, -10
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


class ReviewPage(QWidget):
    """ZFTail Studio 图像质量检测与人工审核界面。"""

    def __init__(self, parent=None):

        super().__init__(parent)

        self.setMinimumSize(820, 560)

        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.image_folder = None
        self.annotation_folder = None
        self.labels_path = None

        self.current_pixmap = QPixmap()

        self.checker = QualityChecker()

        self.reports = {}

        self.review_record_service = None
        self.review_records = {}

        self.annotation_index = {}

        self.current_review_note_image = None

        self.image_paths = []

        self.init_ui()

        project_root = Path(__file__).resolve().parents[3]

        default_labels = (
            project_root
            / "configs"
            / "labels.json"
        )

        if default_labels.is_file():
            self.labels_path = default_labels
            self.labels_edit.setText(str(default_labels))

    def init_ui(self):

        self.setWindowTitle("ZFTail Studio - Quality Review")

        main_layout = QVBoxLayout(self)

        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # ---------------- 数据集路径 ----------------

        folder_group = QGroupBox("数据集路径")

        folder_group.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )

        folder_layout = QVBoxLayout(folder_group)

        folder_layout.setContentsMargins(8, 8, 8, 8)
        folder_layout.setSpacing(5)

        # 图片目录
        image_layout = QHBoxLayout()

        self.image_folder_edit = QLineEdit()
        self.image_folder_edit.setReadOnly(True)
        self.image_folder_edit.setMinimumWidth(0)

        self.image_folder_edit.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        self.image_folder_edit.setPlaceholderText(
            "请选择图片文件夹"
        )

        self.image_folder_button = QPushButton("选择图片目录")

        self.image_folder_button.clicked.connect(
            self.select_image_folder
        )

        image_layout.addWidget(QLabel("Images:"))
        image_layout.addWidget(self.image_folder_edit)
        image_layout.addWidget(self.image_folder_button)

        # 标注文件目录
        annotation_layout = QHBoxLayout()

        self.annotation_folder_edit = QLineEdit()
        self.annotation_folder_edit.setReadOnly(True)
        self.annotation_folder_edit.setMinimumWidth(0)

        self.annotation_folder_edit.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        self.annotation_folder_edit.setPlaceholderText(
            "请选择 LabelMe JSON / YOLO TXT 文件夹"
        )

        self.annotation_folder_button = QPushButton(
            "选择标注目录"
        )

        self.annotation_folder_button.clicked.connect(
            self.select_annotation_folder
        )

        annotation_layout.addWidget(QLabel("Annotations:"))
        annotation_layout.addWidget(self.annotation_folder_edit)
        annotation_layout.addWidget(self.annotation_folder_button)

        # 标注格式选择
        format_layout = QHBoxLayout()

        format_layout.addWidget(QLabel("标注格式:"))

        self.annotation_format_combo = QComboBox()

        self.annotation_format_combo.addItem(
            "自动识别（JSON / YOLO TXT）",
            "auto",
        )

        self.annotation_format_combo.addItem(
            "LabelMe JSON",
            "labelme",
        )

        self.annotation_format_combo.addItem(
            "YOLO TXT",
            "yolo",
        )

        format_layout.addWidget(self.annotation_format_combo)
        format_layout.addSpacing(18)
        format_layout.addWidget(QLabel("YOLO 类型:"))

        self.yolo_type_combo = QComboBox()

        self.yolo_type_combo.addItem("自动识别", "auto")
        self.yolo_type_combo.addItem("Detection", "detection")
        self.yolo_type_combo.addItem("Segmentation", "segmentation")

        self.yolo_type_combo.setToolTip(
            "非空 TXT 可自动识别；空 TXT 需要明确选择 Detection 或 Segmentation。"
        )

        format_layout.addWidget(self.yolo_type_combo)
        format_layout.addStretch()

        # 类别配置
        labels_layout = QHBoxLayout()

        self.labels_edit = QLineEdit()
        self.labels_edit.setReadOnly(True)
        self.labels_edit.setMinimumWidth(0)

        self.labels_edit.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        self.labels_edit.setPlaceholderText(
            "可选：选择 labels.json"
        )

        self.labels_button = QPushButton("选择类别配置")

        self.labels_button.clicked.connect(
            self.select_labels_file
        )

        labels_layout.addWidget(QLabel("Classes:"))
        labels_layout.addWidget(self.labels_edit)
        labels_layout.addWidget(self.labels_button)

        folder_layout.addLayout(image_layout)
        folder_layout.addLayout(annotation_layout)
        folder_layout.addLayout(format_layout)
        folder_layout.addLayout(labels_layout)

        main_layout.addWidget(folder_group)

        # ---------------- 统计区域 ----------------

        summary_layout = QHBoxLayout()

        self.pass_label = QLabel("PASS: 0")
        self.warning_label = QLabel("WARNING: 0")
        self.fail_label = QLabel("FAIL: 0")
        self.total_label = QLabel("TOTAL: 0")

        self.pass_label.setStyleSheet(
            "color: #27864A; font-weight: bold;"
        )

        self.warning_label.setStyleSheet(
            "color: #C18A20; font-weight: bold;"
        )

        self.fail_label.setStyleSheet(
            "color: #D04444; font-weight: bold;"
        )

        self.total_label.setStyleSheet(
            "font-weight: bold;"
        )

        for label in (
            self.pass_label,
            self.warning_label,
            self.fail_label,
            self.total_label,
        ):
            summary_layout.addWidget(label)

        summary_layout.addStretch()

        self.run_button = QPushButton("开始批量检测")

        self.run_button.clicked.connect(
            self.run_quality_check
        )

        self.export_button = QPushButton("导出质量报告")

        self.export_button.clicked.connect(
            self.export_report
        )

        self.export_button.setEnabled(False)

        summary_layout.addWidget(self.run_button)
        summary_layout.addWidget(self.export_button)

        main_layout.addLayout(summary_layout)

        # ---------------- 图片审核列表 ----------------

        self.image_table = QTableWidget()

        self.image_table.setMinimumWidth(250)

        self.image_table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.image_table.setColumnCount(4)

        self.image_table.setHorizontalHeaderLabels([
            "图片名称",
            "标注文件",
            "QC 状态",
            "人工审核",
        ])

        self.image_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        self.image_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )

        self.image_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        header = self.image_table.horizontalHeader()

        header.setSectionResizeMode(
            0,
            QHeaderView.ResizeMode.Stretch,
        )

        header.setSectionResizeMode(
            1,
            QHeaderView.ResizeMode.Stretch,
        )

        header.setSectionResizeMode(
            2,
            QHeaderView.ResizeMode.ResizeToContents,
        )

        header.setSectionResizeMode(
            3,
            QHeaderView.ResizeMode.ResizeToContents,
        )

        self.image_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        self.image_table.currentCellChanged.connect(
            self.show_selected_report
        )

        # ---------------- 图片预览 ----------------

        # 将图片预览放入独立 QGroupBox，标题栏与图片绘制区域分离，
        # 避免图片或缩放绘制覆盖“图像预览”标题。
        self.preview_label = PolygonPreviewLabel()

        self.preview_label.setMinimumSize(220, 180)

        self.preview_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        preview_group = QGroupBox("图像预览")
        preview_group.setMinimumHeight(230)

        preview_layout = QVBoxLayout(preview_group)

        preview_layout.setContentsMargins(8, 12, 8, 8)
        preview_layout.setSpacing(4)

        preview_layout.addWidget(self.preview_label, 1)

        preview_hint = QLabel(
            "鼠标滚轮：缩放图像    双击：恢复适应窗口"
        )

        preview_hint.setStyleSheet(
            "color: #777777; font-size: 11px;"
        )

        preview_layout.addWidget(preview_hint)

        # ---------------- 标注异常对象 ----------------

        self.polygon_issue_list = QListWidget()

        self.polygon_issue_list.setMinimumHeight(70)

        self.polygon_issue_list.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.polygon_issue_list.currentRowChanged.connect(
            self.select_polygon_issue
        )

        polygon_issue_group = QGroupBox("标注异常对象")

        polygon_issue_group.setMinimumWidth(180)

        polygon_issue_layout = QVBoxLayout(
            polygon_issue_group
        )

        polygon_issue_layout.setContentsMargins(8, 12, 8, 8)
        polygon_issue_layout.setSpacing(4)

        polygon_legend = QLabel(
            "绿色：正常    红色：错误    橙色：警告    黄色：当前选中"
        )

        polygon_legend.setStyleSheet(
            "color: #777777; font-size: 11px;"
        )

        polygon_legend.setWordWrap(True)

        polygon_issue_layout.addWidget(polygon_legend)
        polygon_issue_layout.addWidget(
            self.polygon_issue_list,
            1,
        )

        # ---------------- 检测详情 ----------------

        self.detail_list = QListWidget()

        self.detail_list.setMinimumHeight(70)

        self.detail_list.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        detail_group = QGroupBox("质量检测详情")

        detail_group.setMinimumWidth(180)

        detail_layout = QVBoxLayout(detail_group)

        detail_layout.setContentsMargins(8, 12, 8, 8)

        detail_layout.addWidget(
            self.detail_list,
            1,
        )

        # 异常对象与质量详情改为左右并排，减少垂直空间占用。
        lower_splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        lower_splitter.setChildrenCollapsible(False)
        lower_splitter.setHandleWidth(6)

        lower_splitter.addWidget(polygon_issue_group)
        lower_splitter.addWidget(detail_group)

        lower_splitter.setStretchFactor(0, 1)
        lower_splitter.setStretchFactor(1, 1)

        lower_splitter.setSizes([1, 1])
        lower_splitter.setMinimumHeight(145)

        # ---------------- 人工审核 ----------------

        review_group = QGroupBox("人工审核")

        review_group.setMinimumHeight(120)

        review_layout = QVBoxLayout(review_group)

        review_layout.setContentsMargins(8, 12, 8, 8)
        review_layout.setSpacing(6)

        button_layout = QHBoxLayout()

        self.pending_button = QPushButton("待处理")
        self.approved_button = QPushButton("通过")
        self.rejected_button = QPushButton("不通过")

        self.pending_button.clicked.connect(
            lambda: self.set_review_status("PENDING")
        )

        self.approved_button.clicked.connect(
            lambda: self.set_review_status("APPROVED")
        )

        self.rejected_button.clicked.connect(
            lambda: self.set_review_status("REJECTED")
        )

        button_layout.addWidget(self.pending_button)
        button_layout.addWidget(self.approved_button)
        button_layout.addWidget(self.rejected_button)

        review_layout.addLayout(button_layout)

        note_layout = QHBoxLayout()

        note_layout.addWidget(QLabel("审核备注："))

        self.review_note_edit = QLineEdit()

        self.review_note_edit.setPlaceholderText(
            "可以填写标注问题或审核意见"
        )

        self.review_note_edit.editingFinished.connect(
            self.save_current_review_note
        )

        note_layout.addWidget(
            self.review_note_edit,
            1,
        )

        review_layout.addLayout(note_layout)

        # ---------------- 右侧垂直分区 ----------------

        # 上方预览占主要空间；异常列表和检测详情并排放在中间；
        # 人工审核位于底部。三个区域分别有独立边界和标题。
        right_widget = QWidget()

        right_widget.setMinimumWidth(420)

        right_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        right_layout = QVBoxLayout(right_widget)

        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(4)

        right_splitter = QSplitter(
            Qt.Orientation.Vertical
        )

        right_splitter.setChildrenCollapsible(False)
        right_splitter.setHandleWidth(6)

        right_splitter.addWidget(preview_group)
        right_splitter.addWidget(lower_splitter)
        right_splitter.addWidget(review_group)

        right_splitter.setStretchFactor(0, 6)
        right_splitter.setStretchFactor(1, 3)
        right_splitter.setStretchFactor(2, 2)

        right_splitter.setSizes([
            500,
            190,
            140,
        ])

        right_layout.addWidget(
            right_splitter,
            1,
        )

        # ---------------- 主体水平分割布局 ----------------

        splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)

        splitter.addWidget(self.image_table)
        splitter.addWidget(right_widget)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        splitter.setSizes([
            420,
            760,
        ])

        main_layout.addWidget(
            splitter,
            1,
        )

        self.status_label = QLabel("等待导入数据集")

        self.status_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        main_layout.addWidget(self.status_label)

    # =====================================================
    # 选择数据集路径
    # =====================================================

    def select_image_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择图片文件夹",
            str(Path.home()),
        )

        if not folder:
            return

        self.image_folder = Path(folder)

        self.image_folder_edit.setText(
            str(self.image_folder)
        )

    def select_annotation_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择标注文件夹（LabelMe JSON / YOLO TXT）",
            str(Path.home()),
        )

        if not folder:
            return

        self.annotation_folder = Path(folder)

        self.annotation_folder_edit.setText(
            str(self.annotation_folder)
        )

    def select_labels_file(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择类别配置",
            str(Path.home()),
            "JSON Files (*.json)",
        )

        if not file_path:
            return

        self.labels_path = Path(file_path)

        self.labels_edit.setText(
            str(self.labels_path)
        )

    # =====================================================
    # 批量质量检测
    # =====================================================

    def run_quality_check(self):

        if (
            self.image_folder is None
            or not self.image_folder.is_dir()
        ):

            QMessageBox.warning(
                self,
                "提示",
                "请先选择有效的图片文件夹。",
            )

            return

        if (
            self.annotation_folder is not None
            and not self.annotation_folder.is_dir()
        ):

            QMessageBox.warning(
                self,
                "提示",
                "标注文件夹不存在。",
            )

            return

        if (
            self.labels_path is not None
            and not self.labels_path.is_file()
        ):

            QMessageBox.warning(
                self,
                "提示",
                "类别配置文件不存在。",
            )

            return

        if self.labels_path is None:

            QMessageBox.warning(
                self,
                "提示",
                "尚未选择 labels.json，"
                "本次检测将跳过类别合法性检查。",
            )

        # 重新检测前保存上一张图片的备注
        if self.current_review_note_image is not None:

            if not self._save_review_note_value(
                self.current_review_note_image,
                self.review_note_edit.text(),
            ):
                return

        self.current_review_note_image = None
        self.review_note_edit.clear()

        self.current_pixmap = QPixmap()

        self.preview_label.set_image(
            self.current_pixmap
        )

        self.preview_label.set_annotations([])
        self.polygon_issue_list.clear()

        # 获取图片
        self.image_paths = sorted(
            [
                path
                for path in self.image_folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda path: path.name.casefold(),
        )

        if not self.image_paths:

            QMessageBox.warning(
                self,
                "提示",
                "图片文件夹中没有找到图片。",
            )

            return

        # 建立统一标注文件索引
        annotation_candidates = {}

        format_mode = self.annotation_format_combo.currentData()

        if format_mode == "labelme":
            allowed_extensions = {".json"}

        elif format_mode == "yolo":
            allowed_extensions = {".txt"}

        else:
            allowed_extensions = {".json", ".txt"}

        if self.annotation_folder is not None:

            for path in self.annotation_folder.iterdir():

                if (
                    path.is_file()
                    and path.suffix.lower() in allowed_extensions
                ):

                    key = path.stem.casefold()

                    annotation_candidates.setdefault(
                        key,
                        [],
                    ).append(path)

        # 检查重复标注文件
        duplicates = {
            name: paths
            for name, paths in annotation_candidates.items()
            if len(paths) > 1
        }

        if duplicates:

            duplicate_messages = [
                f"{name}: {', '.join(path.name for path in paths)}"
                for name, paths in duplicates.items()
            ]

            QMessageBox.critical(
                self,
                "标注文件重复",
                "发现同名标注文件，无法自动确定使用哪一种格式。\n"
                "如果同一图片同时存在 JSON 和 TXT，请在“标注格式”中"
                "明确选择 LabelMe JSON 或 YOLO TXT。\n\n"
                + "\n".join(duplicate_messages[:10]),
            )

            return

        self.annotation_index = {
            key: paths[0]
            for key, paths in annotation_candidates.items()
        }

        # 加载当前数据集的人工审核记录
        try:

            new_record_service = ReviewRecordService(
                self.image_folder
            )

            new_review_records = (
                new_record_service.load_records()
            )

        except ReviewRecordError as error:

            QMessageBox.critical(
                self,
                "审核记录读取失败",
                str(error),
            )

            return

        self.review_record_service = new_record_service
        self.review_records = new_review_records

        self.reports.clear()

        progress = QProgressDialog(
            "正在检测图片...",
            "取消",
            0,
            len(self.image_paths),
            self,
        )

        progress.setWindowTitle("质量检测")

        progress.setWindowModality(
            Qt.WindowModality.WindowModal
        )

        cancelled = False

        for index, image_path in enumerate(self.image_paths):

            if progress.wasCanceled():
                cancelled = True
                break

            annotation_path = self.annotation_index.get(
                image_path.stem.casefold()
            )

            selected_yolo_type = self.yolo_type_combo.currentData()

            if selected_yolo_type == "auto":
                selected_yolo_type = None

            try:

                report = self.checker.check(
                    image_path=image_path,
                    annotation_path=annotation_path,
                    labels_path=self.labels_path,
                    annotation_type=selected_yolo_type,
                )

                self.reports[image_path] = report

            except Exception as error:

                progress.close()

                QMessageBox.critical(
                    self,
                    "检测失败",
                    f"检测 {image_path.name} 时发生异常：\n{error}",
                )

                return

            progress.setValue(index + 1)

            progress.setLabelText(
                f"正在检测：{image_path.name}"
            )

            QApplication.processEvents()

        progress.close()

        self.refresh_table()
        self.update_summary()

        self.export_button.setEnabled(
            bool(self.reports)
        )

        if cancelled:

            self.status_label.setText(
                f"检测已取消，已完成 {len(self.reports)} 张图片"
            )

        else:

            self.status_label.setText(
                f"检测完成：{len(self.reports)} 张图片"
            )

    # =====================================================
    # 审核记录读取与保存
    # =====================================================

    def _get_review_record(self, image_path):

        if self.review_record_service is None:

            return {
                "review_status": "PENDING",
                "reviewed_at": "",
                "review_note": "",
                "updated_at": "",
            }

        key = self.review_record_service.key_for(
            image_path
        )

        record = self.review_records.get(key, {})

        return {
            "review_status": record.get(
                "review_status",
                "PENDING",
            ),
            "reviewed_at": record.get(
                "reviewed_at",
                "",
            ),
            "review_note": record.get(
                "review_note",
                "",
            ),
            "updated_at": record.get(
                "updated_at",
                "",
            ),
        }

    def _save_review_record(self, image_path, record):

        if self.review_record_service is None:

            raise ReviewRecordError(
                "审核记录服务尚未初始化。"
            )

        key = self.review_record_service.key_for(
            image_path
        )

        old_record = self.review_records.get(key)

        self.review_records[key] = dict(record)

        try:

            self.review_record_service.save_records(
                self.review_records
            )

        except ReviewRecordError:

            if old_record is None:
                self.review_records.pop(key, None)
            else:
                self.review_records[key] = old_record

            raise

    def _save_review_note_value(self, image_path, note):

        if image_path not in self.reports:
            return False

        record = self._get_review_record(image_path)

        note = note.strip()

        if note == record["review_note"]:
            return True

        record["review_note"] = note

        record["updated_at"] = (
            datetime.now().astimezone().isoformat(
                timespec="seconds"
            )
        )

        try:

            self._save_review_record(
                image_path,
                record,
            )

        except ReviewRecordError as error:

            QMessageBox.critical(
                self,
                "保存失败",
                str(error),
            )

            return False

        return True

    def save_current_review_note(self):

        image_path = self.current_review_note_image

        if image_path is None:
            return

        if not self._save_review_note_value(
            image_path,
            self.review_note_edit.text(),
        ):
            return

        if image_path in self.reports:

            self._populate_details(
                image_path,
                self.reports[image_path],
            )

        self.status_label.setText(
            f"{image_path.name}：审核备注已保存"
        )

    # =====================================================
    # 刷新图片审核列表
    # =====================================================

    def refresh_table(self):

        self.image_table.setRowCount(0)

        for image_path, report in self.reports.items():

            row = self.image_table.rowCount()

            self.image_table.insertRow(row)

            annotation_path = self.annotation_index.get(
                image_path.stem.casefold()
            )

            annotation_name = (
                annotation_path.name
                if annotation_path is not None
                else "未找到"
            )

            qc_status = report.overall_status.value

            review_record = self._get_review_record(
                image_path
            )

            review_status = review_record["review_status"]

            review_status_display = REVIEW_STATUS_LABELS.get(
                review_status,
                "待处理",
            )

            values = [
                image_path.name,
                annotation_name,
                qc_status,
                review_status_display,
            ]

            for column, value in enumerate(values):

                item = QTableWidgetItem(value)

                if column == 2:

                    if qc_status == "PASS":
                        item.setForeground(QColor("#27864A"))

                    elif qc_status == "WARNING":
                        item.setForeground(QColor("#C18A20"))

                    else:
                        item.setForeground(QColor("#D04444"))

                elif column == 3:

                    if review_status == "APPROVED":
                        item.setForeground(QColor("#27864A"))

                    elif review_status == "REJECTED":
                        item.setForeground(QColor("#D04444"))

                self.image_table.setItem(
                    row,
                    column,
                    item,
                )

        if self.image_table.rowCount() > 0:
            self.image_table.selectRow(0)

    # =====================================================
    # 更新质量检测统计
    # =====================================================

    def update_summary(self):

        counter = Counter(
            report.overall_status.value
            for report in self.reports.values()
        )

        self.pass_label.setText(
            f"PASS: {counter['PASS']}"
        )

        self.warning_label.setText(
            f"WARNING: {counter['WARNING']}"
        )

        self.fail_label.setText(
            f"FAIL: {counter['FAIL']}"
        )

        self.total_label.setText(
            f"TOTAL: {len(self.reports)}"
        )

    # =====================================================
    # 显示图片及检测详情
    # =====================================================

    def show_selected_report(
        self,
        current_row,
        current_column,
        previous_row,
        previous_column,
    ):

        if current_row < 0:
            return

        report_items = list(self.reports.items())

        if current_row >= len(report_items):
            return

        image_path, report = report_items[current_row]

        previous_image = self.current_review_note_image

        if (
            previous_image is not None
            and previous_image != image_path
        ):

            if not self._save_review_note_value(
                previous_image,
                self.review_note_edit.text(),
            ):

                if previous_row >= 0:

                    self.image_table.blockSignals(True)

                    self.image_table.selectRow(
                        previous_row
                    )

                    self.image_table.blockSignals(False)

                return

        self.current_review_note_image = image_path

        self.current_pixmap = QPixmap(
            str(image_path)
        )

        self.update_preview()

        self._populate_polygon_issues(report)

        self._populate_details(
            image_path,
            report,
        )

    def _populate_polygon_issues(self, report):
        """显示当前图片的异常对象，并将全部标注交给预览控件。"""

        self.preview_label.set_annotations(
            report.polygon_shapes
        )

        self.preview_label.set_selected_shape(None)

        self.polygon_issue_list.blockSignals(True)
        self.polygon_issue_list.clear()

        issues_by_shape = {}

        for issue in report.polygon_issues:

            issues_by_shape.setdefault(
                issue.shape_index,
                [],
            ).append(issue)

        if not report.polygon_shapes:

            item = QListWidgetItem(
                "没有可显示的标注对象。"
            )

            item.setFlags(Qt.ItemFlag.NoItemFlags)

            self.polygon_issue_list.addItem(item)

        elif not issues_by_shape:

            item = QListWidgetItem(
                "未发现标注异常。"
            )

            item.setFlags(Qt.ItemFlag.NoItemFlags)

            self.polygon_issue_list.addItem(item)

        else:

            shape_info_by_index = {
                shape.shape_index: shape
                for shape in report.polygon_shapes
            }

            for shape_index in sorted(issues_by_shape):

                issues = issues_by_shape[shape_index]

                shape_info = shape_info_by_index.get(
                    shape_index
                )

                if shape_info is None:
                    continue

                status = (
                    CheckStatus.FAIL
                    if any(
                        issue.status == CheckStatus.FAIL
                        for issue in issues
                    )
                    else CheckStatus.WARNING
                )

                messages = list(dict.fromkeys(
                    issue.message
                    for issue in issues
                ))

                message_text = "；".join(messages)

                item_text = (
                    f"[{status.value}] "
                    f"#{shape_index} "
                    f"{shape_info.label} "
                    f"({shape_info.shape_type})：{message_text}"
                )

                item = QListWidgetItem(item_text)

                item.setData(
                    Qt.ItemDataRole.UserRole,
                    shape_index,
                )

                item.setForeground(
                    QColor(
                        "#D04444"
                        if status == CheckStatus.FAIL
                        else "#C18A20"
                    )
                )

                self.polygon_issue_list.addItem(item)

        self.polygon_issue_list.setCurrentRow(-1)

        self.polygon_issue_list.blockSignals(False)

    def select_polygon_issue(self, row):
        """点击异常对象后，在图片上突出显示对应标注。"""

        item = self.polygon_issue_list.item(row)

        if item is None:
            self.preview_label.set_selected_shape(None)
            return

        shape_index = item.data(
            Qt.ItemDataRole.UserRole
        )

        if shape_index is None:
            self.preview_label.set_selected_shape(None)
            return

        self.preview_label.set_selected_shape(
            int(shape_index)
        )

    def _populate_details(self, image_path, report):
        """更新右侧质量检测详情及审核信息。"""

        self.detail_list.clear()

        self.detail_list.addItem(
            f"图片：{image_path.name}"
        )

        self.detail_list.addItem(
            f"总体状态：{report.overall_status.value}"
        )

        format_labels = {
            "labelme_json": "LabelMe JSON",
            "yolo_txt": "YOLO TXT",
        }

        type_labels = {
            "labelme": "LabelMe",
            "detection": "YOLO Detection",
            "segmentation": "YOLO Segmentation",
        }

        self.detail_list.addItem(
            f"标注格式：{format_labels.get(report.annotation_format, '未读取')}"
        )

        self.detail_list.addItem(
            f"标注类型：{type_labels.get(report.annotation_type, '未读取')}"
        )

        self.detail_list.addItem(
            f"标注对象数：{report.annotation_count}"
        )

        self.detail_list.addItem(
            f"图片尺寸：{report.image_width} × {report.image_height}"
        )

        self.detail_list.addItem(
            f"亮度：{report.brightness:.2f}"
            if report.brightness is not None
            else "亮度：无数据"
        )

        self.detail_list.addItem(
            f"对比度：{report.contrast:.2f}"
            if report.contrast is not None
            else "对比度：无数据"
        )

        self.detail_list.addItem(
            f"清晰度：{report.sharpness:.2f}"
            if report.sharpness is not None
            else "清晰度：无数据"
        )

        self.detail_list.addItem("—— 检测项目 ——")

        for check in report.checks:

            self.detail_list.addItem(
                f"[{check.status.value}] {check.name}：{check.message}"
            )

        review_record = self._get_review_record(
            image_path
        )

        review_status = review_record["review_status"]

        review_status_display = REVIEW_STATUS_LABELS.get(
            review_status,
            "待处理",
        )

        self.detail_list.addItem("—— 人工审核 ——")

        self.detail_list.addItem(
            f"审核状态：{review_status_display} ({review_status})"
        )

        if review_record["reviewed_at"]:

            self.detail_list.addItem(
                f"审核时间：{review_record['reviewed_at']}"
            )

        self.detail_list.addItem(
            f"审核备注：{review_record['review_note'] or '无'}"
        )

        self.review_note_edit.setText(
            review_record["review_note"]
        )

    # =====================================================
    # 图片预览
    # =====================================================

    def update_preview(self):
        """更新原图及标注叠加显示。"""

        self.preview_label.set_image(
            self.current_pixmap
        )

    def resizeEvent(self, event):

        super().resizeEvent(event)

        self.preview_label.update()

    # =====================================================
    # 人工审核状态
    # =====================================================

    def set_review_status(self, status):
        """修改并立即保存人工审核状态。"""

        if status not in REVIEW_STATUS_LABELS:
            return

        row = self.image_table.currentRow()

        if row < 0:

            QMessageBox.warning(
                self,
                "提示",
                "请先选择一张图片。",
            )

            return

        report_items = list(
            self.reports.items()
        )

        if row >= len(report_items):
            return

        image_path, report = report_items[row]

        if not self._save_review_note_value(
            image_path,
            self.review_note_edit.text(),
        ):
            return

        record = self._get_review_record(
            image_path
        )

        now = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

        record["review_status"] = status
        record["reviewed_at"] = now

        record["review_note"] = (
            self.review_note_edit.text().strip()
        )

        record["updated_at"] = now

        try:

            self._save_review_record(
                image_path,
                record,
            )

        except ReviewRecordError as error:

            QMessageBox.critical(
                self,
                "审核记录保存失败",
                str(error),
            )

            return

        self.image_table.setItem(
            row,
            3,
            QTableWidgetItem(
                REVIEW_STATUS_LABELS[status]
            ),
        )

        self._populate_details(
            image_path,
            report,
        )

        self.status_label.setText(
            f"{image_path.name}：人工审核状态已保存为 "
            f"{REVIEW_STATUS_LABELS[status]}"
        )

    # =====================================================
    # 导出 CSV 质量报告
    # =====================================================

    def export_report(self):

        if not self.reports:
            return

        if self.current_review_note_image is not None:

            if not self._save_review_note_value(
                self.current_review_note_image,
                self.review_note_edit.text(),
            ):
                return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出质量检测报告",
            str(Path.home() / "qc_report.csv"),
            "CSV Files (*.csv)",
        )

        if not file_path:
            return

        try:

            with open(
                file_path,
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    "image_name",
                    "annotation_name",
                    "qc_status",
                    "review_status",
                    "reviewed_at",
                    "review_note",
                    "image_width",
                    "image_height",
                    "brightness",
                    "contrast",
                    "sharpness",
                    "annotation_format",
                    "annotation_type",
                    "annotation_count",
                    "annotation_issues",
                    "check_details",
                ])

                for image_path, report in self.reports.items():

                    annotation_path = self.annotation_index.get(
                        image_path.stem.casefold()
                    )

                    annotation_name = (
                        annotation_path.name
                        if annotation_path is not None
                        else ""
                    )

                    review_record = self._get_review_record(
                        image_path
                    )

                    details = " | ".join(
                        f"{item.name}: {item.status.value} - {item.message}"
                        for item in report.checks
                    )

                    annotation_issues = " | ".join(
                        f"#{item.shape_index} {item.issue_type}: {item.message}"
                        for item in report.polygon_issues
                    )

                    writer.writerow([
                        image_path.name,
                        annotation_name,
                        report.overall_status.value,
                        review_record["review_status"],
                        review_record["reviewed_at"],
                        review_record["review_note"],
                        report.image_width,
                        report.image_height,
                        report.brightness,
                        report.contrast,
                        report.sharpness,
                        report.annotation_format or "",
                        report.annotation_type or "",
                        report.annotation_count,
                        annotation_issues,
                        details,
                    ])

        except OSError as error:

            QMessageBox.critical(
                self,
                "导出失败",
                str(error),
            )

            return

        QMessageBox.information(
            self,
            "导出成功",
            f"质量报告已保存：\n{file_path}",
        )