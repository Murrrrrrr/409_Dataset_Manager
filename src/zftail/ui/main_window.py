from pathlib import Path

from PySide6.QtCore import Qt, QSize
from zftail.services.labelme_launcher import LabelMeLauncher
from zftail.ui.review_page import ReviewPage
from PySide6.QtGui import QPixmap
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
)

# 支持的图片格式
IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("409数据集管理器")
        self.resize(1100, 720)

        # 当前图片文件夹
        self.current_folder = None

        # 当前预览图片
        self.current_pixmap = QPixmap()

        # LabelMe 进程
        self.labelme_launcher = LabelMeLauncher(self)
        self.review_dialog = None

        self.init_ui()

    def init_ui(self):
        # 顶部工具栏
        self.import_button = QPushButton("导入图片文件夹")
        self.import_button.clicked.connect(self.select_image_folder)

        self.annotate_button = QPushButton("开始标注")
        self.annotate_button.clicked.connect(self.start_labelme)

        self.review_button = QPushButton("质量检测")
        self.review_button.clicked.connect(self.open_review_page)

        self.folder_label = QLabel("未选择图片文件夹")

        top_layout = QHBoxLayout()
        top_layout.addWidget(self.import_button)
        top_layout.addWidget(self.annotate_button)
        top_layout.addWidget(self.review_button)
        top_layout.addWidget(self.folder_label)

        # 左侧图片列表
        self.image_list = QListWidget()
        self.image_list.setMinimumWidth(250)
        self.image_list.currentItemChanged.connect(self.show_selected_image)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_title = QLabel("图片列表")
        left_layout.addWidget(left_title)
        left_layout.addWidget(self.image_list)

        # 右侧图片预览
        self.preview_label = QLabel("请先导入图片文件夹")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(500, 400)
        self.preview_label.setStyleSheet(
            """
            QLabel {
                background-color: #252525;
                color: white;
                border: 1px solid #555555;
            }
            """
        )

        # 主体布局
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(self.preview_label)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

        # 主窗口布局
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        main_layout.addLayout(top_layout)
        main_layout.addWidget(splitter)

        self.setCentralWidget(main_widget)

        self.statusBar().showMessage("欢迎使用409数据集管理器")

    # 选择图片文件夹
    def select_image_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "选择图片文件夹",
            str(Path.home())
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
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda path: path.name.casefold()
        )

        self.image_list.clear()
        self.current_pixmap = QPixmap()
        self.preview_label.clear()

        self.current_folder = folder_path
        self.folder_label.setText(str(folder_path))

        if not image_paths:
            self.preview_label.setText("该文件夹中没有支持的图片（png/jpg/jpeg）")
            self.statusBar().showMessage("没有找到可用图片")
            return

        # 将图片添加到左侧列表
        for image_path in image_paths:
            item = QListWidgetItem(image_path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(image_path))
            self.image_list.addItem(item)

        # 自动选择第一张图片
        self.image_list.setCurrentRow(0)
        self.statusBar().showMessage(f"成功导入 {len(image_paths)} 张图片")

    # 显示选中图片
    def show_selected_image(self, current, previous=None):
        if current is None:
            return

        image_path = current.data(Qt.ItemDataRole.UserRole)
        self.current_pixmap = QPixmap(image_path)

        if self.current_pixmap.isNull():
            self.preview_label.setText("图片无法读取")
            self.statusBar().showMessage("图片读取失败")
            return

        self.update_preview()
        self.statusBar().showMessage(f"当前图片：{Path(image_path).name}")

    def start_labelme(self):
        """使用 LabelMe 打开当前选中的图片。"""

        current_item = self.image_list.currentItem()

        if current_item is None:
            QMessageBox.warning(
                self,
                "提示",
                "请先选择一张图片。"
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
                str(error)
            )
            return

        except RuntimeError as error:
            QMessageBox.warning(
                self,
                "LabelMe 启动提示",
                str(error)
            )
            return

        self.statusBar().showMessage(
            f"已启动 LabelMe：{image_path.name}"
        )

    def open_review_page(self):
        """打开质量检测窗口"""
        if self.review_dialog is None:
            self.review_dialog = QDialog(self)

            self.review_dialog.setWindowTitle(
                "ZFTail Studio - Quality Review"
            )

            self.review_dialog.resize(1250, 850)

            layout = QVBoxLayout(self.review_dialog)

            self.review_page = ReviewPage(
                self.review_dialog
            )

            layout.addWidget(self.review_page)

        self.review_dialog.show()
        self.review_dialog.raise_()
        self.review_dialog.activateWindow()

    # 自适应图片预览
    def update_preview(self):
        if self.current_pixmap.isNull():
            return

        available_size = self.preview_label.size() - QSize(24, 24)

        if available_size.width() <= 0 or available_size.height() <= 0:
            return

        scaled_pixmap = self.current_pixmap.scaled(
            available_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(scaled_pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_preview()