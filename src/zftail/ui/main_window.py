"""409 数据集管理器：在已验收主窗口上增加图片整理工具。"""

import sys
import tomllib

from importlib.metadata import (
    PackageNotFoundError,
    version,
)

from pathlib import Path

from PySide6.QtCore import (
    Qt,
    QThread,
    QUrl,
    Signal,
)

from PySide6.QtGui import (
    QDesktopServices,
    QPixmap,
    QShortcut,
)

from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from zftail.services.batch_editor import build

from zftail.ui.main_window_base import (
    MainWindow as BaseWindow,
    ZoomableImageLabel,
)

from zftail.ui.negative_samples import run as negatives


def button(layout, title, slot):

    b = QPushButton(title)

    b.clicked.connect(slot)

    layout.addWidget(b)

    return b


def accent(b):

    b.setStyleSheet(
        """
        QPushButton {
            background: #176461;
            color: white;
            border-radius: 5px;
            padding: 5px 10px;
            font-weight: 600;
        }

        QPushButton:hover {
            background: #117773;
        }

        QPushButton:disabled {
            background: #819c9a;
        }
        """
    )


class CopyTask(QThread):

    progress = Signal(int)

    def run(self):

        try:

            self.result = build(
                self.rows,
                self.folder,
                self.progress.emit
            )

        except Exception as exc:

            self.error = str(exc)


class Editor(QDialog):

    def __init__(self, parent, paths):

        super().__init__(parent)

        self.setWindowTitle(
            "整理图片 · 另存为独立批次"
        )

        self.resize(940, 580)

        self.task = None
        self.output = None

        root = QVBoxLayout(self)

        root.addWidget(
            QLabel(
                "双击“新主名”改名，扩展名自动保留。"
                "移除仅影响本次清单。"
            )
        )

        row = QHBoxLayout()

        root.addLayout(row)

        self.actions = [
            button(
                row,
                "批量添加图片",
                self.pick
            ),
            button(
                row,
                "指定选中行的标注目录",
                self.assign
            ),
            button(
                row,
                "移除选中行",
                self.remove
            ),
        ]

        row.addStretch()

        self.count = QLabel()

        row.addWidget(self.count)

        # 图片管理表格
        self.table = QTableWidget(0, 3)

        self.table.setHorizontalHeaderLabels([
            "原图路径",
            "新主名",
            "标注目录"
        ])

        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        self.table.setAlternatingRowColors(True)

        self.table.setColumnWidth(0, 380)
        self.table.setColumnWidth(1, 200)

        self.table.horizontalHeader().setStretchLastSection(
            True
        )

        root.addWidget(self.table)

        # 后台复制进度
        self.bar = QProgressBar()

        self.bar.hide()

        root.addWidget(self.bar)

        row = QHBoxLayout()

        root.addLayout(row)

        row.addWidget(
            QLabel(
                "自定义标注目录请手动指定。"
                "新批次需要重新划分。"
            )
        )

        row.addStretch()

        self.actions.append(
            button(
                row,
                "取消",
                self.reject
            )
        )

        self.actions.append(
            button(
                row,
                "另存并打开…",
                self.save
            )
        )

        accent(self.actions[-1])

        for action in self.actions:

            action.setAutoDefault(False)

        self.add(paths)

    def add(self, paths):

        t = self.table

        seen = {
            t.item(i, 0).text()
            for i in range(t.rowCount())
        }

        for path in paths:

            if str(path) in seen:

                continue

            seen.add(str(path))

            i = t.rowCount()

            t.insertRow(i)

            for j, value in enumerate((
                str(path),
                Path(path).stem,
                "自动查找"
            )):

                item = QTableWidgetItem(value)

                if j != 1:

                    item.setFlags(
                        item.flags()
                        & ~Qt.ItemFlag.ItemIsEditable
                    )

                    item.setToolTip(value)

                t.setItem(
                    i,
                    j,
                    item
                )

        self.count.setText(
            f"{t.rowCount()} 张"
        )

    def pick(self):

        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择图片，可多次添加",
            "",
            "图片 (*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG)"
        )

        self.add(files)

    def selected(self):

        rows = [
            x.row()
            for x in (
                self.table
                .selectionModel()
                .selectedRows()
            )
        ]

        if not rows:

            QMessageBox.information(
                self,
                "提示",
                "请先选择一行或多行。"
            )

        return rows

    def assign(self):

        rows = self.selected()

        if not rows:

            return

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择真实标注目录"
        )

        if folder:

            for i in rows:

                item = self.table.item(i, 2)

                item.setText(folder)

                item.setToolTip(folder)

    def remove(self):

        for i in sorted(
            self.selected(),
            reverse=True
        ):

            self.table.removeRow(i)

        self.add([])

    def save(self):

        t = self.table

        if not t.rowCount():

            QMessageBox.information(
                self,
                "提示",
                "请先添加图片。"
            )

            return

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择新批次的父目录"
        )

        if not folder:

            return

        task = CopyTask(self)

        task.rows = []

        for i in range(t.rowCount()):

            p, name, d = (
                t.item(i, j).text()
                for j in range(3)
            )

            task.rows.append((
                Path(p),
                name,
                None if d == "自动查找"
                else Path(d)
            ))

        task.folder = folder
        task.error = None

        self.task = task

        self.bar.setRange(
            0,
            len(task.rows)
        )

        self.bar.setValue(0)

        self.bar.show()

        for widget in [
            t,
            *self.actions
        ]:

            widget.setEnabled(False)

        task.progress.connect(
            self.bar.setValue
        )

        task.finished.connect(
            self.done_copy
        )

        task.start()

    def done_copy(self):

        task, self.task = (
            self.task,
            None
        )

        task.deleteLater()

        if task.error is None:

            self.output = task.result

            self.accept()

        else:

            self.bar.hide()

            for widget in [
                self.table,
                *self.actions
            ]:

                widget.setEnabled(True)

            QMessageBox.warning(
                self,
                "无法生成批次",
                task.error
            )

    def reject(self):

        if self.task is None:

            super().reject()


class MainWindow(BaseWindow):

    def __init__(self):

        super().__init__()

        self.working = False

        # 第二行工具栏
        tools = QHBoxLayout()

        layout = self.centralWidget().layout()

        top = layout.itemAt(0).layout()

        top.removeWidget(
            self.folder_label
        )

        top.addStretch()

        layout.insertLayout(
            1,
            tools
        )

        layout.insertWidget(
            2,
            self.folder_label
        )

        self.folder_label.setTextFormat(
            Qt.TextFormat.PlainText
        )

        self.folder_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self.image_list.setAlternatingRowColors(
            True
        )

        accent(self.import_button)

        # 文件名搜索
        self.search = QLineEdit()

        self.search.setPlaceholderText(
            "搜索文件名"
        )

        self.search.setClearButtonEnabled(
            True
        )

        self.search.textChanged.connect(
            self.filter_items
        )

        tools.addWidget(
            self.search,
            1
        )

        # 图片数量
        self.count = QLabel("0 / 0")

        tools.addWidget(self.count)

        # 管理功能按钮
        button(
            tools,
            "刷新",
            self.refresh
        ).setToolTip(
            "刷新当前目录（F5）"
        )

        button(
            tools,
            "批量导入与整理",
            self.organize
        )

        button(
            tools,
            "生成负样本",
            self.negative
        )

        button(
            tools,
            "打开目录",
            self.open_folder
        )

        button(
            tools,
            "关于",
            self.about
        )

        # 快捷键
        QShortcut(
            "F5",
            self,
            activated=self.refresh
        )

        QShortcut(
            "Ctrl+F",
            self,
            activated=self.search.setFocus
        )

    def filter_items(self):

        q = (
            self.search.text()
            .strip()
            .casefold()
        )

        first = -1
        n = 0

        for i in range(
            self.image_list.count()
        ):

            item = self.image_list.item(i)

            show = q in item.text().casefold()

            item.setHidden(not show)

            if show:

                n += 1

                if first == -1:

                    first = i

        current = (
            self.image_list.currentItem()
        )

        if n and (
            current is None
            or current.isHidden()
        ):

            self.image_list.setCurrentRow(
                first
            )

        elif (
            not n
            and self.image_list.count()
        ):

            self.image_list.setCurrentRow(-1)

            self.current_pixmap = QPixmap()

            self.preview_label.set_source_pixmap(
                None,
                "没有匹配的图片"
            )

            self.statusBar().showMessage(
                "没有匹配的图片"
            )

        self.count.setText(
            f"{n} / {self.image_list.count()}"
        )

    def load_image_folder(self, folder):

        try:

            path = Path(folder).resolve(
                strict=True
            )

            same = (
                self.current_folder == path
            )

            old = (
                self.image_list.currentItem()
            )

            name = (
                old.text()
                if same and old
                else None
            )

            super().load_image_folder(path)

        except (
            OSError,
            RuntimeError
        ) as e:

            QMessageBox.warning(
                self,
                "无法读取目录",
                str(e)
            )

            return

        if not same:

            self.search.clear()

        if name:

            found = self.image_list.findItems(
                name,
                Qt.MatchFlag.MatchExactly
            )

            if found:

                self.image_list.setCurrentItem(
                    found[0]
                )

        self.filter_items()

    def refresh(self):

        if self.current_folder:

            self.load_image_folder(
                self.current_folder
            )

            page = self.dataset_split_dialog

            if page and not page.busy:

                page.invalidate_plan()

        else:

            self.select_image_folder()

    def open_folder(self):

        if not self.current_folder:

            self.select_image_folder()

        elif not QDesktopServices.openUrl(
            QUrl.fromLocalFile(
                str(self.current_folder)
            )
        ):

            QMessageBox.warning(
                self,
                "提示",
                "无法打开当前目录。"
            )

    def available(self):

        if self.working:

            return False

        if self.labelme_launcher.is_running():

            QMessageBox.information(
                self,
                "提示",
                "请先保存并关闭 LabelMe。"
            )

            return False

        for d in (
            self.review_dialog,
            self.statistics_dialog,
            self.coco_export_dialog,
            self.dataset_split_dialog,
            self.training_export_dialog
        ):

            if d and (
                d.isVisible()
                or getattr(d, "busy", False)
                or getattr(d, "_thread", None)
                is not None
            ):

                QMessageBox.information(
                    self,
                    "提示",
                    "请先完成任务并关闭其他操作页面。"
                )

                return False

        return True

    def organize(self):

        if not self.available():

            return

        paths = [
            self.image_list.item(i).data(
                Qt.ItemDataRole.UserRole
            )
            for i in range(
                self.image_list.count()
            )
        ]

        dialog = Editor(
            self,
            paths
        )

        self.working = True

        try:

            if dialog.exec():

                # 清除原数据集的页面状态
                for d in (
                    self.review_dialog,
                    self.statistics_dialog,
                    self.coco_export_dialog,
                    self.dataset_split_dialog,
                    self.training_export_dialog
                ):

                    if d is not None:

                        d.deleteLater()

                self.review_dialog = None
                self.review_page = None
                self.statistics_dialog = None

                self.coco_export_dialog = None
                self.dataset_split_dialog = None

                self.training_export_dialog = None
                self.training_export_last_split = None
                self.training_export_folder = None

                self.load_image_folder(
                    dialog.output
                )

                self.statusBar().showMessage(
                    f"已另存至 {dialog.output}，"
                    "请重新检查并划分"
                )

        finally:

            self.working = False

            dialog.deleteLater()

    def negative(self):

        if not self.available():

            return

        self.working = True

        self.setEnabled(False)

        try:

            negatives()

            if self.dataset_split_dialog:

                self.dataset_split_dialog.invalidate_plan()

            self.statusBar().showMessage(
                "如有新标注，请重新质检、审核并划分。"
            )

        finally:

            self.setEnabled(True)

            self.working = False

    def about(self):

        try:

            v = version(
                "409-dataset-manager"
            )

        except PackageNotFoundError:

            try:

                path = (
                    Path(__file__).resolve().parents[3]
                    / "pyproject.toml"
                )

                v = tomllib.loads(
                    path.read_text(
                        encoding="utf-8"
                    )
                )["project"]["version"]

            except (
                OSError,
                KeyError,
                ValueError
            ):

                v = "未识别"

        QMessageBox.about(
            self,
            "关于",
            f"ZFTail Studio  {v}\n"
            "409数据集管理器\n"
            f"Python {sys.version.split()[0]}"
        )

    def closeEvent(self, event):

        if self.working:

            event.ignore()

            return

        if any(
            getattr(d, "_thread", None) is not None
            or getattr(d, "busy", False)
            for d in (
                self.coco_export_dialog,
                self.statistics_dialog
            )
        ):

            QMessageBox.warning(
                self,
                "任务进行中",
                "请等待统计或导出结束。"
            )

            event.ignore()

            return

        super().closeEvent(event)