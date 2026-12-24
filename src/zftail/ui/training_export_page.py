"""标准训练数据集导出和完整性验证工作台。"""

import json
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QThread, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QCheckBox, QComboBox, QDialog,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton,
    QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from zftail.services.coco_split_exporter import COCOSplitExporter
from zftail.services.dataset_integrity_checker import DatasetIntegrityChecker
from zftail.services.yolo_exporter import YOLOExporter


SPLITS = ("train", "val", "test")
SPLIT_NAMES = {"train": "训练集", "val": "验证集", "test": "测试集"}
FORMATS = {
    "yolo_detection": "YOLO Detection",
    "yolo_segmentation": "YOLO Segmentation",
    "coco": "COCO",
}
CATEGORY_NAMES = {
    "vessel": "血管",
    "tissue_region": "组织区域",
    "red_blood_cell": "红细胞",
    "white_blood_cell": "白细胞",
    "platelet": "血小板",
}
TASK_NAMES = {"detection": "目标检测", "segmentation": "实例分割"}


def read_report(path):
    """读取报告供界面显示；报告不可读不等于导出失败。"""
    try:
        path = Path(path)
        if path.resolve() != path or not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, RuntimeError):
        return None


class TrainingExportTask(QThread):
    """工作线程仅调用服务，不操作任何 GUI 控件。"""

    stage_changed = Signal(str)

    def __init__(self, operation, arguments, parent=None):
        super().__init__(parent)
        self.operation = operation
        self.arguments = arguments
        self.dataset_dir = None
        self.report_path = None
        self.export_report = None
        self.validation = None
        self.export_succeeded = False
        self.error = None

    def run(self):
        args = self.arguments
        try:
            if self.operation == "export":
                self.stage_changed.emit("正在转换标注、复制图片并校验文件……")
                fmt = args["format"]
                kwargs = {
                    "split_manifest_path": args["manifest"],
                    "output_dir": args["directory"],
                    "allow_missing_background": args["allow_missing"],
                }
                if fmt == "coco":
                    path = COCOSplitExporter().export_dataset(**kwargs)
                else:
                    path = YOLOExporter().export_dataset(
                        target_format=fmt, **kwargs
                    )
                self.report_path = Path(path)
                self.dataset_dir = self.report_path.parent.parent
                self.export_succeeded = True
                if args["auto_validate"]:
                    self.stage_changed.emit("导出完成，正在进行完整性验证……")
                    self.validation = DatasetIntegrityChecker().validate_dataset(
                        self.dataset_dir
                    )
            elif self.operation == "validate":
                self.dataset_dir = Path(args["directory"])
                path = self.dataset_dir / "metadata" / "export_report.json"
                if path.resolve() == path and path.is_file():
                    self.report_path = path
                self.stage_changed.emit("正在检查最终数据集及导出清单……")
                self.validation = DatasetIntegrityChecker().validate_dataset(
                    self.dataset_dir, task=args["task"]
                )
            else:
                raise ValueError("未知任务类型。")
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            failure_path = getattr(error, "report_path", None)
            if failure_path:
                self.report_path = Path(failure_path).resolve()
        finally:
            if self.report_path:
                self.export_report = read_report(self.report_path)


class TrainingExportPage(QDialog):
    """使用既有划分清单导出数据集，或复验本软件的导出结果。"""

    def __init__(self, split_manifest_path=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("409数据集管理器 —— 训练数据集导出与验证")
        self.resize(1100, 780)
        self.setMinimumSize(840, 600)
        self.setModal(False)
        self.setSizeGripEnabled(True)

        self.project_root = Path(__file__).resolve().parents[3]
        self.task = None
        self.last_dataset_dir = None
        self.last_report_path = None
        self.last_validation = None
        self.suggested_output = ""
        self.init_ui()

        default = (
            self.project_root / "workspace_data" / "exports" /
            "dataset_split" / "metadata" / "split_manifest.json"
        )
        if split_manifest_path is not None:
            self.set_split_manifest(split_manifest_path)
        elif default.is_file():
            self.set_split_manifest(default)
        self.update_controls()

    @property
    def busy(self):
        return self.task is not None

    @staticmethod
    def plain_label(text=""):
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        return label

    @staticmethod
    def path_row(form, title, button_text, callback, editable=False):
        edit = QLineEdit()
        edit.setReadOnly(not editable)
        button = QPushButton(button_text)
        button.clicked.connect(callback)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        form.addRow(title, row)
        return edit

    def init_ui(self):
        root = QVBoxLayout(self)
        self.input_tabs = QTabWidget()
        export_tab = QWidget()
        layout = QVBoxLayout(export_tab)
        config = QGroupBox("导出设置")
        form = QFormLayout(config)

        self.manifest = self.path_row(
            form, "数据集划分清单", "浏览…", self.choose_manifest
        )
        self.format_combo = QComboBox()
        self.format_combo.addItem("YOLO Detection（目标检测）", "yolo_detection")
        self.format_combo.addItem("YOLO Segmentation（实例分割）", "yolo_segmentation")
        self.format_combo.addItem("COCO（检测 / 分割）", "coco")
        form.addRow("目标格式", self.format_combo)
        self.output = self.path_row(
            form, "输出目录", "选择父目录…", self.choose_output_parent,
            editable=True
        )
        self.output.setPlaceholderText("可填写尚未创建的目录，不能覆盖已有数据集")
        self.allow_missing = QCheckBox("已人工确认缺少标注的图片均为背景负样本")
        self.allow_missing.setToolTip(
            "空标注文件不需要勾选。只有确认缺失标注的全部图片没有目标时才可启用。"
        )
        form.addRow("负样本", self.allow_missing)
        self.auto_validate = QCheckBox("导出完成后自动进行完整性验证")
        self.auto_validate.setChecked(True)
        form.addRow("自动验证", self.auto_validate)
        layout.addWidget(config)
        self.export_button = QPushButton("开始导出")
        self.export_button.clicked.connect(self.start_export)
        note = self.plain_label(
            "COCO 按源标注生成检测框或轮廓；矩形标注不等于真实分割轮廓。"
        )
        actions = QHBoxLayout()
        actions.addWidget(note, 1)
        actions.addWidget(self.export_button)
        layout.addLayout(actions)
        self.input_tabs.addTab(export_tab, "导出训练数据集")

        validate_tab = QWidget()
        layout = QVBoxLayout(validate_tab)
        config = QGroupBox("验证设置")
        form = QFormLayout(config)
        self.validate_dir = self.path_row(
            form, "最终数据集根目录", "浏览…", self.choose_validate_dir
        )
        self.validate_task = QComboBox()
        self.validate_task.addItem("自动识别（推荐）", "auto")
        self.validate_task.addItem("目标检测", "detection")
        self.validate_task.addItem("实例分割", "segmentation")
        form.addRow("验证任务", self.validate_task)
        layout.addWidget(config)
        self.validate_button = QPushButton("开始完整性验证")
        self.validate_button.clicked.connect(self.start_validation)
        actions = QHBoxLayout()
        actions.addWidget(self.plain_label(
            "选择本软件最终导出的数据集，而非原始图像或仅完成划分的目录。"
        ), 1)
        actions.addWidget(self.validate_button)
        layout.addLayout(actions)
        layout.addStretch()
        self.input_tabs.addTab(validate_tab, "验证已有导出结果")
        root.addWidget(self.input_tabs)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        root.addWidget(self.progress)
        self.status = self.plain_label("请选择数据集划分清单，或切换到验证页面。")
        root.addWidget(self.status)

        results = QGroupBox("执行结果")
        results_layout = QVBoxLayout(results)
        self.result_location = self.plain_label("结果目录：—")
        results_layout.addWidget(self.result_location)
        self.result_status = self.plain_label("尚未执行任务")
        results_layout.addWidget(self.result_status)
        self.ready_status = self.plain_label("")
        results_layout.addWidget(self.ready_status)

        self.result_tabs = QTabWidget()
        self.summary = self.make_table(
            ["子集", "图片数量", "标注对象", "背景样本"], stretch=True
        )
        self.classes = self.make_table(
            ["类别", "YOLO / COCO ID", "Train", "Val", "Test", "合计"],
            stretch=True
        )
        header = self.classes.horizontalHeader()
        for col in range(1, self.classes.columnCount()):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.issues = self.make_table(
            ["级别", "来源", "子集", "文件", "问题说明"]
        )
        for table, title in (
            (self.summary, "子集统计"), (self.classes, "类别分布"),
            (self.issues, "警告与异常"),
        ):
            self.result_tabs.addTab(table, title)
        results_layout.addWidget(self.result_tabs, 1)

        row = QHBoxLayout()
        self.open_dir_button = QPushButton("打开输出目录")
        self.open_report_button = QPushButton("打开导出报告")
        self.save_report_button = QPushButton("保存验证报告")
        for button, handler in (
            (self.open_dir_button, self.open_output),
            (self.open_report_button, self.open_export_report),
            (self.save_report_button, self.save_validation_report),
        ):
            button.clicked.connect(handler)
            row.addWidget(button)
        row.addStretch()
        results_layout.addLayout(row)
        root.addWidget(results, 1)

        self.format_combo.currentIndexChanged.connect(self.update_suggested_output)
        for edit in (self.manifest, self.output, self.validate_dir):
            edit.textChanged.connect(self.update_controls)

    @staticmethod
    def make_table(headers, stretch=False):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        header = table.horizontalHeader()
        if stretch:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        else:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            header.setStretchLastSection(True)
            for col, width in enumerate((78, 90, 86, 220)):
                table.setColumnWidth(col, width)
        return table

    @staticmethod
    def fill_table(table, rows):
        table.setUpdatesEnabled(False)
        try:
            table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    text = str(value)
                    item = QTableWidgetItem(text)
                    item.setToolTip(text)
                    table.setItem(i, j, item)
        finally:
            table.setUpdatesEnabled(True)

    def set_split_manifest(self, path):
        if self.busy:
            return
        try:
            p = Path(path).expanduser().resolve()
            if (p.name != "split_manifest.json" or p.parent.name != "metadata"
                    or not p.is_file()):
                raise ValueError("请选择划分目录中的 metadata/split_manifest.json。")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "划分清单无效", str(error))
            return
        self.manifest.setText(str(p))
        self.allow_missing.setChecked(False)
        self.update_suggested_output()

    def update_suggested_output(self, *args):
        if not self.manifest.text():
            return
        split_dir = Path(self.manifest.text()).parent.parent
        name = f"{split_dir.name}_{self.format_combo.currentData()}"
        new_path = str(split_dir.parent / name)
        replace = not self.output.text().strip() or self.output.text() == self.suggested_output
        self.suggested_output = new_path
        if replace:
            self.output.setText(new_path)

    def choose_manifest(self):
        start = self.manifest.text() or str(self.project_root / "workspace_data")
        path, _ = QFileDialog.getOpenFileName(
            self, "选择数据集划分清单", start, "划分清单 (*.json)"
        )
        if path:
            self.set_split_manifest(path)

    def choose_output_parent(self):
        current = self.output.text().strip()
        start = str(Path(current).expanduser().parent) if current else str(self.project_root)
        folder = QFileDialog.getExistingDirectory(self, "选择输出父目录", start)
        if folder:
            name = Path(self.suggested_output).name if self.suggested_output else (
                "training_" + self.format_combo.currentData()
            )
            self.output.setText(str(Path(folder) / name))

    def choose_validate_dir(self):
        start = self.validate_dir.text() or self.output.text() or str(self.project_root)
        folder = QFileDialog.getExistingDirectory(self, "选择最终数据集目录", start)
        if folder:
            self.validate_dir.setText(folder)

    def start_export(self):
        if self.busy:
            return
        try:
            if not self.manifest.text() or not self.output.text().strip():
                raise ValueError("请选择划分清单并填写输出目录。")
            manifest = Path(self.manifest.text()).expanduser().resolve()
            out = Path(self.output.text().strip()).expanduser().resolve()
            if not manifest.is_file():
                raise ValueError("划分清单不存在。")
            if out.exists() and (not out.is_dir() or any(out.iterdir())):
                raise ValueError("输出目录必须不存在或为空，请更换目录。")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "导出设置有误", str(error))
            return

        if self.allow_missing.isChecked():
            answer = QMessageBox.question(
                self, "确认背景负样本",
                "请确认所有缺少标注文件的图片均不含待标注目标。"
                "\n启用后，缺失标注将按背景样本导出。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.launch("export", {
            "manifest": manifest,
            "directory": out,
            "format": self.format_combo.currentData(),
            "allow_missing": self.allow_missing.isChecked(),
            "auto_validate": self.auto_validate.isChecked(),
        })

    def start_validation(self):
        if self.busy:
            return
        try:
            if not self.validate_dir.text().strip():
                raise ValueError("请选择最终数据集根目录。")
            folder = Path(self.validate_dir.text()).expanduser().resolve()
            if not folder.is_dir():
                raise ValueError("数据集根目录不存在。")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "验证设置有误", str(error))
            return
        task = self.validate_task.currentData()
        self.launch("validate", {
            "directory": folder,
            "task": None if task == "auto" else task,
        })

    def launch(self, operation, arguments):
        self.last_dataset_dir = None
        self.last_report_path = None
        self.last_validation = None
        self.result_location.setText("结果目录：—")
        self.set_result_status("任务进行中", "")
        self.ready_status.clear()
        for table in (self.summary, self.classes, self.issues):
            table.setRowCount(0)
        self.task = TrainingExportTask(operation, arguments, self)
        self.task.stage_changed.connect(self.status.setText)
        self.task.finished.connect(self.task_finished)
        self.status.setText("正在后台运行，请等待任务完成……")
        self.update_controls()
        self.task.start()

    def task_finished(self):
        task = self.task
        if task is None:
            return
        self.task = None
        try:
            self.last_dataset_dir = task.dataset_dir
            self.last_report_path = task.report_path
            self.last_validation = task.validation
            if self.last_dataset_dir:
                self.result_location.setText("结果目录：" + str(self.last_dataset_dir))
            if task.export_succeeded:
                self.validate_dir.setText(str(task.dataset_dir))
            self.show_result(task)
        finally:
            task.deleteLater()
            self.update_controls()

    def set_result_status(self, text, status):
        self.result_status.setText(text)
        colors = {
            "PASS": "#257A40", "WARNING": "#AB6500", "FAIL": "#B33A36",
        }
        color = colors.get(status)
        self.result_status.setStyleSheet(
            f"font-weight: bold; color: {color};" if color else "font-weight: bold;"
        )

    def show_result(self, task):
        report = task.export_report or {}
        validation = task.validation
        success = report.get("status") == "SUCCESS" or task.export_succeeded
        issues = []
        warnings = report.get("warnings")
        for warning in warnings if isinstance(warnings, list) else []:
            issues.append(("警告", "导出", "—", "—", str(warning)))
        errors = report.get("issues")
        for item in errors if isinstance(errors, list) else []:
            if isinstance(item, dict):
                issues.append((
                    "错误", "导出", SPLIT_NAMES.get(str(item.get("split")), "—"),
                    item.get("image") or item.get("file") or "—",
                    item.get("reason") or item.get("message") or str(item),
                ))
            else:
                issues.append(("错误", "导出", "—", "—", str(item)))
        if report.get("fatal_error"):
            issues.append(("错误", "导出", "—", "—", report["fatal_error"]))
        if task.error:
            issues.append(("错误", "任务", "—", "—", task.error))

        if validation is not None:
            status = validation["status"]
            title = {"PASS": "通过", "WARNING": "存在警告", "FAIL": "失败"}.get(status, status)
            prefix = "导出成功 · " if task.export_succeeded else ""
            self.set_result_status(
                f"{prefix}完整性验证：{title}（{status}）"
                f"    错误 {validation['error_count']} 项"
                f"    警告 {validation['warning_count']} 项", status
            )
            ready = "满足" if validation["structurally_ready"] else "不满足"
            group = "已检查" if validation["group_checked"] else "未检查或未确认"
            fmt = FORMATS.get(validation["format"], "未识别")
            target = TASK_NAMES.get(validation["task"], "未识别")
            tip = "；失败时统计可能不完整" if status == "FAIL" else ""
            self.ready_status.setText(
                f"{fmt} / {target} | 基本训练数据结构：{ready}"
                f" | 分组清单：{group} | 训练框架实际读取：未检查{tip}"
            )
            for item in validation["issues"]:
                issues.append((
                    "错误" if item["level"] == "ERROR" else "警告",
                    "验证", SPLIT_NAMES.get(item["split"], "—"),
                    item["file"] or "—", item["message"],
                ))
            self.show_statistics(validation["splits"], report)
            self.status.setText(
                "完整性验证已结束，现可保存验证报告。"
                "该结果不等同于训练框架加载测试。"
            )
        elif task.error:
            if task.export_succeeded:
                self.set_result_status("导出成功，但后续验证任务异常", "FAIL")
                self.show_statistics(report.get("splits", {}), report)
            else:
                self.set_result_status("任务执行失败", "FAIL")
            self.status.setText(task.error)
        elif success:
            self.set_result_status("导出成功（尚未执行完整性验证）", "WARNING")
            self.show_statistics(report.get("splits", {}), report)
            self.status.setText("导出已完成，可切换到“验证已有导出结果”进行验证。")
            if not report:
                self.ready_status.setText("导出报告无法读取，统计不可用。")
        self.fill_table(self.issues, issues)
        self.result_tabs.setCurrentIndex(
            2 if task.error or (validation and validation["status"] == "FAIL") else 0
        )

    def show_statistics(self, splits, report):
        # 验证失败时，报告可能残缺或损坏，避免把缺失值显示为有效零值。
        def valid_count(value):
            return type(value) is int and value >= 0

        if not isinstance(splits, dict) or not all(
            isinstance(splits.get(s), dict)
            and all(valid_count(splits[s].get(k))
                    for k in ("images", "objects", "backgrounds"))
            and isinstance(splits[s].get("classes"), dict)
            and all(valid_count(v) for v in splits[s]["classes"].values())
            for s in SPLITS
        ):
            self.summary.setRowCount(0)
            self.classes.setRowCount(0)
            return

        rows = []
        totals = [0, 0, 0]
        for name in SPLITS:
            info = splits[name]
            values = [info[k] for k in ("images", "objects", "backgrounds")]
            rows.append([SPLIT_NAMES[name], *values])
            totals = [a + b for a, b in zip(totals, values)]
        rows.append(["合计", *totals])
        self.fill_table(self.summary, rows)

        ids = {}
        if isinstance(report.get("classes"), dict):
            ids.update({name: cid for cid, name in report["classes"].items()
                        if isinstance(name, str)})
        if isinstance(report.get("categories"), list):
            for cat in report["categories"]:
                if isinstance(cat, dict) and isinstance(cat.get("name"), str):
                    ids[cat["name"]] = cat.get("id", "—")
        keys = list(ids)
        for split in SPLITS:
            for key in splits.get(split, {}).get("classes", {}):
                if key not in keys:
                    keys.append(key)
        rows = []
        for key in keys:
            counts = [splits.get(s, {}).get("classes", {}).get(key, 0) for s in SPLITS]
            label = f"{CATEGORY_NAMES[key]} ({key})" if key in CATEGORY_NAMES else key
            rows.append([label, ids.get(key, "—"), *counts, sum(counts)])
        self.fill_table(self.classes, rows)

    def update_controls(self, *args):
        self.input_tabs.setEnabled(not self.busy)
        self.export_button.setEnabled(
            not self.busy and bool(self.manifest.text() and self.output.text().strip())
        )
        self.validate_button.setEnabled(not self.busy and bool(self.validate_dir.text()))
        self.open_dir_button.setEnabled(not self.busy and self.last_dataset_dir is not None)
        self.open_report_button.setEnabled(not self.busy and self.last_report_path is not None)
        self.save_report_button.setEnabled(not self.busy and self.last_validation is not None)
        self.progress.setVisible(self.busy)

    def open_path(self, path):
        if not path or not path.exists():
            QMessageBox.warning(self, "无法打开", "文件或目录不存在。")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(self, "无法打开", str(path))

    def open_output(self):
        self.open_path(self.last_dataset_dir)

    def open_export_report(self):
        self.open_path(self.last_report_path)

    def save_validation_report(self):
        if self.busy or self.last_validation is None:
            return
        folder = self.last_dataset_dir or self.project_root
        metadata = folder / "metadata"
        if metadata.is_dir():
            folder = metadata
        if not folder.is_dir():
            folder = self.project_root
        name = "integrity_report_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
        path, _ = QFileDialog.getSaveFileName(
            self, "保存完整性验证报告", str(folder / name), "JSON 文件 (*.json)"
        )
        if not path:
            return
        try:
            saved = DatasetIntegrityChecker.save_report(self.last_validation, path)
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, "保存失败", str(error))
            return
        self.status.setText("验证报告已保存：" + str(saved))

    def reject(self):
        if self.busy:
            QMessageBox.warning(self, "任务进行中", "请等待后台任务结束后再关闭。")
        else:
            super().reject()

    def closeEvent(self, event):
        if self.busy:
            QMessageBox.warning(self, "任务进行中", "请等待后台任务结束后再关闭。")
            event.ignore()
        else:
            super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    page = TrainingExportPage()
    page.show()
    sys.exit(app.exec())
