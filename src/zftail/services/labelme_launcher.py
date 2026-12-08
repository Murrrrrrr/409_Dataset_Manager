import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess

class LabelMeLauncher(QObject):
    """负责启动和管理 LabelMe 进程。"""
    def __init__(self, parent=None):
        super().__init__(parent)

        # 创建 LabelMe 进程
        self.process = QProcess(self)

    def is_running(self):
        """检查 LabelMe 是否正在运行。"""
        return (
            self.process.state()
            != QProcess.ProcessState.NotRunning
        )

    def start(self, image_path):
        """
        使用 LabelMe 打开指定图片。
        Parameters
        ----------
        image_path : str or Path
            需要进行标注的图片路径。

        Raises
        ------
        FileNotFoundError
            图片不存在。
        RuntimeError
            LabelMe 已经运行或启动失败。
        """
        image_path = Path(image_path)

        # 检查图片是否存在
        if not image_path.is_file():
            raise FileNotFoundError(
                f"图片文件不存在：{image_path}"
            )

        # 检查 LabelMe 是否已经运行
        if self.is_running():
            raise RuntimeError(
                "LabelMe 已经启动，请先使用现有的标注窗口。"
            )

        # 启动 LabelMe
        self.process.start(
            sys.executable,
            [
                "-m",
                "labelme",
                str(image_path)
            ]
        )

        # 等待进程启动
        if not self.process.waitForStarted(3000):
            raise RuntimeError(
                f"LabelMe 启动失败："
                f"{self.process.errorString()}"
            )