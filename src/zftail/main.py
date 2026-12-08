import sys
from PySide6.QtWidgets import QApplication
from zftail.ui.main_window import MainWindow

def main():
    """starts the application"""
    app = QApplication(sys.argv)

    app.setApplicationName("409数据集管理器")
    app.setOrganizationName("ZFTail")

    window = MainWindow()
    window.show()

    return app.exec()

if __name__ == "__main__":
    sys.exit(main())