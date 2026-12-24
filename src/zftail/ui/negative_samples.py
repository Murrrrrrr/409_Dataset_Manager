"""独立负样本工具，使用前逐张确认图片内容。"""

import sys
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMessageBox,
    QProgressDialog,
)

from zftail.services.negative_samples import NegativeBatch


def run():

    files, _ = QFileDialog.getOpenFileNames(
        None,
        "仅选择已确认无目标的图片（可多选）",
        str(Path.home()),
        "图片 (*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG)",
    )

    if not files:
        return

    src = Path(files[0]).parent

    default = (
        src.parent
        / "annotations"
        / "labelme"
    )

    folder = QFileDialog.getExistingDirectory(
        None,
        "选择本批 LabelMe 标注目录",
        str(
            default
            if default.is_dir()
            else src
        )
    )

    if not folder:
        return

    # 人工确认
    prompt = QMessageBox()

    prompt.setWindowTitle("确认负样本")

    prompt.setText(
        f"为选中的 {len(files)} 张图片新建空标注？"
    )

    prompt.setInformativeText(
        f"图片目录：{src}\n"
        f"标注目录：{folder}\n\n"
        "请逐张确认所有目标类别均不存在。"
        "五类任务还需排除血管和组织。\n"
        "已有标注或审核结论的图片会跳过。"
        "生成后仍需人工审核。"
    )

    prompt.setDetailedText(
        "\n".join(files)
    )

    buttons = QMessageBox.StandardButton

    prompt.setStandardButtons(
        buttons.Yes | buttons.No
    )

    prompt.setDefaultButton(buttons.No)

    if prompt.exec() != buttons.Yes:
        return

    try:

        batch = NegativeBatch(
            src,
            folder
        )

    except Exception as error:

        QMessageBox.critical(
            None,
            "无法读取目录或审核记录",
            str(error)
        )

        return

    # 批量处理进度
    progress = QProgressDialog(
        "正在创建空标注",
        "停止",
        0,
        len(files)
    )

    progress.show()

    skipped = []
    created = 0

    for i, name in enumerate(files):

        progress.setValue(i)

        QApplication.processEvents()

        if progress.wasCanceled():
            break

        try:

            batch.create(
                name,
                confirmed=True
            )

            created += 1

        except Exception as error:

            skipped.append(
                f"{Path(name).name}  {error}"
            )

    progress.close()

    # 处理结果
    result = QMessageBox()

    result.setWindowTitle(
        "负样本处理结果"
    )

    result.setText(
        f"新建 {created}，"
        f"跳过或失败 {len(skipped)}，"
        f"未处理 {len(files) - created - len(skipped)}。"
    )

    result.setInformativeText(
        "请在质量检测页面重新检测并审核。"
    )

    if skipped:

        result.setDetailedText(
            "\n".join(skipped)
        )

    result.exec()


if __name__ == "__main__":

    app = QApplication(sys.argv)

    run()