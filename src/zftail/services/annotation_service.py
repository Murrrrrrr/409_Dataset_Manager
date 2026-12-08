from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from zftail.core.labelme_json import (
    LabelMeAnnotation,
    LabelMeJSONError,
    load_labelme_json,
)

# 支持的图片格式
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

class AnnotationStatus(Enum):
    """图片标注状态。"""

    NOT_ANNOTATED = "未标注"
    ANNOTATED = "已标注"
    EMPTY_ANNOTATION = "空标注"
    INVALID_ANNOTATION = "标注文件异常"


@dataclass
class ImageAnnotationRecord:
    """一张图片及其对应的标注记录。"""

    image_path: Path

    annotation_path: Path | None = None

    annotation: LabelMeAnnotation | None = None

    status: AnnotationStatus = AnnotationStatus.NOT_ANNOTATED

    error_message: str | None = None

    @property
    def image_name(self) -> str:
        """获取图片名称。"""

        return self.image_path.name

    @property
    def annotation_count(self) -> int:
        """获取标注对象数量。"""

        if self.annotation is None:
            return 0

        return self.annotation.shape_count

    @property
    def class_counts(self) -> dict[str, int]:
        """获取类别统计。"""

        if self.annotation is None:
            return {}

        return self.annotation.class_counts


class AnnotationService:
    """管理图片与 LabelMe JSON 之间的对应关系。"""

    def scan_folder(
        self,
        folder: str | Path
    ) -> list[ImageAnnotationRecord]:
        """
        扫描图片文件夹并匹配对应的 LabelMe JSON。

        图片和 JSON 根据文件名匹配。

        例如：
            ZF001.jpg
            ZF001.json

        Parameters
        ----------
        folder : str or Path
            图片文件夹路径。

        Returns
        -------
        list[ImageAnnotationRecord]
            图片及标注记录列表。
        """

        folder = Path(folder)

        if not folder.is_dir():
            raise NotADirectoryError(
                f"图片文件夹不存在：{folder}"
            )

        # 获取文件夹中的图片
        image_paths = sorted(
            [
                path
                for path in folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda path: path.name.casefold()
        )

        # 建立 JSON 文件索引
        json_index = {}

        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() == ".json":
                key = path.stem.casefold()

                json_index.setdefault(key, []).append(path)

        records = []

        for image_path in image_paths:

            record = ImageAnnotationRecord(
                image_path=image_path
            )

            # 根据图片文件名查找 JSON
            matched_json = json_index.get(
                image_path.stem.casefold(),
                []
            )

            # 没有对应 JSON
            if not matched_json:
                record.status = AnnotationStatus.NOT_ANNOTATED
                records.append(record)
                continue

            # 同名 JSON 出现多个，无法确定使用哪一个
            if len(matched_json) > 1:
                record.status = AnnotationStatus.INVALID_ANNOTATION
                record.error_message = (
                    "发现多个同名 JSON 文件，无法确定对应关系。"
                )
                records.append(record)
                continue

            json_path = matched_json[0]

            record.annotation_path = json_path

            # 读取并解析 JSON
            try:
                annotation = load_labelme_json(json_path)

                record.annotation = annotation

                if annotation.shape_count == 0:
                    record.status = AnnotationStatus.EMPTY_ANNOTATION
                else:
                    record.status = AnnotationStatus.ANNOTATED

            except (
                LabelMeJSONError,
                OSError,
                UnicodeError
            ) as error:

                record.status = AnnotationStatus.INVALID_ANNOTATION

                record.error_message = str(error)

            records.append(record)

        return records

    @staticmethod
    def get_summary(
        records: list[ImageAnnotationRecord]
    ) -> dict:
        """
        统计图片和标注情况。

        Returns
        -------
        dict
            图片数量、不同标注状态数量和类别统计。
        """

        summary = {
            "total_images": len(records),
            "annotated": 0,
            "not_annotated": 0,
            "empty_annotation": 0,
            "invalid_annotation": 0,
            "total_shapes": 0,
            "class_counts": {}
        }

        for record in records:

            if record.status == AnnotationStatus.ANNOTATED:
                summary["annotated"] += 1

            elif record.status == AnnotationStatus.NOT_ANNOTATED:
                summary["not_annotated"] += 1

            elif record.status == AnnotationStatus.EMPTY_ANNOTATION:
                summary["empty_annotation"] += 1

            elif record.status == AnnotationStatus.INVALID_ANNOTATION:
                summary["invalid_annotation"] += 1

            summary["total_shapes"] += record.annotation_count

            for class_name, count in record.class_counts.items():

                summary["class_counts"][class_name] = (
                    summary["class_counts"].get(class_name, 0)
                    + count
                )

        return summary