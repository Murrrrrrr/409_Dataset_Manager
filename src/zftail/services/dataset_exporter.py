import json
import math
import shutil

from pathlib import Path
from PIL import Image
from zftail.core.labelme_json import (
    LabelMeJSONError,
    load_labelme_json,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

class DatasetExportError(ValueError):
    """COCO 数据集导出错误。"""

class DatasetExporter:
    """将 LabelMe 标注数据导出为 COCO Instance Segmentation 格式。"""

    def __init__(self, labels_path):
        """
        Parameters
        ----------
        labels_path : str or Path
            labels.json 类别配置文件路径。
        """

        self.labels_path = Path(labels_path)

        if not self.labels_path.is_file():
            raise FileNotFoundError(
                f"找不到类别配置文件：{self.labels_path}"
            )

        self.categories = self._load_categories()

        self.category_map = {
            category["name"]: category["id"]
            for category in self.categories
        }

    def _load_categories(self):
        """读取并验证类别配置。"""

        try:
            with self.labels_path.open(
                "r",
                encoding="utf-8"
            ) as file:
                data = json.load(file)

        except json.JSONDecodeError as error:
            raise DatasetExportError(
                f"类别配置 JSON 格式错误：{error}"
            ) from error

        classes = data.get("classes")

        if not isinstance(classes, list) or not classes:
            raise DatasetExportError(
                "labels.json 中缺少有效的 classes 列表。"
            )

        categories = []
        used_ids = set()
        used_names = set()

        for item in classes:

            if not isinstance(item, dict):
                raise DatasetExportError(
                    "类别配置中的每个类别必须是字典。"
                )

            class_id = item.get("id")
            name = item.get("name")

            if (
                isinstance(class_id, bool)
                or not isinstance(class_id, int)
                or class_id < 0
            ):
                raise DatasetExportError(
                    f"类别 {name} 的 ID 必须是非负整数。"
                )

            if not isinstance(name, str) or not name.strip():
                raise DatasetExportError(
                    "类别名称不能为空。"
                )

            name = name.strip()

            if class_id in used_ids:
                raise DatasetExportError(
                    f"类别 ID 重复：{class_id}"
                )

            if name in used_names:
                raise DatasetExportError(
                    f"类别名称重复：{name}"
                )

            used_ids.add(class_id)
            used_names.add(name)

            categories.append({
                "id": class_id + 1,
                "name": name,
                "supercategory": "none"
            })

        categories.sort(key=lambda item: item["id"])

        return categories

    @staticmethod
    def _polygon_area(points):
        """使用鞋带公式计算 Polygon 面积。"""

        area = abs(
            sum(
                points[i][0] * points[(i + 1) % len(points)][1]
                - points[(i + 1) % len(points)][0] * points[i][1]
                for i in range(len(points))
            )
        ) / 2

        return area

    @staticmethod
    def _polygon_bbox(points):
        """计算 COCO 格式的 Bounding Box。"""

        x_coordinates = [point[0] for point in points]
        y_coordinates = [point[1] for point in points]

        x_min = min(x_coordinates)
        y_min = min(y_coordinates)
        x_max = max(x_coordinates)
        y_max = max(y_coordinates)

        return [
            x_min,
            y_min,
            x_max - x_min,
            y_max - y_min
        ]

    def _convert_shape(self, shape, image_id, annotation_id,
                       image_width, image_height):
        """将一个 LabelMe Polygon 转换为 COCO Annotation。"""

        if shape.label not in self.category_map:
            raise DatasetExportError(
                f"发现未定义类别：{shape.label}"
            )

        if shape.shape_type != "polygon":
            raise DatasetExportError(
                f"暂不支持 {shape.shape_type} 类型，"
                f"当前只支持 Polygon。"
            )

        points = shape.points

        if len(points) < 3:
            raise DatasetExportError(
                f"类别 {shape.label} 的 Polygon 少于三个顶点。"
            )

        for x, y in points:

            if not (
                0 <= x < image_width
                and 0 <= y < image_height
            ):
                raise DatasetExportError(
                    f"类别 {shape.label} 存在越界坐标：({x}, {y})"
                )

        area = self._polygon_area(points)

        if not math.isfinite(area) or area <= 0:
            raise DatasetExportError(
                f"类别 {shape.label} 的 Polygon 面积无效。"
            )

        bbox = self._polygon_bbox(points)

        # COCO segmentation 使用一维坐标列表
        segmentation = [
            coordinate
            for point in points
            for coordinate in point
        ]

        return {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": self.category_map[shape.label],
            "segmentation": [segmentation],
            "area": area,
            "bbox": bbox,
            "iscrowd": 0
        }

    def export_dataset(
        self,
        image_folder,
        output_dir,
        include_unannotated=False,
        copy_images=True
    ):
        """
        将图片文件夹和 LabelMe JSON 导出为 COCO 数据集。

        Parameters
        ----------
        image_folder : str or Path
            原始图片和 JSON 所在文件夹。

        output_dir : str or Path
            COCO 数据集输出目录。

        include_unannotated : bool
            是否包含没有对应 JSON 的图片。
            默认 False。

        copy_images : bool
            是否将图片复制到输出目录的 images 文件夹。
            默认 True。

        Returns
        -------
        dict
            导出结果统计。
        """

        image_folder = Path(image_folder)
        output_dir = Path(output_dir)

        if not image_folder.is_dir():
            raise NotADirectoryError(
                f"图片文件夹不存在：{image_folder}"
            )

        # 扫描图片
        image_paths = sorted(
            [
                path
                for path in image_folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda path: path.name.casefold()
        )

        if not image_paths:
            raise DatasetExportError(
                "图片文件夹中没有找到支持的图片。"
            )

        # 建立 JSON 索引
        json_index = {}

        for path in image_folder.iterdir():

            if path.is_file() and path.suffix.lower() == ".json":

                key = path.stem.casefold()

                json_index.setdefault(key, []).append(path)

        # 创建输出目录
        if copy_images:
            images_dir = output_dir / "images"
            images_dir.mkdir(parents=True, exist_ok=True)

        else:
            output_dir.mkdir(parents=True, exist_ok=True)

        coco_data = {
            "info": {
                "description": "ZFTail Studio COCO Instance Segmentation Dataset",
                "version": "1.0",
                "year": None,
                "contributor": "ZFTail Studio"
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": self.categories
        }

        image_id = 1
        annotation_id = 1

        skipped_images = 0

        for image_path in image_paths:

            # 查找同名 JSON
            matched_json = json_index.get(
                image_path.stem.casefold(),
                []
            )

            if len(matched_json) > 1:
                raise DatasetExportError(
                    f"图片 {image_path.name} 存在多个同名 JSON。"
                )

            annotation = None

            # 没有 JSON 的图片
            if not matched_json:

                if not include_unannotated:
                    skipped_images += 1
                    continue

            else:

                json_path = matched_json[0]

                try:
                    annotation = load_labelme_json(json_path)

                except (
                    LabelMeJSONError,
                    OSError,
                    UnicodeError
                ) as error:

                    raise DatasetExportError(
                        f"读取 {json_path.name} 失败：{error}"
                    ) from error

                # 检查 JSON 图片名称
                if (
                    annotation.image_path is not None
                    and Path(annotation.image_path).name.casefold()
                    != image_path.name.casefold()
                ):
                    raise DatasetExportError(
                        f"{json_path.name} 中的 imagePath "
                        f"与 {image_path.name} 不匹配。"
                    )

            # 读取真实图片尺寸
            try:
                with Image.open(image_path) as image:
                    image_width, image_height = image.size
                    image.verify()

            except (OSError, ValueError) as error:

                raise DatasetExportError(
                    f"图片读取失败：{image_path.name}：{error}"
                ) from error

            if image_width <= 0 or image_height <= 0:
                raise DatasetExportError(
                    f"图片尺寸无效：{image_path.name}"
                )

            # 检查 JSON 中的图片尺寸
            if annotation is not None:

                if (
                    annotation.image_width is not None
                    and annotation.image_width != image_width
                ):
                    raise DatasetExportError(
                        f"{json_path.name} 中的图片宽度不匹配。"
                    )

                if (
                    annotation.image_height is not None
                    and annotation.image_height != image_height
                ):
                    raise DatasetExportError(
                        f"{json_path.name} 中的图片高度不匹配。"
                    )

            # 复制图片
            if copy_images:

                destination = images_dir / image_path.name

                if image_path.resolve() != destination.resolve():
                    shutil.copy2(
                        image_path,
                        destination
                    )

                file_name = f"images/{image_path.name}"

            else:
                file_name = image_path.name

            # 添加 COCO Image 信息
            coco_data["images"].append({
                "id": image_id,
                "file_name": file_name,
                "width": image_width,
                "height": image_height
            })

            # 转换标注对象
            if annotation is not None:

                for shape in annotation.shapes:

                    coco_annotation = self._convert_shape(
                        shape,
                        image_id,
                        annotation_id,
                        image_width,
                        image_height
                    )

                    coco_data["annotations"].append(
                        coco_annotation
                    )

                    annotation_id += 1

            image_id += 1

        # 保存 COCO JSON
        json_path = output_dir / "instances.json"

        with json_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                coco_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        return {
            "output_dir": output_dir,
            "json_path": json_path,
            "image_count": len(coco_data["images"]),
            "annotation_count": len(coco_data["annotations"]),
            "category_count": len(coco_data["categories"]),
            "skipped_images": skipped_images
        }