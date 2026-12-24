import json
import math
import shutil
from pathlib import Path

from PIL import Image

from zftail.core.annotation import normalize_annotation
from zftail.core.labelme_json import LabelMeJSONError, load_labelme_json
from zftail.core.yolo_txt import YOLOTXTError, load_yolo_txt


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

FORMAT_EXTENSIONS = {
    "labelme_json": {".json"},
    "yolo_detection": {".txt"},
    "yolo_segmentation": {".txt"},
}


class DatasetExportError(ValueError):
    """COCO 数据集导出错误。"""


class DatasetExporter:
    """将 LabelMe JSON、YOLO Detection 或 YOLO Segmentation 导出为 COCO。"""

    def __init__(self, labels_path, category_library_path=None):
        """
        labels_path：当前数据集的类别映射文件（如 labels.json）。

        category_library_path：软件级全局类别库。
        默认读取 labels_path 同级的 category_library.json。
        """
        self.labels_path = Path(labels_path)

        self.category_library_path = Path(
            category_library_path
            if category_library_path is not None
            else self.labels_path.parent / "category_library.json"
        )

        if not self.labels_path.is_file():
            raise FileNotFoundError(
                f"找不到数据集类别映射文件：{self.labels_path}"
            )

        if not self.category_library_path.is_file():
            raise FileNotFoundError(
                f"找不到全局类别库：{self.category_library_path}"
            )

        dataset_config = self._read_json(
            self.labels_path,
            "数据集类别映射配置"
        )

        library_config = self._read_json(
            self.category_library_path,
            "软件级全局类别库"
        )

        self.global_categories = self._load_global_categories(
            library_config
        )

        self.dataset_mappings, self.labelme_label_map = (
            self._load_dataset_mappings(
                dataset_config,
                library_config
            )
        )

        self.category_map = {
            item["category_key"]: item["coco_id"]
            for item in self.dataset_mappings
        }

        self.yolo_id_map = {
            item["yolo_id"]: item["category_key"]
            for item in self.dataset_mappings
            if item["yolo_id"] is not None
        }

        self.categories = self._build_coco_categories()

    @staticmethod
    def _read_json(path, description):

        try:
            with Path(path).open("r", encoding="utf-8") as file:
                data = json.load(file)

        except json.JSONDecodeError as error:
            raise DatasetExportError(
                f"{description} JSON 格式错误：{error}"
            ) from error

        except (OSError, UnicodeError) as error:
            raise DatasetExportError(
                f"读取{description}失败：{error}"
            ) from error

        if not isinstance(data, dict):
            raise DatasetExportError(
                f"{description}根节点必须是 JSON 对象。"
            )

        return data

    @staticmethod
    def _load_global_categories(data):
        """读取 category_library.json 中的软件级全局类别。"""

        items = data.get("categories")

        if not isinstance(items, list) or not items:
            raise DatasetExportError(
                "category_library.json 中缺少有效的 categories 列表。"
            )

        result = {}

        for index, item in enumerate(items, start=1):

            if not isinstance(item, dict):
                raise DatasetExportError(
                    f"全局类别库第 {index} 项必须是对象。"
                )

            key = item.get("key")

            display_name = item.get(
                "display_name",
                key
            )

            supercategory = item.get(
                "supercategory",
                "none"
            )

            if not isinstance(key, str) or not key.strip():
                raise DatasetExportError(
                    f"全局类别库第 {index} 项缺少有效 key。"
                )

            key = key.strip()

            if key in result:
                raise DatasetExportError(
                    f"全局类别 key 重复：{key}"
                )

            if (
                not isinstance(display_name, str)
                or not display_name.strip()
            ):
                raise DatasetExportError(
                    f"全局类别 {key} 的 display_name 无效。"
                )

            if (
                not isinstance(supercategory, str)
                or not supercategory.strip()
            ):
                raise DatasetExportError(
                    f"全局类别 {key} 的 supercategory 无效。"
                )

            result[key] = {
                "key": key,
                "display_name": display_name.strip(),
                "supercategory": supercategory.strip(),
                "legacy": bool(item.get("legacy", False)),
                "mapping_required": bool(
                    item.get("mapping_required", False)
                ),
            }

        return result

    def _load_dataset_mappings(self, data, library_config):
        """读取 labels.json 中的数据集独立类别映射。"""

        dataset_info = data.get("dataset", {})

        if (
            dataset_info is not None
            and not isinstance(dataset_info, dict)
        ):
            raise DatasetExportError(
                "labels.json 中的 dataset 字段必须是对象。"
            )

        if isinstance(dataset_info, dict):

            expected = dataset_info.get(
                "category_library_version"
            )

            actual = library_config.get(
                "library_version"
            )

            if (
                expected is not None
                and actual is not None
                and str(expected) != str(actual)
            ):
                raise DatasetExportError(
                    "labels.json 引用的 category_library_version "
                    f"({expected}) 与全局类别库版本 ({actual}) 不一致。"
                )

        classes = data.get("classes")

        if not isinstance(classes, list) or not classes:
            raise DatasetExportError(
                "数据集 labels.json 中缺少有效的 classes 列表。"
            )

        mappings = []
        labelme_map = {}

        used_keys = set()
        used_yolo_ids = set()
        used_coco_ids = set()

        for index, item in enumerate(classes, start=1):

            if not isinstance(item, dict):
                raise DatasetExportError(
                    f"数据集类别映射第 {index} 项必须是对象。"
                )

            key = item.get("category_key")

            if not isinstance(key, str) or not key.strip():
                raise DatasetExportError(
                    f"数据集类别映射第 {index} 项缺少 category_key。"
                )

            key = key.strip()

            if key not in self.global_categories:
                raise DatasetExportError(
                    f"类别 {key} 不存在于 category_library.json。"
                )

            if key in used_keys:
                raise DatasetExportError(
                    f"数据集 category_key 重复：{key}"
                )

            # YOLO ID 必须明确配置。
            # 不用于 YOLO 的类别允许设置为 null。

            if "yolo_id" not in item:
                raise DatasetExportError(
                    f"类别 {key} 必须明确配置 yolo_id；"
                    "不用于 YOLO 时请设置为 null。"
                )

            yolo_id = item["yolo_id"]

            if yolo_id is not None:

                if (
                    isinstance(yolo_id, bool)
                    or not isinstance(yolo_id, int)
                    or yolo_id < 0
                ):
                    raise DatasetExportError(
                        f"类别 {key} 的 yolo_id 必须是非负整数或 null。"
                    )

                if yolo_id in used_yolo_ids:
                    raise DatasetExportError(
                        f"数据集 yolo_id 重复：{yolo_id}"
                    )

                used_yolo_ids.add(yolo_id)

            # COCO ID 必须明确配置。

            coco_id = item.get("coco_id")

            if (
                isinstance(coco_id, bool)
                or not isinstance(coco_id, int)
                or coco_id < 0
            ):
                raise DatasetExportError(
                    f"类别 {key} 的 coco_id 必须是非负整数。"
                )

            if coco_id in used_coco_ids:
                raise DatasetExportError(
                    f"数据集 coco_id 重复：{coco_id}"
                )

            used_coco_ids.add(coco_id)

            # LabelMe 标签名称映射。

            aliases = item.get(
                "labelme_labels",
                [key]
            )

            if isinstance(aliases, str):
                aliases = [aliases]

            if not isinstance(aliases, list):
                raise DatasetExportError(
                    f"类别 {key} 的 labelme_labels 必须是字符串列表。"
                )

            for alias in aliases:

                if not isinstance(alias, str) or not alias.strip():
                    raise DatasetExportError(
                        f"类别 {key} 存在无效的 LabelMe 标签。"
                    )

                alias = alias.strip().casefold()

                existing = labelme_map.get(alias)

                if existing is not None and existing != key:
                    raise DatasetExportError(
                        f"LabelMe 标签 {alias} "
                        f"同时映射到 {existing} 和 {key}。"
                    )

                labelme_map[alias] = key

            used_keys.add(key)

            mappings.append({
                "category_key": key,
                "yolo_id": yolo_id,
                "coco_id": coco_id
            })

        mappings.sort(
            key=lambda item: item["coco_id"]
        )

        return mappings, labelme_map

    def _build_coco_categories(self):

        return [
            {
                "id": item["coco_id"],
                "name": item["category_key"],
                "supercategory": self.global_categories[
                    item["category_key"]
                ]["supercategory"],
            }
            for item in self.dataset_mappings
        ]

    @staticmethod
    def _normalize_annotation_format(annotation_format):

        aliases = {
            "labelme_json": "labelme_json",
            "labelme": "labelme_json",
            "json": "labelme_json",

            "yolo_detection": "yolo_detection",
            "detection": "yolo_detection",

            "yolo_segmentation": "yolo_segmentation",
            "segmentation": "yolo_segmentation",
        }

        if not isinstance(annotation_format, str):
            raise DatasetExportError(
                "annotation_format 必须是字符串。"
            )

        value = (
            annotation_format
            .strip()
            .lower()
            .replace("-", "_")
        )

        if value not in aliases:
            raise DatasetExportError(
                "annotation_format 仅支持 "
                "labelme_json、yolo_detection、yolo_segmentation。"
            )

        return aliases[value]

    @staticmethod
    def _build_file_index(folder, extensions):

        index = {}

        for path in folder.iterdir():

            if (
                path.is_file()
                and path.suffix.lower() in extensions
            ):
                index.setdefault(
                    path.stem.casefold(),
                    []
                ).append(path)

        for paths in index.values():
            paths.sort(
                key=lambda path: path.name.casefold()
            )

        return index

    @staticmethod
    def _read_image_size(image_path):

        try:
            with Image.open(image_path) as image:
                width, height = image.size
                image.verify()

        except (OSError, ValueError) as error:
            raise DatasetExportError(
                f"图片读取失败：{image_path.name}：{error}"
            ) from error

        if width <= 0 or height <= 0:
            raise DatasetExportError(
                f"图片尺寸无效：{image_path.name}"
            )

        return width, height

    @staticmethod
    def _validate_labelme_metadata(
        annotation,
        image_path,
        width,
        height,
        json_path,
    ):

        if (
            annotation.image_path
            and Path(annotation.image_path).name.casefold()
            != image_path.name.casefold()
        ):
            raise DatasetExportError(
                f"{json_path.name} 中的 imagePath "
                f"与 {image_path.name} 不匹配。"
            )

        if (
            annotation.image_width is not None
            and annotation.image_width != width
        ):
            raise DatasetExportError(
                f"{json_path.name} 中记录的图片宽度与原图不一致。"
            )

        if (
            annotation.image_height is not None
            and annotation.image_height != height
        ):
            raise DatasetExportError(
                f"{json_path.name} 中记录的图片高度与原图不一致。"
            )

    def _load_annotation_document(
        self,
        path,
        fmt,
        image_path,
        width,
        height,
    ):

        if fmt == "labelme_json":

            raw = load_labelme_json(path)

            self._validate_labelme_metadata(
                raw,
                image_path,
                width,
                height,
                path,
            )

            return normalize_annotation(raw)

        yolo_type = (
            "detection"
            if fmt == "yolo_detection"
            else "segmentation"
        )

        raw = load_yolo_txt(
            path,
            annotation_type=yolo_type,
            class_id_map=self.yolo_id_map,
        )

        return normalize_annotation(
            raw,
            image_width=width,
            image_height=height,
            image_path=str(image_path),
        )

    @staticmethod
    def _validate_bbox(bbox, width, height, label):

        if bbox is None or len(bbox) != 4:
            raise DatasetExportError(
                f"类别 {label} 缺少有效 Bounding Box。"
            )

        x, y, box_width, box_height = (
            float(value) for value in bbox
        )

        if not all(
            math.isfinite(value)
            for value in (x, y, box_width, box_height)
        ):
            raise DatasetExportError(
                f"类别 {label} 的 Bounding Box 包含非有限数值。"
            )

        if box_width <= 0 or box_height <= 0:
            raise DatasetExportError(
                f"类别 {label} 的 Bounding Box 宽度或高度不大于零。"
            )

        if (
            x < 0
            or y < 0
            or x + box_width > width
            or y + box_height > height
        ):
            raise DatasetExportError(
                f"类别 {label} 的 Bounding Box 超出图片边界。"
            )

        return [x, y, box_width, box_height]

    @staticmethod
    def _polygon_area(points):

        return abs(sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )) / 2.0

    @staticmethod
    def _polygon_bbox(points):

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]

        return [
            min(xs),
            min(ys),
            max(xs) - min(xs),
            max(ys) - min(ys)
        ]

    @classmethod
    def _validate_polygon(
        cls,
        points,
        width,
        height,
        label,
    ):

        points = [
            (float(x), float(y))
            for x, y in points
        ]

        # Polygon 通常隐式闭合。
        # 若首尾重复，仅移除末尾闭合点。

        if len(points) > 3 and points[0] == points[-1]:
            points = points[:-1]

        if len(points) < 3:
            raise DatasetExportError(
                f"类别 {label} 的 Polygon 少于三个有效顶点。"
            )

        if len(set(points)) != len(points):
            raise DatasetExportError(
                f"类别 {label} 的 Polygon 存在重复顶点。"
            )

        for x, y in points:

            if not math.isfinite(x) or not math.isfinite(y):
                raise DatasetExportError(
                    f"类别 {label} 的 Polygon 包含非有限坐标。"
                )

            if not (
                0 <= x <= width
                and 0 <= y <= height
            ):
                raise DatasetExportError(
                    f"类别 {label} 存在越界坐标：({x}, {y})。"
                )

        area = cls._polygon_area(points)

        if not math.isfinite(area) or area <= 0:
            raise DatasetExportError(
                f"类别 {label} 的 Polygon 面积无效。"
            )

        segmentation = [
            value
            for point in points
            for value in point
        ]

        return (
            segmentation,
            cls._polygon_bbox(points),
            area,
        )

    def _convert_object(
        self,
        obj,
        fmt,
        image_id,
        annotation_id,
        width,
        height,
    ):

        if obj.label is None:
            raise DatasetExportError(
                f"标注对象 {obj.shape_index} 没有映射到有效类别。"
            )

        if fmt == "labelme_json":

            category_key = self.labelme_label_map.get(
                obj.label.casefold()
            )

            if category_key is None:
                raise DatasetExportError(
                    f"LabelMe 类别 {obj.label} "
                    "未在当前数据集映射中定义。"
                )

        else:
            # YOLO class_id 已映射为 category_key。
            category_key = obj.label

        if category_key not in self.category_map:
            raise DatasetExportError(
                f"类别 {category_key} 未配置当前数据集的 COCO 映射。"
            )

        # YOLO Detection：只生成 Bounding Box。

        if fmt == "yolo_detection":

            bbox = self._validate_bbox(
                obj.bbox_xywh,
                width,
                height,
                category_key,
            )

            segmentation = []
            area = bbox[2] * bbox[3]

        # LabelMe Rectangle：转换成矩形 Polygon。

        elif (
            fmt == "labelme_json"
            and obj.shape_type.lower() == "rectangle"
        ):

            if len(obj.points) != 2:
                raise DatasetExportError(
                    "LabelMe Rectangle 必须包含两个对角顶点。"
                )

            x, y, box_width, box_height = self._validate_bbox(
                obj.bbox_xywh,
                width,
                height,
                category_key,
            )

            corners = [
                (x, y),
                (x + box_width, y),
                (x + box_width, y + box_height),
                (x, y + box_height),
            ]

            segmentation, bbox, area = self._validate_polygon(
                corners,
                width,
                height,
                category_key,
            )

        # LabelMe Polygon / YOLO Segmentation。

        elif obj.geometry_type == "polygon":

            segmentation, bbox, area = self._validate_polygon(
                obj.points,
                width,
                height,
                category_key,
            )

        else:
            raise DatasetExportError(
                f"暂不支持类别 {category_key} 的标注类型："
                f"{obj.shape_type}。"
            )

        if fmt == "yolo_detection":
            output_segmentation = []
        else:
            output_segmentation = [segmentation]

        return {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": self.category_map[category_key],
            "segmentation": output_segmentation,
            "area": float(area),
            "bbox": [
                float(value)
                for value in bbox
            ],
            "iscrowd": 0,
        }

    @staticmethod
    def _add_issue(
        issues,
        level,
        code,
        message,
        file_name=None,
        image_name=None,
    ):

        issues.append({
            "level": level,
            "code": code,
            "message": message,
            "file": file_name,
            "image": image_name,
        })

    def export_dataset(
        self,
        image_folder,
        output_dir,
        annotation_folder,
        annotation_format="labelme_json",
        include_unannotated=False,
        copy_images=True,
    ):
        """从独立图片目录和标注目录导出一种标注格式的 COCO 数据集。"""

        image_folder = Path(image_folder)
        annotation_folder = Path(annotation_folder)
        output_dir = Path(output_dir)

        fmt = self._normalize_annotation_format(
            annotation_format
        )

        if not image_folder.is_dir():
            raise NotADirectoryError(
                f"图片文件夹不存在：{image_folder}"
            )

        if not annotation_folder.is_dir():
            raise NotADirectoryError(
                f"标注文件夹不存在：{annotation_folder}"
            )

        image_paths = sorted(
            [
                p for p in image_folder.iterdir()
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda p: p.name.casefold(),
        )

        if not image_paths:
            raise DatasetExportError(
                "图片文件夹中没有找到 JPG、JPEG 或 PNG 图片。"
            )

        annotation_index = self._build_file_index(
            annotation_folder,
            FORMAT_EXTENSIONS[fmt],
        )

        image_index = {}

        for path in image_paths:
            image_index.setdefault(
                path.stem.casefold(),
                []
            ).append(path)

        issues = []
        orphan_count = 0

        # 查找没有对应图片的孤立标注文件。

        for stem, paths in annotation_index.items():

            if stem not in image_index:

                orphan_count += len(paths)

                for path in paths:
                    self._add_issue(
                        issues,
                        "WARNING",
                        "orphan_annotation_file",
                        "标注文件没有找到同名图片。",
                        file_name=path.name,
                    )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        images_dir = output_dir / "images"

        if copy_images:
            images_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        coco_data = {
            "info": {
                "description": "ZFTail Studio COCO Dataset",
                "version": "1.0",
                "year": None,
                "contributor": "ZFTail Studio",
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": self.categories,
        }

        skipped_images = 0
        skipped_annotations = 0
        invalid_annotations = 0

        image_id = 1
        annotation_id = 1

        duplicate_image_stems = set()

        for image_path in image_paths:

            stem = image_path.stem.casefold()

            # 检查同名图片。

            if len(image_index[stem]) > 1:

                if stem not in duplicate_image_stems:

                    duplicate_image_stems.add(stem)

                    skipped_images += len(image_index[stem])

                    self._add_issue(
                        issues,
                        "ERROR",
                        "duplicate_image_stem",
                        "多个图片具有相同 stem，无法唯一匹配标注；该组图片均已跳过。",
                        image_name=image_path.name,
                    )

                continue

            matched = annotation_index.get(stem, [])

            # 检查重复标注文件。

            if len(matched) > 1:

                invalid_annotations += len(matched)
                skipped_images += 1

                self._add_issue(
                    issues,
                    "ERROR",
                    "duplicate_annotation_files",
                    "同一图片 stem 对应多个标注文件，无法确定使用哪一个。",
                    file_name="; ".join(
                        path.name for path in matched
                    ),
                    image_name=image_path.name,
                )

                continue

            annotation_path = (
                matched[0]
                if matched
                else None
            )

            # 缺少标注时默认跳过。

            if (
                annotation_path is None
                and not include_unannotated
            ):

                skipped_images += 1

                self._add_issue(
                    issues,
                    "WARNING",
                    "missing_annotation",
                    "没有找到同名标注文件，图片已跳过。",
                    image_name=image_path.name,
                )

                continue

            # 读取图片尺寸。

            try:
                width, height = self._read_image_size(
                    image_path
                )

            except DatasetExportError as error:

                skipped_images += 1

                self._add_issue(
                    issues,
                    "ERROR",
                    "invalid_image",
                    str(error),
                    image_name=image_path.name,
                )

                continue

            document = None

            # 读取对应标注文件。

            if annotation_path is not None:

                try:
                    document = self._load_annotation_document(
                        annotation_path,
                        fmt,
                        image_path,
                        width,
                        height,
                    )

                except (
                    LabelMeJSONError,
                    YOLOTXTError,
                    OSError,
                    UnicodeError,
                    ValueError,
                    TypeError,
                ) as error:

                    invalid_annotations += 1
                    skipped_images += 1

                    self._add_issue(
                        issues,
                        "ERROR",
                        "invalid_annotation_file",
                        f"标注文件解析或校验失败：{error}",
                        file_name=annotation_path.name,
                        image_name=image_path.name,
                    )

                    continue

            # 复制图片。

            if copy_images:

                destination = images_dir / image_path.name

                try:
                    if image_path.resolve() != destination.resolve():
                        shutil.copy2(
                            image_path,
                            destination,
                        )

                except OSError as error:

                    skipped_images += 1

                    self._add_issue(
                        issues,
                        "ERROR",
                        "image_copy_failed",
                        f"图片复制失败：{error}",
                        image_name=image_path.name,
                    )

                    continue

                file_name = f"images/{image_path.name}"

            else:
                file_name = image_path.name

            # 添加 COCO Image。

            coco_data["images"].append({
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
            })

            # 转换标注对象。

            if document is not None:

                invalid_shapes = set()

                # 处理 YOLO 解析器报告的几何问题。

                for issue in document.issues:

                    severity = str(issue.severity).upper()

                    self._add_issue(
                        issues,
                        "ERROR" if severity == "ERROR" else "WARNING",
                        issue.code,
                        issue.message,
                        file_name=annotation_path.name,
                        image_name=image_path.name,
                    )

                    if (
                        severity == "ERROR"
                        and issue.shape_index is not None
                    ):
                        invalid_shapes.add(issue.shape_index)

                for obj in document.objects:

                    if obj.shape_index in invalid_shapes:
                        skipped_annotations += 1
                        continue

                    try:
                        coco_annotation = self._convert_object(
                            obj,
                            fmt,
                            image_id,
                            annotation_id,
                            width,
                            height,
                        )

                    except (
                        DatasetExportError,
                        TypeError,
                        ValueError,
                    ) as error:

                        skipped_annotations += 1

                        self._add_issue(
                            issues,
                            "WARNING",
                            "invalid_annotation_object",
                            str(error),
                            file_name=annotation_path.name,
                            image_name=image_path.name,
                        )

                        continue

                    coco_data["annotations"].append(
                        coco_annotation
                    )

                    annotation_id += 1

            image_id += 1

        # 保存 COCO JSON。

        json_path = output_dir / "instances.json"

        with json_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                coco_data,
                file,
                ensure_ascii=False,
                indent=4,
            )

        return {
            "output_dir": output_dir,
            "json_path": json_path,
            "image_count": len(coco_data["images"]),
            "annotation_count": len(coco_data["annotations"]),
            "category_count": len(coco_data["categories"]),
            "skipped_images": skipped_images,
            "skipped_annotations": skipped_annotations,
            "invalid_annotations": invalid_annotations,
            "orphan_annotation_files": orphan_count,
            "issues": issues,
        }
