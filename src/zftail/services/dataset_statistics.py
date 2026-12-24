import json
from collections import Counter
from pathlib import Path

from PIL import Image

from zftail.core.annotation import (
    normalize_annotation,
    AnnotationModelError,
)
from zftail.core.labelme_json import (
    load_labelme_json,
    LabelMeJSONError,
)
from zftail.core.yolo_txt import (
    load_yolo_txt,
    YOLOTXTError,
)
from zftail.services.review_record_service import (
    ReviewRecordService,
    ReviewRecordError,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

FORMAT_EXTENSIONS = {
    "labelme_json": {".json"},
    "yolo_detection": {".txt"},
    "yolo_segmentation": {".txt"},
}


class DatasetStatisticsError(ValueError):
    """数据集统计错误。"""


class DatasetStatisticsService:
    """数据集扫描与统计服务。"""

    def __init__(
        self,
        labels_path,
        category_library_path=None,
    ):
        self.labels_path = Path(labels_path)

        if not self.labels_path.is_file():
            raise FileNotFoundError(
                f"找不到数据集类别配置：{self.labels_path}"
            )

        self.category_library_path = (
            Path(category_library_path)
            if category_library_path
            else None
        )

        self.categories = {}
        self.labelme_label_map = {}
        self.yolo_id_map = {}

        self._load_category_library()
        self._load_dataset_categories()

    # ==================================================
    # 1. 加载类别配置
    # ==================================================

    @staticmethod
    def _read_json(path, description):

        try:
            with Path(path).open(
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
        ) as error:
            raise DatasetStatisticsError(
                f"读取{description}失败：{error}"
            ) from error

        if not isinstance(data, dict):
            raise DatasetStatisticsError(
                f"{description}必须是 JSON 对象。"
            )

        return data

    def _load_category_library(self):
        """读取软件级全局类别库。"""

        if self.category_library_path is None:
            return

        data = self._read_json(
            self.category_library_path,
            "全局类别库",
        )

        items = data.get("categories")

        if not isinstance(items, list):
            raise DatasetStatisticsError(
                "category_library.json 缺少 categories 列表。"
            )

        for item in items:

            if not isinstance(item, dict):
                continue

            key = item.get("key")

            if not isinstance(key, str) or not key.strip():
                continue

            self.categories[key.strip()] = (
                item.get("display_name", key).strip()
                if isinstance(
                    item.get("display_name", key),
                    str,
                )
                else key
            )

    def _load_dataset_categories(self):
        """加载数据集类别映射及 LabelMe、YOLO 类别对应关系。"""

        data = self._read_json(
            self.labels_path,
            "数据集类别配置",
        )

        classes = data.get("classes")

        if not isinstance(classes, list) or not classes:
            raise DatasetStatisticsError(
                "labels.json 缺少有效的 classes 列表。"
            )

        used_keys = set()
        used_yolo_ids = set()

        for index, item in enumerate(classes, start=1):

            if not isinstance(item, dict):
                raise DatasetStatisticsError(
                    f"第 {index} 个类别配置无效。"
                )

            key = item.get("category_key")

            if not isinstance(key, str) or not key.strip():
                raise DatasetStatisticsError(
                    f"第 {index} 个类别缺少 category_key。"
                )

            key = key.strip()

            if key in used_keys:
                raise DatasetStatisticsError(
                    f"类别重复：{key}"
                )

            used_keys.add(key)

            # 类别显示名称
            display_name = self.categories.get(key, key)

            self.categories[key] = display_name

            # LabelMe 标签别名
            aliases = item.get(
                "labelme_labels",
                [key],
            )

            if isinstance(aliases, str):
                aliases = [aliases]

            if not isinstance(aliases, list):
                raise DatasetStatisticsError(
                    f"{key} 的 labelme_labels 格式错误。"
                )

            for alias in aliases:

                if not isinstance(alias, str) or not alias.strip():
                    raise DatasetStatisticsError(
                        f"{key} 存在无效的 LabelMe 标签。"
                    )

                alias = alias.strip().casefold()

                existing = self.labelme_label_map.get(alias)

                if existing is not None and existing != key:
                    raise DatasetStatisticsError(
                        f"LabelMe 标签 {alias} 存在类别映射冲突。"
                    )

                self.labelme_label_map[alias] = key

            # YOLO ID
            yolo_id = item.get("yolo_id")

            if yolo_id is not None:

                if (
                    isinstance(yolo_id, bool)
                    or not isinstance(yolo_id, int)
                    or yolo_id < 0
                ):
                    raise DatasetStatisticsError(
                        f"{key} 的 yolo_id 无效。"
                    )

                if yolo_id in used_yolo_ids:
                    raise DatasetStatisticsError(
                        f"YOLO ID 重复：{yolo_id}"
                    )

                used_yolo_ids.add(yolo_id)

                self.yolo_id_map[yolo_id] = key

    # ==================================================
    # 2. 文件扫描
    # ==================================================

    @staticmethod
    def _normalize_format(annotation_format):

        aliases = {
            "labelme_json": "labelme_json",
            "labelme": "labelme_json",
            "json": "labelme_json",
            "yolo_detection": "yolo_detection",
            "yolo_segmentation": "yolo_segmentation",
        }

        result = aliases.get(annotation_format)

        if result is None:
            raise DatasetStatisticsError(
                f"不支持的标注格式：{annotation_format}"
            )

        return result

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
                    [],
                ).append(path)

        return index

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
            "file": file_name or "",
            "image": image_name or "",
            "message": message,
        })

    # ==================================================
    # 3. LabelMe 统计
    # ==================================================

    def _parse_labelme(
        self,
        annotation_path,
        image_path,
        category_counts,
        shape_counts,
        raw_label_counts,
        issues,
    ):
        """解析 LabelMe JSON 并统计标注对象。"""

        annotation = load_labelme_json(annotation_path)

        if (
            annotation.image_path
            and Path(annotation.image_path).name.casefold()
            != image_path.name.casefold()
        ):
            self._add_issue(
                issues,
                "WARNING",
                "image_path_mismatch",
                "JSON 中的 imagePath 与图片名称不匹配。",
                annotation_path.name,
                image_path.name,
            )

        with Image.open(image_path) as image:
            width, height = image.size

        if (
            annotation.image_width is not None
            and annotation.image_width != width
        ) or (
            annotation.image_height is not None
            and annotation.image_height != height
        ):
            self._add_issue(
                issues,
                "WARNING",
                "image_dimension_mismatch",
                "JSON 记录的图片尺寸与原图不一致。",
                annotation_path.name,
                image_path.name,
            )

        unknown_count = 0

        for shape in annotation.shapes:

            label = shape.label.strip()
            normalized_label = label.casefold()

            category_key = self.labelme_label_map.get(
                normalized_label
            )

            if category_key is None:

                unknown_count += 1
                raw_label_counts[label] += 1

                self._add_issue(
                    issues,
                    "WARNING",
                    "unknown_category",
                    f"发现未映射的 LabelMe 类别：{label}",
                    annotation_path.name,
                    image_path.name,
                )

            else:
                category_counts[category_key] += 1

            shape_counts[shape.shape_type] += 1

        return len(annotation.shapes), unknown_count

    # ==================================================
    # 4. YOLO 统计
    # ==================================================

    def _parse_yolo(
        self,
        annotation_path,
        image_path,
        annotation_format,
        category_counts,
        shape_counts,
        raw_label_counts,
        issues,
    ):
        """解析 YOLO TXT 并统计标注对象。"""

        with Image.open(image_path) as image:
            width, height = image.size

        yolo_type = (
            "detection"
            if annotation_format == "yolo_detection"
            else "segmentation"
        )

        raw = load_yolo_txt(
            annotation_path,
            annotation_type=yolo_type,
            class_id_map=self.yolo_id_map,
        )

        annotation = normalize_annotation(
            raw,
            image_width=width,
            image_height=height,
            image_path=str(image_path),
        )

        unknown_count = 0
        invalid_object_count = 0

        for issue in annotation.issues:

            severity = str(issue.severity).upper()

            self._add_issue(
                issues,
                "ERROR" if severity == "ERROR" else "WARNING",
                issue.code,
                issue.message,
                annotation_path.name,
                image_path.name,
            )

            if severity == "ERROR":
                invalid_object_count += 1

        for obj in annotation.objects:

            label = obj.label

            if label in category_counts:
                category_counts[label] += 1

            else:
                unknown_count += 1

                unknown_label = (
                    str(label)
                    if label is not None
                    else f"class_id:{obj.class_id}"
                )

                raw_label_counts[unknown_label] += 1

                self._add_issue(
                    issues,
                    "WARNING",
                    "unknown_category",
                    f"发现未映射的 YOLO 类别：{unknown_label}",
                    annotation_path.name,
                    image_path.name,
                )

            shape_type = getattr(
                obj,
                "shape_type",
                getattr(obj, "geometry_type", "unknown"),
            )

            shape_counts[str(shape_type)] += 1

        return (
            len(annotation.objects),
            unknown_count,
            invalid_object_count,
        )

    # ==================================================
    # 5. 审核记录统计
    # ==================================================

    @staticmethod
    def _load_review_statistics(image_folder, image_paths, issues):

        counts = {
            "PENDING": 0,
            "APPROVED": 0,
            "REJECTED": 0,
        }

        try:

            service = ReviewRecordService(image_folder)
            records = service.load_records()

            for image_path in image_paths:

                key = service.key_for(image_path)

                record = records.get(key, {})

                status = record.get(
                    "review_status",
                    "PENDING",
                )

                if status not in counts:
                    status = "PENDING"

                counts[status] += 1

        except ReviewRecordError as error:

            for _ in image_paths:
                counts["PENDING"] += 1

            issues.append({
                "level": "WARNING",
                "code": "review_records_error",
                "file": "",
                "image": "",
                "message": str(error),
            })

        return counts

    # ==================================================
    # 6. 数据集总统计
    # ==================================================

    def analyze(
        self,
        image_folder,
        annotation_folder,
        annotation_format="labelme_json",
    ):
        """扫描数据集并返回完整统计结果。"""

        image_folder = Path(image_folder).expanduser()
        annotation_folder = Path(annotation_folder).expanduser()

        annotation_format = self._normalize_format(
            annotation_format
        )

        if not image_folder.is_dir():
            raise NotADirectoryError(
                f"图片目录不存在：{image_folder}"
            )

        if not annotation_folder.is_dir():
            raise NotADirectoryError(
                f"标注目录不存在：{annotation_folder}"
            )

        image_paths = sorted(
            [
                path
                for path in image_folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda path: path.name.casefold(),
        )

        if not image_paths:
            raise DatasetStatisticsError(
                "图片目录中没有找到 JPG、JPEG 或 PNG 图片。"
            )

        annotation_index = self._build_file_index(
            annotation_folder,
            FORMAT_EXTENSIONS[annotation_format],
        )

        image_index = self._build_file_index(
            image_folder,
            IMAGE_EXTENSIONS,
        )

        issues = []

        category_counts = {
            key: 0
            for key in self.categories
        }

        shape_counts = Counter()
        raw_label_counts = Counter()

        annotated_images = 0
        unannotated_images = 0
        total_annotations = 0
        unknown_category_count = 0
        invalid_annotation_files = 0
        invalid_annotation_objects = 0

        duplicate_image_groups = 0
        duplicate_annotation_groups = 0

        # ----------------------------------------------
        # 统计孤立标注文件
        # ----------------------------------------------

        orphan_annotation_files = 0

        for stem, paths in annotation_index.items():

            if stem not in image_index:

                orphan_annotation_files += len(paths)

                for path in paths:
                    self._add_issue(
                        issues,
                        "WARNING",
                        "orphan_annotation_file",
                        "标注文件没有找到对应的同名图片。",
                        path.name,
                    )

        # ----------------------------------------------
        # 逐张图片进行统计
        # ----------------------------------------------

        reported_duplicate_images = set()

        for image_path in image_paths:

            stem = image_path.stem.casefold()

            # 重复图片名称
            if len(image_index[stem]) > 1:

                if stem not in reported_duplicate_images:

                    reported_duplicate_images.add(stem)
                    duplicate_image_groups += 1

                    self._add_issue(
                        issues,
                        "ERROR",
                        "duplicate_image_stem",
                        "存在多个同名图片，无法唯一匹配标注。",
                        image_name=image_path.name,
                    )

                continue

            matched = annotation_index.get(stem, [])

            # 缺少标注
            if not matched:

                unannotated_images += 1
                continue

            # 重复标注文件
            if len(matched) > 1:

                duplicate_annotation_groups += 1
                invalid_annotation_files += len(matched)

                self._add_issue(
                    issues,
                    "ERROR",
                    "duplicate_annotation_files",
                    "同一图片对应多个标注文件，无法确定使用哪一个。",
                    "; ".join(path.name for path in matched),
                    image_path.name,
                )

                continue

            annotation_path = matched[0]

            annotated_images += 1

            try:

                if annotation_format == "labelme_json":

                    count, unknown = self._parse_labelme(
                        annotation_path,
                        image_path,
                        category_counts,
                        shape_counts,
                        raw_label_counts,
                        issues,
                    )

                    invalid_objects = 0

                else:

                    count, unknown, invalid_objects = self._parse_yolo(
                        annotation_path,
                        image_path,
                        annotation_format,
                        category_counts,
                        shape_counts,
                        raw_label_counts,
                        issues,
                    )

                total_annotations += count
                unknown_category_count += unknown
                invalid_annotation_objects += invalid_objects

            except (
                LabelMeJSONError,
                YOLOTXTError,
                AnnotationModelError,
                DatasetStatisticsError,
                OSError,
                UnicodeError,
                ValueError,
                TypeError,
            ) as error:

                invalid_annotation_files += 1

                self._add_issue(
                    issues,
                    "ERROR",
                    "invalid_annotation_file",
                    f"标注文件解析失败：{error}",
                    annotation_path.name,
                    image_path.name,
                )

        # ----------------------------------------------
        # 人工审核统计
        # ----------------------------------------------

        review_counts = self._load_review_statistics(
            image_folder,
            image_paths,
            issues,
        )

        reviewed_images = (
            review_counts["APPROVED"]
            + review_counts["REJECTED"]
        )

        # ----------------------------------------------
        # 整理结果
        # ----------------------------------------------

        category_results = [
            {
                "category_key": key,
                "display_name": self.categories[key],
                "count": count,
            }
            for key, count in category_counts.items()
        ]

        category_results.sort(
            key=lambda item: item["count"],
            reverse=True,
        )

        shape_results = [
            {
                "shape_type": key,
                "count": value,
            }
            for key, value in shape_counts.most_common()
        ]

        unknown_results = [
            {
                "label": key,
                "count": value,
            }
            for key, value in raw_label_counts.most_common()
        ]

        return {
            "image_folder": image_folder,
            "annotation_folder": annotation_folder,
            "annotation_format": annotation_format,

            "image_count": len(image_paths),
            "annotated_image_count": annotated_images,
            "unannotated_image_count": unannotated_images,

            "total_annotation_count": total_annotations,

            "invalid_annotation_files": invalid_annotation_files,
            "invalid_annotation_objects": invalid_annotation_objects,

            "orphan_annotation_files": orphan_annotation_files,

            "duplicate_image_groups": duplicate_image_groups,
            "duplicate_annotation_groups": duplicate_annotation_groups,

            "unknown_category_count": unknown_category_count,

            "category_counts": category_results,
            "shape_type_counts": shape_results,
            "unknown_labels": unknown_results,

            "review_counts": review_counts,
            "reviewed_image_count": reviewed_images,

            "issues": issues,
        }
