import json
import math

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError

from zftail.core.annotation import AnnotationModelError, normalize_annotation
from zftail.core.labelme_json import LabelMeJSONError, load_labelme_json
from zftail.core.yolo_txt import YOLOTXTError, load_yolo_txt


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class CheckStatus(Enum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"


@dataclass
class CheckResult:
    name: str
    status: CheckStatus
    message: str


@dataclass
class PolygonIssue:
    shape_index: int
    label: str
    shape_type: str
    issue_type: str
    status: CheckStatus
    message: str
    points: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class PolygonShapeInfo:
    shape_index: int
    label: str
    shape_type: str
    points: list[tuple[float, float]]
    status: CheckStatus = CheckStatus.PASS


@dataclass
class QualityReport:
    image_path: Path
    checks: list[CheckResult] = field(default_factory=list)

    image_width: int | None = None
    image_height: int | None = None

    brightness: float | None = None
    contrast: float | None = None
    sharpness: float | None = None

    polygon_shapes: list[PolygonShapeInfo] = field(default_factory=list)
    polygon_issues: list[PolygonIssue] = field(default_factory=list)

    annotation_format: str | None = None
    annotation_type: str | None = None
    annotation_count: int = 0

    @property
    def overall_status(self) -> CheckStatus:

        statuses = [
            item.status
            for item in self.checks
        ]

        if CheckStatus.FAIL in statuses:
            return CheckStatus.FAIL

        if CheckStatus.WARNING in statuses:
            return CheckStatus.WARNING

        return CheckStatus.PASS

    @property
    def pass_count(self) -> int:

        return sum(
            item.status == CheckStatus.PASS
            for item in self.checks
        )

    @property
    def warning_count(self) -> int:

        return sum(
            item.status == CheckStatus.WARNING
            for item in self.checks
        )

    @property
    def fail_count(self) -> int:

        return sum(
            item.status == CheckStatus.FAIL
            for item in self.checks
        )


class QualityChecker:
    """图片、LabelMe JSON 和 YOLO TXT 标注质量检测。"""

    def __init__(
        self,
        min_brightness=30,
        max_brightness=225,
        min_contrast=15,
        min_sharpness=10,
    ):

        # 第一版初始参考阈值，后续需要根据真实显微图像校准。
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_contrast = min_contrast
        self.min_sharpness = min_sharpness

    @staticmethod
    def _add_result(report, name, status, message):

        report.checks.append(
            CheckResult(
                name,
                status,
                message
            )
        )

    @staticmethod
    def _load_class_config(labels_path):
        """读取新版数据集类别配置。

        返回：

        category_keys:
            数据集内部统一类别名称集合。

        allowed_labelme_labels:
            允许出现在 LabelMe JSON 中的标签集合。

        yolo_id_map:
            YOLO ID -> category_key 映射。

        新版配置明确区分 yolo_id、coco_id 和 category_key。
        不再兼容旧版 id/name 字段，避免不同含义的 ID 混用。
        """

        with labels_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if (
            not isinstance(data, dict)
            or not isinstance(data.get("classes"), list)
            or not data["classes"]
        ):

            raise ValueError(
                "labels.json 中缺少有效的非空 classes 列表。"
            )

        category_keys = set()
        allowed_labelme_labels = set()

        yolo_id_map = {}
        used_coco_ids = set()

        for index, item in enumerate(
            data["classes"],
            start=1
        ):

            if not isinstance(item, dict):

                raise ValueError(
                    f"第 {index} 个类别配置必须是字典。"
                )

            # 1. category_key 检查

            category_key = item.get("category_key")

            if (
                not isinstance(category_key, str)
                or not category_key.strip()
            ):

                raise ValueError(
                    f"第 {index} 个类别缺少有效的 category_key。"
                )

            category_key = category_key.strip()

            if category_key in category_keys:

                raise ValueError(
                    f"category_key 重复：{category_key}"
                )

            # 2. YOLO ID 检查

            yolo_id = item.get("yolo_id")

            if (
                isinstance(yolo_id, bool)
                or not isinstance(yolo_id, int)
                or yolo_id < 0
            ):

                raise ValueError(
                    f"类别 {category_key} 的 yolo_id 必须是非负整数。"
                )

            if yolo_id in yolo_id_map:

                raise ValueError(
                    f"YOLO 类别 ID 重复：{yolo_id}"
                )

            # 3. COCO ID 检查

            coco_id = item.get("coco_id")

            if (
                isinstance(coco_id, bool)
                or not isinstance(coco_id, int)
                or coco_id <= 0
            ):

                raise ValueError(
                    f"类别 {category_key} 的 coco_id 必须是大于 0 的整数。"
                )

            if coco_id in used_coco_ids:

                raise ValueError(
                    f"COCO 类别 ID 重复：{coco_id}"
                )

            # 4. LabelMe 标签检查

            raw_labelme_labels = item.get("labelme_labels")

            if (
                not isinstance(raw_labelme_labels, list)
                or not raw_labelme_labels
            ):

                raise ValueError(
                    f"类别 {category_key} 的 labelme_labels 必须是非空列表。"
                )

            normalized_labelme_labels = []

            for raw_label in raw_labelme_labels:

                if (
                    not isinstance(raw_label, str)
                    or not raw_label.strip()
                ):

                    raise ValueError(
                        f"类别 {category_key} 的 LabelMe 标签必须是非空字符串。"
                    )

                label = raw_label.strip()

                if label in normalized_labelme_labels:

                    raise ValueError(
                        f"类别 {category_key} 的 LabelMe 标签重复：{label}"
                    )

                if label in allowed_labelme_labels:

                    raise ValueError(
                        f"LabelMe 标签被多个类别重复使用：{label}"
                    )

                normalized_labelme_labels.append(label)

            # 每个类别必须包含自己的 category_key。

            if category_key not in normalized_labelme_labels:

                raise ValueError(
                    f"类别 {category_key} 的 labelme_labels "
                    "必须包含自身 category_key。"
                )

            # 保存映射关系。

            category_keys.add(category_key)

            allowed_labelme_labels.update(
                normalized_labelme_labels
            )

            yolo_id_map[yolo_id] = category_key

            used_coco_ids.add(coco_id)

        return (
            category_keys,
            allowed_labelme_labels,
            yolo_id_map
        )

    @staticmethod
    def _label(obj):

        if obj.label is not None:
            return obj.label

        if obj.class_id is not None:
            return f"class_id:{obj.class_id}"

        return "unknown"

    @staticmethod
    def _preview_points(obj):
        """将矩形框转换为闭合轮廓，供现有 Review Page 绘制。"""

        if (
            obj.geometry_type == "bbox"
            and obj.bbox_xywh is not None
        ):

            x, y, width, height = obj.bbox_xywh

            return [
                (x, y),
                (x + width, y),
                (x + width, y + height),
                (x, y + height),
                (x, y),
            ]

        return list(obj.points)

    @classmethod
    def _add_object_issue(
        cls,
        report,
        obj,
        issue_type,
        status,
        message,
        points=None
    ):

        report.polygon_issues.append(
            PolygonIssue(
                shape_index=obj.shape_index,
                label=cls._label(obj),
                shape_type=obj.shape_type,
                issue_type=issue_type,
                status=status,
                message=message,
                points=list(
                    cls._preview_points(obj)
                    if points is None
                    else points
                ),
            )
        )

    @staticmethod
    def _update_status(
        status_map,
        shape_index,
        status
    ):

        old = status_map.get(
            shape_index,
            CheckStatus.PASS
        )

        if status == CheckStatus.FAIL or (
            status == CheckStatus.WARNING
            and old != CheckStatus.FAIL
        ):

            status_map[shape_index] = status

    @staticmethod
    def _add_validation_summary(
        report,
        errors,
        warnings
    ):

        if errors:

            status = CheckStatus.FAIL
            message = "；".join(errors)

        elif warnings:

            status = CheckStatus.WARNING
            message = "；".join(warnings)

        else:

            status = CheckStatus.PASS
            message = "标注结构检查通过。"

        QualityChecker._add_result(
            report,
            "polygon_validation",
            status,
            message
        )

    def _validate_labelme(
        self,
        report,
        annotation,
        valid_labels
    ):
        """检查 LabelMe Polygon，保留原有异常类型和判定规则。"""

        statuses = {}
        errors = []
        warnings = []

        width = report.image_width
        height = report.image_height

        for obj in annotation.objects:

            index = obj.shape_index
            points = list(obj.points)

            # 检查 LabelMe 类别。

            if (
                valid_labels is not None
                and obj.label not in valid_labels
            ):

                msg = (
                    f"第 {index} 个对象使用了未定义类别："
                    f"{obj.label}"
                )

                errors.append(msg)

                self._add_object_issue(
                    report,
                    obj,
                    "unknown_class",
                    CheckStatus.FAIL,
                    msg,
                    points
                )

                self._update_status(
                    statuses,
                    index,
                    CheckStatus.FAIL
                )

            # 检查是否为 Polygon。

            if obj.shape_type != "polygon":

                msg = (
                    f"第 {index} 个对象不是 Polygon："
                    f"{obj.shape_type}"
                )

                warnings.append(msg)

                self._add_object_issue(
                    report,
                    obj,
                    "non_polygon_shape",
                    CheckStatus.WARNING,
                    msg
                )

                self._update_status(
                    statuses,
                    index,
                    CheckStatus.WARNING
                )

                continue

            # 检查顶点数量。

            if len(points) < 3:

                msg = (
                    f"第 {index} 个 Polygon 少于三个顶点。"
                )

                errors.append(msg)

                self._add_object_issue(
                    report,
                    obj,
                    "insufficient_points",
                    CheckStatus.FAIL,
                    msg,
                    points
                )

                self._update_status(
                    statuses,
                    index,
                    CheckStatus.FAIL
                )

            else:

                # 检查坐标是否越界。

                outside = any(
                    x < 0
                    or x >= width
                    or y < 0
                    or y >= height
                    for x, y in points
                )

                if outside:

                    msg = (
                        f"第 {index} 个 Polygon 存在越界坐标。"
                    )

                    errors.append(msg)

                    self._add_object_issue(
                        report,
                        obj,
                        "out_of_bounds",
                        CheckStatus.FAIL,
                        msg,
                        points
                    )

                    self._update_status(
                        statuses,
                        index,
                        CheckStatus.FAIL
                    )

                # 使用鞋带公式计算 Polygon 面积。

                area = abs(
                    sum(
                        points[i][0]
                        * points[(i + 1) % len(points)][1]
                        - points[(i + 1) % len(points)][0]
                        * points[i][1]
                        for i in range(len(points))
                    )
                ) / 2

                if math.isclose(
                    area,
                    0.0,
                    abs_tol=1e-8
                ):

                    msg = (
                        f"第 {index} 个 Polygon 面积为零。"
                    )

                    errors.append(msg)

                    self._add_object_issue(
                        report,
                        obj,
                        "zero_area",
                        CheckStatus.FAIL,
                        msg,
                        points
                    )

                    self._update_status(
                        statuses,
                        index,
                        CheckStatus.FAIL
                    )

            # 检查重复顶点。

            if len(set(points)) != len(points):

                msg = (
                    f"第 {index} 个 Polygon 存在重复顶点。"
                )

                warnings.append(msg)

                self._add_object_issue(
                    report,
                    obj,
                    "duplicate_vertices",
                    CheckStatus.WARNING,
                    msg,
                    points
                )

                self._update_status(
                    statuses,
                    index,
                    CheckStatus.WARNING
                )

        # 保存供 Review Page 使用的 Polygon 数据。

        for obj in annotation.objects:

            report.polygon_shapes.append(
                PolygonShapeInfo(
                    shape_index=obj.shape_index,
                    label=self._label(obj),
                    shape_type=obj.shape_type,
                    points=self._preview_points(obj),
                    status=statuses.get(
                        obj.shape_index,
                        CheckStatus.PASS
                    ),
                )
            )

        self._add_validation_summary(
            report,
            errors,
            warnings
        )

    def _validate_yolo(
        self,
        report,
        annotation,
        valid_labels
    ):
        """将 YOLO 解析器的结构化异常转换为 Review Page 数据。"""

        statuses = {}
        errors = []
        warnings = []

        for issue in annotation.issues:

            if issue.shape_index is None:
                continue

            if not (
                1 <= issue.shape_index
                <= len(annotation.objects)
            ):
                continue

            obj = annotation.objects[
                issue.shape_index - 1
            ]

            status = (
                CheckStatus.FAIL
                if issue.severity.upper() == "ERROR"
                else CheckStatus.WARNING
            )

            self._add_object_issue(
                report,
                obj,
                issue.code,
                status,
                issue.message
            )

            self._update_status(
                statuses,
                obj.shape_index,
                status
            )

            (
                errors
                if status == CheckStatus.FAIL
                else warnings
            ).append(issue.message)

        # 显式 class_id_map 与 labels.json 同时使用时，
        # 再核对类别名称是否属于当前数据集。

        if valid_labels is not None:

            for obj in annotation.objects:

                if (
                    obj.label is not None
                    and obj.label not in valid_labels
                ):

                    msg = (
                        f"第 {obj.shape_index} 个对象映射到"
                        f"未定义类别：{obj.label}"
                    )

                    errors.append(msg)

                    self._add_object_issue(
                        report,
                        obj,
                        "unknown_class",
                        CheckStatus.FAIL,
                        msg
                    )

                    self._update_status(
                        statuses,
                        obj.shape_index,
                        CheckStatus.FAIL
                    )

        # 保存 YOLO 对象可视化信息。

        for obj in annotation.objects:

            report.polygon_shapes.append(
                PolygonShapeInfo(
                    shape_index=obj.shape_index,
                    label=self._label(obj),
                    shape_type=obj.shape_type,
                    points=self._preview_points(obj),
                    status=statuses.get(
                        obj.shape_index,
                        CheckStatus.PASS
                    ),
                )
            )

        self._add_validation_summary(
            report,
            errors,
            warnings
        )

    def _check_image(
        self,
        report,
        image_path
    ):
        """检查图片可读性、尺寸、亮度、对比度和清晰度。"""

        if not image_path.is_file():

            self._add_result(
                report,
                "image_exists",
                CheckStatus.FAIL,
                "图片文件不存在。"
            )

            return False

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:

            self._add_result(
                report,
                "image_format",
                CheckStatus.FAIL,
                "不支持的图片格式。"
            )

            return False

        try:

            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:

                image.load()

                width, height = image.size

                if width <= 0 or height <= 0:
                    raise ValueError("图片尺寸无效。")

                report.image_width = width
                report.image_height = height

                self._add_result(
                    report,
                    "image_read",
                    CheckStatus.PASS,
                    "图片可以正常读取。"
                )

                self._add_result(
                    report,
                    "image_size",
                    CheckStatus.PASS,
                    f"图片尺寸：{width} × {height}。"
                )

                gray = image.convert("L")

                brightness = ImageStat.Stat(gray).mean[0]
                contrast = ImageStat.Stat(gray).stddev[0]

                sharpness = ImageStat.Stat(
                    gray.filter(ImageFilter.FIND_EDGES)
                ).var[0]

                report.brightness = brightness
                report.contrast = contrast
                report.sharpness = sharpness

                if brightness < self.min_brightness:

                    status = CheckStatus.WARNING
                    msg = f"图片亮度偏低：{brightness:.2f}。"

                elif brightness > self.max_brightness:

                    status = CheckStatus.WARNING
                    msg = f"图片亮度偏高：{brightness:.2f}。"

                else:

                    status = CheckStatus.PASS
                    msg = f"图片亮度正常：{brightness:.2f}。"

                self._add_result(
                    report,
                    "brightness",
                    status,
                    msg
                )

                if contrast < self.min_contrast:

                    status = CheckStatus.WARNING
                    msg = f"图片对比度偏低：{contrast:.2f}。"

                else:

                    status = CheckStatus.PASS
                    msg = f"图片对比度正常：{contrast:.2f}。"

                self._add_result(
                    report,
                    "contrast",
                    status,
                    msg
                )

                if sharpness < self.min_sharpness:

                    status = CheckStatus.WARNING
                    msg = f"图片边缘响应较弱：{sharpness:.2f}。"

                else:

                    status = CheckStatus.PASS
                    msg = f"图片边缘响应正常：{sharpness:.2f}。"

                self._add_result(
                    report,
                    "sharpness",
                    status,
                    msg
                )

        except (
            OSError,
            ValueError,
            UnidentifiedImageError
        ) as error:

            self._add_result(
                report,
                "image_read",
                CheckStatus.FAIL,
                f"图片读取失败：{error}"
            )

            return False

        return True

    def check(
        self,
        image_path,
        annotation_path=None,
        labels_path=None,
        annotation_type=None,
        class_id_map: Mapping[int | str, str] | None = None,
    ) -> QualityReport:
        """
        检查图片及其标注文件。

        annotation_path:
            支持 LabelMe JSON 和 YOLO TXT。

        annotation_type:
            仅用于 YOLO，可选 detection / segmentation。
            不提供时按 TXT 每行列数自动识别。
            空 TXT 必须显式指定类型。

        class_id_map:
            可选的 YOLO 类别 ID -> category_key 映射。
            未提供时自动使用 labels.json 中的
            yolo_id/category_key。

        LabelMe:
            使用 labels.json 中的 labelme_labels 验证。
        """

        image_path = Path(image_path)

        annotation_path = (
            Path(annotation_path)
            if annotation_path
            else None
        )

        labels_path = (
            Path(labels_path)
            if labels_path
            else None
        )

        report = QualityReport(
            image_path=image_path
        )

        # 1. 图片质量检测。

        if not self._check_image(
            report,
            image_path
        ):
            return report

        # 2. 标注文件检查。

        if annotation_path is None:

            self._add_result(
                report,
                "annotation_file",
                CheckStatus.WARNING,
                "尚未提供标注文件。"
            )

            return report

        if not annotation_path.is_file():

            self._add_result(
                report,
                "annotation_file",
                CheckStatus.WARNING,
                "未找到对应的标注文件。"
            )

            return report

        # 3. 加载新版类别配置。

        valid_labels = None
        valid_labelme_labels = None
        labels_id_map = None

        if labels_path is not None:

            if not labels_path.is_file():

                self._add_result(
                    report,
                    "class_config",
                    CheckStatus.FAIL,
                    "类别配置文件不存在。"
                )

                return report

            try:

                (
                    valid_labels,
                    valid_labelme_labels,
                    labels_id_map,
                ) = self._load_class_config(
                    labels_path
                )

            except (
                OSError,
                UnicodeError,
                json.JSONDecodeError,
                ValueError,
                TypeError
            ) as error:

                self._add_result(
                    report,
                    "class_config",
                    CheckStatus.FAIL,
                    f"类别配置读取失败：{error}"
                )

                return report

            self._add_result(
                report,
                "class_config",
                CheckStatus.PASS,
                "类别配置读取成功。"
            )

        # 4. 根据文件后缀解析标注。

        suffix = annotation_path.suffix.lower()

        try:

            if suffix == ".json":

                raw = load_labelme_json(
                    annotation_path
                )

                annotation = normalize_annotation(raw)

                report.annotation_format = "labelme_json"
                report.annotation_type = "labelme"

                self._add_result(
                    report,
                    "json_parse",
                    CheckStatus.PASS,
                    "JSON 文件解析成功。"
                )

            elif suffix == ".txt":

                if class_id_map is not None:

                    effective_map = class_id_map

                    if valid_labels is None:
                        valid_labels = set(class_id_map.values())

                elif labels_path is not None:

                    # 即使映射为空，也要传入。
                    # 这样未映射的 class_id 会被报告。

                    effective_map = labels_id_map

                else:

                    effective_map = None

                raw = load_yolo_txt(
                    annotation_path,
                    annotation_type=annotation_type,
                    class_id_map=effective_map,
                )

                annotation = normalize_annotation(
                    raw,
                    image_width=report.image_width,
                    image_height=report.image_height,
                    image_path=str(image_path),
                )

                report.annotation_format = "yolo_txt"
                report.annotation_type = raw.annotation_type

                self._add_result(
                    report,
                    "txt_parse",
                    CheckStatus.PASS,
                    "YOLO TXT 文件解析成功。"
                )

            else:

                self._add_result(
                    report,
                    "annotation_parse",
                    CheckStatus.FAIL,
                    "不支持的标注文件格式。目前支持 LabelMe JSON 和 YOLO TXT。"
                )

                return report

        except (
            LabelMeJSONError,
            YOLOTXTError,
            AnnotationModelError,
            OSError,
            UnicodeError,
            ValueError,
            TypeError
        ) as error:

            name = (
                "json_parse"
                if suffix == ".json"
                else "txt_parse"
            )

            self._add_result(
                report,
                name,
                CheckStatus.FAIL,
                f"标注文件解析失败：{error}"
            )

            return report

        report.annotation_count = annotation.object_count

        # 5. LabelMe JSON 检查。

        if report.annotation_format == "labelme_json":

            if (
                annotation.image_path is not None
                and Path(annotation.image_path).name.casefold()
                != image_path.name.casefold()
            ):

                self._add_result(
                    report,
                    "image_match",
                    CheckStatus.FAIL,
                    "JSON 中的 imagePath 与原始图片名称不匹配。"
                )

            else:

                self._add_result(
                    report,
                    "image_match",
                    CheckStatus.PASS,
                    "图片名称匹配。"
                )

            if (
                annotation.image_width is not None
                and annotation.image_height is not None
                and (
                    annotation.image_width != report.image_width
                    or annotation.image_height != report.image_height
                )
            ):

                self._add_result(
                    report,
                    "dimension_match",
                    CheckStatus.FAIL,
                    "JSON 中记录的图片尺寸与原始图片不一致。"
                )

            else:

                self._add_result(
                    report,
                    "dimension_match",
                    CheckStatus.PASS,
                    "图片尺寸匹配或 JSON 未提供尺寸信息。"
                )

            self._validate_labelme(
                report,
                annotation,
                valid_labelme_labels,
            )

        # 6. YOLO TXT 检查。

        else:

            if (
                annotation_path.stem.casefold()
                != image_path.stem.casefold()
            ):

                self._add_result(
                    report,
                    "image_match",
                    CheckStatus.FAIL,
                    "YOLO TXT 文件名与原始图片名称不匹配。"
                )

            else:

                self._add_result(
                    report,
                    "image_match",
                    CheckStatus.PASS,
                    "图片与 YOLO TXT 文件名匹配。"
                )

            self._add_result(
                report,
                "dimension_match",
                CheckStatus.PASS,
                "YOLO 坐标已根据原始图片尺寸转换为像素坐标。"
            )

            self._validate_yolo(
                report,
                annotation,
                valid_labels
            )

        return report