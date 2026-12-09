import json
import math

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError

from zftail.core.labelme_json import (
    LabelMeJSONError,
    load_labelme_json,
)


# 支持的图片格式
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class CheckStatus(Enum):
    """质量检测状态。"""

    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"


@dataclass
class CheckResult:
    """单项质量检测结果。"""

    name: str
    status: CheckStatus
    message: str


@dataclass
class PolygonIssue:
    """单个标注对象的一项具体异常。"""

    shape_index: int
    label: str
    shape_type: str
    issue_type: str
    status: CheckStatus
    message: str
    points: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class PolygonShapeInfo:
    """供 Review Page 可视化使用的标注对象信息。"""

    shape_index: int
    label: str
    shape_type: str
    points: list[tuple[float, float]]
    status: CheckStatus = CheckStatus.PASS


@dataclass
class QualityReport:
    """一张图片的完整质量检测报告。"""

    image_path: Path
    checks: list[CheckResult] = field(default_factory=list)

    image_width: int | None = None
    image_height: int | None = None

    brightness: float | None = None
    contrast: float | None = None
    sharpness: float | None = None

    # 所有标注对象，用于 Review Page 绘制轮廓
    polygon_shapes: list[PolygonShapeInfo] = field(default_factory=list)

    # 每个标注对象对应的具体异常
    polygon_issues: list[PolygonIssue] = field(default_factory=list)

    @property
    def overall_status(self) -> CheckStatus:
        """根据所有检测项计算总体状态。"""

        statuses = [item.status for item in self.checks]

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
    """图片与 LabelMe 标注质量检测。"""

    def __init__(
        self,
        min_brightness=30,
        max_brightness=225,
        min_contrast=15,
        min_sharpness=10,
    ):
        """
        初始化质量检测参数。

        注意：这些是第一版的初始参考阈值，
        后续需要根据真实显微图像进行调整。
        """

        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_contrast = min_contrast
        self.min_sharpness = min_sharpness

    @staticmethod
    def _add_result(report, name, status, message):
        """向检测报告添加一项结果。"""

        report.checks.append(
            CheckResult(
                name=name,
                status=status,
                message=message
            )
        )

    def check(
        self,
        image_path,
        annotation_path=None,
        labels_path=None,
    ) -> QualityReport:
        """
        检测一张图片及其对应的 LabelMe JSON。

        Parameters
        ----------
        image_path : str or Path
            原始图片路径。

        annotation_path : str or Path or None
            LabelMe JSON 路径。None 表示没有提供标注文件。

        labels_path : str or Path or None
            类别配置文件路径。提供时检查类别是否合法。

        Returns
        -------
        QualityReport
            完整质量检测报告。
        """

        image_path = Path(image_path)

        if annotation_path is not None:
            annotation_path = Path(annotation_path)

        if labels_path is not None:
            labels_path = Path(labels_path)

        report = QualityReport(image_path=image_path)

        # 1. 图片文件检查
        if not image_path.is_file():
            self._add_result(
                report,
                "image_exists",
                CheckStatus.FAIL,
                "图片文件不存在。"
            )
            return report

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            self._add_result(
                report,
                "image_format",
                CheckStatus.FAIL,
                "不支持的图片格式。"
            )
            return report

        # 2. 图片读取与基本信息检查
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

                # 转换为灰度图计算图像质量
                gray = image.convert("L")

                # 亮度
                brightness = ImageStat.Stat(gray).mean[0]
                report.brightness = brightness

                if brightness < self.min_brightness:
                    self._add_result(
                        report,
                        "brightness",
                        CheckStatus.WARNING,
                        f"图片亮度偏低：{brightness:.2f}。"
                    )
                elif brightness > self.max_brightness:
                    self._add_result(
                        report,
                        "brightness",
                        CheckStatus.WARNING,
                        f"图片亮度偏高：{brightness:.2f}。"
                    )
                else:
                    self._add_result(
                        report,
                        "brightness",
                        CheckStatus.PASS,
                        f"图片亮度正常：{brightness:.2f}。"
                    )

                # 对比度：灰度标准差
                contrast = ImageStat.Stat(gray).stddev[0]
                report.contrast = contrast

                if contrast < self.min_contrast:
                    self._add_result(
                        report,
                        "contrast",
                        CheckStatus.WARNING,
                        f"图片对比度偏低：{contrast:.2f}。"
                    )
                else:
                    self._add_result(
                        report,
                        "contrast",
                        CheckStatus.PASS,
                        f"图片对比度正常：{contrast:.2f}。"
                    )

                # 清晰度：边缘响应的灰度方差
                edges = gray.filter(ImageFilter.FIND_EDGES)
                sharpness = ImageStat.Stat(edges).var[0]
                report.sharpness = sharpness

                if sharpness < self.min_sharpness:
                    self._add_result(
                        report,
                        "sharpness",
                        CheckStatus.WARNING,
                        f"图片边缘响应较弱：{sharpness:.2f}。"
                    )
                else:
                    self._add_result(
                        report,
                        "sharpness",
                        CheckStatus.PASS,
                        f"图片边缘响应正常：{sharpness:.2f}。"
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
            return report

        # 3. JSON 文件检查
        if annotation_path is None:
            self._add_result(
                report,
                "annotation_file",
                CheckStatus.WARNING,
                "尚未提供标注 JSON 文件。"
            )
            return report

        if not annotation_path.is_file():
            self._add_result(
                report,
                "annotation_file",
                CheckStatus.WARNING,
                "未找到对应的 LabelMe JSON 文件。"
            )
            return report

        try:
            annotation = load_labelme_json(annotation_path)

        except (
            LabelMeJSONError,
            OSError,
            UnicodeError
        ) as error:
            self._add_result(
                report,
                "json_parse",
                CheckStatus.FAIL,
                f"JSON 解析失败：{error}"
            )
            return report

        self._add_result(
            report,
            "json_parse",
            CheckStatus.PASS,
            "JSON 文件解析成功。"
        )

        # 4. 图片与 JSON 文件名匹配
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

        # 5. 图片尺寸匹配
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

        # 6. 读取合法类别
        valid_labels = None

        if labels_path is not None:
            try:
                with labels_path.open(
                    "r",
                    encoding="utf-8"
                ) as file:
                    label_data = json.load(file)

                classes = label_data.get("classes")

                if not isinstance(classes, list):
                    raise ValueError(
                        "labels.json 中缺少有效的 classes 列表。"
                    )

                valid_labels = set()

                for item in classes:
                    if (
                        not isinstance(item, dict)
                        or not isinstance(item.get("name"), str)
                        or not item["name"].strip()
                    ):
                        raise ValueError(
                            "labels.json 中存在无效类别配置。"
                        )

                    if item["name"] in valid_labels:
                        raise ValueError(
                            f"类别重复：{item['name']}"
                        )

                    valid_labels.add(item["name"])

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

        # 7. Polygon / 标注对象检查
        polygon_errors = []
        polygon_warnings = []

        for index, shape in enumerate(
            annotation.shapes,
            start=1
        ):
            points = list(shape.points)
            shape_status = CheckStatus.PASS

            def add_shape_issue(issue_type, status, message):
                """记录当前标注对象的一项异常，并更新对象状态。"""
                nonlocal shape_status

                report.polygon_issues.append(
                    PolygonIssue(
                        shape_index=index,
                        label=shape.label,
                        shape_type=shape.shape_type,
                        issue_type=issue_type,
                        status=status,
                        message=message,
                        points=points.copy(),
                    )
                )

                if status == CheckStatus.FAIL:
                    shape_status = CheckStatus.FAIL
                elif (
                    status == CheckStatus.WARNING
                    and shape_status != CheckStatus.FAIL
                ):
                    shape_status = CheckStatus.WARNING

            # 7.1 类别合法性
            if (
                valid_labels is not None
                and shape.label not in valid_labels
            ):
                message = (
                    f"第 {index} 个对象使用了未定义类别："
                    f"{shape.label}"
                )
                polygon_errors.append(message)
                add_shape_issue(
                    "unknown_class",
                    CheckStatus.FAIL,
                    message,
                )

            # 7.2 非 Polygon 对象
            if shape.shape_type != "polygon":
                message = (
                    f"第 {index} 个对象不是 Polygon："
                    f"{shape.shape_type}"
                )
                polygon_warnings.append(message)
                add_shape_issue(
                    "non_polygon_shape",
                    CheckStatus.WARNING,
                    message,
                )

                report.polygon_shapes.append(
                    PolygonShapeInfo(
                        shape_index=index,
                        label=shape.label,
                        shape_type=shape.shape_type,
                        points=points,
                        status=shape_status,
                    )
                )
                continue

            # 7.3 顶点数量
            if len(points) < 3:
                message = (
                    f"第 {index} 个 Polygon 少于三个顶点。"
                )
                polygon_errors.append(message)
                add_shape_issue(
                    "insufficient_points",
                    CheckStatus.FAIL,
                    message,
                )
            else:
                # 7.4 越界坐标
                out_of_bounds = any(
                    x < 0
                    or x >= report.image_width
                    or y < 0
                    or y >= report.image_height
                    for x, y in points
                )

                if out_of_bounds:
                    message = (
                        f"第 {index} 个 Polygon 存在越界坐标。"
                    )
                    polygon_errors.append(message)
                    add_shape_issue(
                        "out_of_bounds",
                        CheckStatus.FAIL,
                        message,
                    )

                # 7.5 零面积
                area = abs(
                    sum(
                        points[i][0] * points[(i + 1) % len(points)][1]
                        - points[(i + 1) % len(points)][0] * points[i][1]
                        for i in range(len(points))
                    )
                ) / 2

                if math.isclose(area, 0.0, abs_tol=1e-8):
                    message = (
                        f"第 {index} 个 Polygon 面积为零。"
                    )
                    polygon_errors.append(message)
                    add_shape_issue(
                        "zero_area",
                        CheckStatus.FAIL,
                        message,
                    )

            # 7.6 重复顶点
            if len(set(points)) != len(points):
                message = (
                    f"第 {index} 个 Polygon 存在重复顶点。"
                )
                polygon_warnings.append(message)
                add_shape_issue(
                    "duplicate_vertices",
                    CheckStatus.WARNING,
                    message,
                )

            # 保存当前标注对象，供 Review Page 绘制
            report.polygon_shapes.append(
                PolygonShapeInfo(
                    shape_index=index,
                    label=shape.label,
                    shape_type=shape.shape_type,
                    points=points,
                    status=shape_status,
                )
            )

        # 7.7 汇总 Polygon 检测结果
        if polygon_errors:
            self._add_result(
                report,
                "polygon_validation",
                CheckStatus.FAIL,
                "；".join(polygon_errors)
            )
        elif polygon_warnings:
            self._add_result(
                report,
                "polygon_validation",
                CheckStatus.WARNING,
                "；".join(polygon_warnings)
            )
        else:
            self._add_result(
                report,
                "polygon_validation",
                CheckStatus.PASS,
                "Polygon 标注结构检查通过。"
            )

        return report
