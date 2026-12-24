
from dataclasses import dataclass, field
from typing import Any

from zftail.core.labelme_json import LabelMeAnnotation
from zftail.core.yolo_txt import YOLOAnnotation


class AnnotationModelError(ValueError):
    """统一标注数据结构转换错误。"""


@dataclass
class AnnotationIssue:
    """统一标注异常信息。

    severity:
        WARNING：警告
        ERROR：错误
    """

    code: str
    message: str
    severity: str = "WARNING"

    shape_index: int | None = None
    line_number: int | None = None


@dataclass
class AnnotationObject:
    """统一表示一个标注对象。

    坐标约定：
        points：像素坐标 (x, y)。
        bbox_xywh：像素坐标 (左上角 x, 左上角 y, 宽, 高)。

    geometry_type:
        polygon：多边形轮廓。
        bbox：矩形框。
        points：其他点或线类型。
    """

    shape_index: int

    label: str | None

    shape_type: str

    geometry_type: str

    points: list[tuple[float, float]] = field(
        default_factory=list
    )

    bbox_xywh: tuple[
        float, float, float, float
    ] | None = None

    class_id: int | None = None

    group_id: int | None = None

    flags: dict[str, Any] = field(
        default_factory=dict
    )

    description: str | None = None

    line_number: int | None = None

    @property
    def point_count(self) -> int:
        """返回当前标注对象的顶点数量。"""

        return len(self.points)

    @property
    def bbox_xyxy(self) -> tuple[
        float, float, float, float
    ] | None:
        """返回 (x_min, y_min, x_max, y_max)。"""

        if self.bbox_xywh is None:
            return None

        x, y, width, height = self.bbox_xywh

        return (
            x,
            y,
            x + width,
            y + height,
        )


@dataclass
class AnnotationDocument:
    """统一表示一张图片对应的全部标注数据。

    所有几何坐标均使用像素单位。
    """

    source_format: str

    annotation_type: str

    objects: list[AnnotationObject]

    image_path: str | None = None

    image_width: int | None = None

    image_height: int | None = None

    source_path: str | None = None

    issues: list[AnnotationIssue] = field(
        default_factory=list
    )

    coordinate_space: str = "pixel"

    @property
    def object_count(self) -> int:
        """返回标注对象总数。"""

        return len(self.objects)

    @property
    def is_empty(self) -> bool:
        """判断是否为空标注。"""

        return len(self.objects) == 0

    @property
    def class_counts(self) -> dict[str, int]:
        """按类别名称统计标注对象数量。"""

        counts = {}

        for obj in self.objects:

            if obj.label is None:
                continue

            counts[obj.label] = (
                counts.get(obj.label, 0) + 1
            )

        return counts

    @property
    def class_name_counts(self) -> dict[str, int]:
        """按类别名称统计，作为 class_counts 的明确别名。"""

        return self.class_counts

    @property
    def class_id_counts(self) -> dict[int, int]:
        """按原始类别 ID 统计标注对象数量。"""

        counts = {}

        for obj in self.objects:

            if obj.class_id is None:
                continue

            counts[obj.class_id] = (
                counts.get(obj.class_id, 0) + 1
            )

        return counts

    @property
    def issue_count(self) -> int:
        """返回异常数量。"""

        return len(self.issues)

    @property
    def has_errors(self) -> bool:
        """判断是否存在 ERROR 级别异常。"""

        return any(
            issue.severity.upper() == "ERROR"
            for issue in self.issues
        )

    @property
    def has_warnings(self) -> bool:
        """判断是否存在 WARNING 级别异常。"""

        return any(
            issue.severity.upper() == "WARNING"
            for issue in self.issues
        )


def _validate_image_size(
    image_width: int,
    image_height: int,
) -> None:
    """验证图片尺寸。"""

    for name, value in (
        ("image_width", image_width),
        ("image_height", image_height),
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):

            raise AnnotationModelError(
                f"{name} 必须是大于 0 的整数。"
            )


def _bbox_from_points(
    points: list[tuple[float, float]],
) -> tuple[float, float, float, float] | None:
    """根据像素坐标计算 Bounding Box。"""

    if not points:
        return None

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]

    x_min = min(xs)
    y_min = min(ys)

    x_max = max(xs)
    y_max = max(ys)

    return (
        x_min,
        y_min,
        x_max - x_min,
        y_max - y_min,
    )


def from_labelme_annotation(
    annotation: LabelMeAnnotation,
) -> AnnotationDocument:
    """将 LabelMeAnnotation 转换为统一标注数据结构。

    LabelMe 原始坐标已经是像素坐标，
    因此不进行归一化坐标转换。
    """

    if not isinstance(annotation, LabelMeAnnotation):

        raise AnnotationModelError(
            "输入对象不是有效的 LabelMeAnnotation。"
        )

    objects = []

    for index, shape in enumerate(
        annotation.shapes,
        start=1,
    ):

        shape_type = shape.shape_type.lower()

        if shape_type == "polygon":

            geometry_type = "polygon"

        elif shape_type == "rectangle":

            geometry_type = "bbox"

        else:

            geometry_type = "points"

        points = list(shape.points)

        bbox_xywh = _bbox_from_points(points)

        obj = AnnotationObject(
            shape_index=index,
            label=shape.label,
            shape_type=shape.shape_type,
            geometry_type=geometry_type,
            points=points,
            bbox_xywh=bbox_xywh,
            class_id=None,
            group_id=shape.group_id,
            flags=dict(shape.flags),
            description=shape.description,
        )

        objects.append(obj)

    return AnnotationDocument(
        source_format="labelme_json",
        annotation_type="labelme",
        objects=objects,
        image_path=annotation.image_path,
        image_width=annotation.image_width,
        image_height=annotation.image_height,
        issues=[],
    )


def from_yolo_annotation(
    annotation: YOLOAnnotation,
    image_width: int,
    image_height: int,
    image_path: str | None = None,
) -> AnnotationDocument:
    """将 YOLOAnnotation 转换为统一标注数据结构。

    YOLO 原始坐标为归一化坐标，
    本函数统一转换为像素坐标。

    Detection:
        生成像素单位 bbox_xywh。

    Segmentation:
        生成像素单位 Polygon points，
        并根据 Polygon 计算 bbox_xywh。
    """

    if not isinstance(annotation, YOLOAnnotation):

        raise AnnotationModelError(
            "输入对象不是有效的 YOLOAnnotation。"
        )

    _validate_image_size(
        image_width,
        image_height,
    )

    if annotation.annotation_type not in (
        "detection",
        "segmentation",
    ):

        raise AnnotationModelError(
            f"不支持的 YOLO 标注类型："
            f"{annotation.annotation_type}"
        )

    objects = []

    line_to_shape_index = {}

    for index, yolo_object in enumerate(
        annotation.objects,
        start=1,
    ):

        line_to_shape_index[
            yolo_object.line_number
        ] = index

        if yolo_object.annotation_type == "detection":

            if yolo_object.bbox_xywh is None:

                raise AnnotationModelError(
                    f"第 {yolo_object.line_number} 行"
                    "缺少有效 Bounding Box。"
                )

            x, y, width, height = (
                yolo_object.bbox_xywh
            )

            pixel_bbox = (
                x * image_width,
                y * image_height,
                width * image_width,
                height * image_height,
            )

            obj = AnnotationObject(
                shape_index=index,
                label=yolo_object.class_name,
                class_id=yolo_object.class_id,
                shape_type="rectangle",
                geometry_type="bbox",
                points=[],
                bbox_xywh=pixel_bbox,
                line_number=yolo_object.line_number,
            )

        elif yolo_object.annotation_type == "segmentation":

            pixel_points = [
                (
                    x * image_width,
                    y * image_height,
                )
                for x, y in yolo_object.points
            ]

            pixel_bbox = _bbox_from_points(
                pixel_points
            )

            obj = AnnotationObject(
                shape_index=index,
                label=yolo_object.class_name,
                class_id=yolo_object.class_id,
                shape_type="polygon",
                geometry_type="polygon",
                points=pixel_points,
                bbox_xywh=pixel_bbox,
                line_number=yolo_object.line_number,
            )

        else:

            raise AnnotationModelError(
                f"第 {index} 个 YOLO 对象的标注类型"
                f"不受支持：{yolo_object.annotation_type}"
            )

        objects.append(obj)

    # 将 YOLO 解析器产生的质量问题转换为统一格式
    issues = []

    for issue in annotation.issues:

        shape_index = line_to_shape_index.get(
            issue.line_number
        )

        issues.append(
            AnnotationIssue(
                code=issue.code,
                message=issue.message,
                severity=issue.severity,
                shape_index=shape_index,
                line_number=issue.line_number,
            )
        )

    return AnnotationDocument(
        source_format=(
            f"yolo_{annotation.annotation_type}"
        ),
        annotation_type=annotation.annotation_type,
        objects=objects,
        image_path=image_path,
        image_width=image_width,
        image_height=image_height,
        source_path=annotation.source_path,
        issues=issues,
    )


def normalize_annotation(
    annotation,
    image_width: int | None = None,
    image_height: int | None = None,
    image_path: str | None = None,
) -> AnnotationDocument:
    """统一标注解析入口。

    自动判断输入对象属于 LabelMe 还是 YOLO。

    LabelMe：
        直接转换，保留原始像素坐标。

    YOLO：
        必须提供图片宽度和高度，
        将归一化坐标转换为像素坐标。
    """

    if isinstance(annotation, LabelMeAnnotation):

        return from_labelme_annotation(
            annotation
        )

    if isinstance(annotation, YOLOAnnotation):

        if image_width is None or image_height is None:

            raise AnnotationModelError(
                "转换 YOLO 标注时必须提供图片宽度和高度。"
            )

        return from_yolo_annotation(
            annotation=annotation,
            image_width=image_width,
            image_height=image_height,
            image_path=image_path,
        )

    raise AnnotationModelError(
        "不支持的标注数据类型。"
        "目前支持 LabelMeAnnotation 和 YOLOAnnotation。"
    )
