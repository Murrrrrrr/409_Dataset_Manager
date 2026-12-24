import math

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


class YOLOTXTError(ValueError):
    """YOLO TXT 标注格式错误。"""


@dataclass(frozen=True)
class YOLOValidationIssue:
    """解析成功但需要进一步质量检查的标注问题。"""

    line_number: int
    code: str
    message: str
    severity: str = "WARNING"


@dataclass
class YOLOObject:
    """表示 YOLO TXT 中的一个标注对象。

    Detection:
        bbox_center_xywh 保存归一化的
        (中心点 x, 中心点 y, 宽, 高)。

    Segmentation:
        points 保存归一化的 Polygon 顶点 (x, y)。
    """

    class_id: int
    class_name: str | None
    annotation_type: str
    line_number: int

    bbox_center_xywh: tuple[
        float, float, float, float
    ] | None = None

    points: list[tuple[float, float]] = field(
        default_factory=list
    )

    @property
    def point_count(self) -> int:
        """返回 Polygon 顶点数量。"""

        return len(self.points)

    @property
    def bbox_xyxy(self) -> tuple[
        float, float, float, float
    ] | None:
        """返回归一化的 (x_min, y_min, x_max, y_max)。

        Detection 根据中心点和宽高计算；
        Segmentation 根据 Polygon 顶点计算。
        """

        if self.bbox_center_xywh is not None:

            center_x, center_y, width, height = (
                self.bbox_center_xywh
            )

            return (
                center_x - width / 2,
                center_y - height / 2,
                center_x + width / 2,
                center_y + height / 2,
            )

        if self.points:

            xs = [point[0] for point in self.points]
            ys = [point[1] for point in self.points]

            return (
                min(xs),
                min(ys),
                max(xs),
                max(ys),
            )

        return None

    @property
    def bbox_xywh(self) -> tuple[
        float, float, float, float
    ] | None:
        """返回归一化的 (左上角 x, 左上角 y, 宽, 高)。"""

        bbox = self.bbox_xyxy

        if bbox is None:
            return None

        x_min, y_min, x_max, y_max = bbox

        return (
            x_min,
            y_min,
            x_max - x_min,
            y_max - y_min,
        )

    def to_pixel_points(
        self,
        image_width: int,
        image_height: int,
    ) -> list[tuple[float, float]]:
        """将归一化 Polygon 坐标转换为像素坐标。"""

        _validate_image_size(image_width, image_height)

        return [
            (
                x * image_width,
                y * image_height,
            )
            for x, y in self.points
        ]

    def to_pixel_bbox_xywh(
        self,
        image_width: int,
        image_height: int,
    ) -> tuple[float, float, float, float] | None:
        """将标注框转换为像素单位的 (左上角 x, 左上角 y, 宽, 高)。"""

        _validate_image_size(image_width, image_height)

        bbox = self.bbox_xywh

        if bbox is None:
            return None

        x, y, width, height = bbox

        return (
            x * image_width,
            y * image_height,
            width * image_width,
            height * image_height,
        )


@dataclass
class YOLOAnnotation:
    """表示一张图片对应的 YOLO TXT 标注数据。"""

    annotation_type: str
    objects: list[YOLOObject]

    source_path: str | None = None

    issues: list[YOLOValidationIssue] = field(
        default_factory=list
    )

    @property
    def object_count(self) -> int:
        """返回标注对象总数。"""

        return len(self.objects)

    @property
    def class_id_counts(self) -> dict[int, int]:
        """按原始 YOLO 类别 ID 统计对象数量。"""

        counts = {}

        for obj in self.objects:

            counts[obj.class_id] = (
                counts.get(obj.class_id, 0) + 1
            )

        return counts

    @property
    def class_name_counts(self) -> dict[str, int]:
        """按已映射的统一类别名称统计对象数量。"""

        counts = {}

        for obj in self.objects:

            if obj.class_name is None:
                continue

            counts[obj.class_name] = (
                counts.get(obj.class_name, 0) + 1
            )

        return counts

    @property
    def is_empty(self) -> bool:
        """判断当前 TXT 是否没有标注对象。"""

        return len(self.objects) == 0


def _validate_image_size(
    image_width: int,
    image_height: int,
) -> None:
    """检查传入的图片尺寸是否合法。"""

    for name, value in (
        ("image_width", image_width),
        ("image_height", image_height),
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):

            raise ValueError(
                f"{name} 必须是大于 0 的整数。"
            )


def _normalize_annotation_type(
    annotation_type: str | None,
) -> str | None:
    """将标注格式名称转换为 detection 或 segmentation。"""

    if annotation_type is None:
        return None

    if not isinstance(annotation_type, str):

        raise YOLOTXTError(
            "annotation_type 必须是字符串或 null。"
        )

    value = (
        annotation_type
        .strip()
        .lower()
        .replace("-", "_")
    )

    aliases = {
        "detection": "detection",
        "detect": "detection",
        "bbox": "detection",
        "yolo_detection": "detection",

        "segmentation": "segmentation",
        "segment": "segmentation",
        "polygon": "segmentation",
        "yolo_segmentation": "segmentation",
    }

    if value not in aliases:

        raise YOLOTXTError(
            "不支持的标注格式。"
            "请使用 detection 或 segmentation。"
        )

    return aliases[value]


def _normalize_class_id_map(
    class_id_map: Mapping[int | str, str] | None,
) -> dict[int, str]:
    """规范化数据集自己的类别 ID 映射。"""

    if class_id_map is None:
        return {}

    if not isinstance(class_id_map, Mapping):

        raise YOLOTXTError(
            "class_id_map 必须是字典或 null。"
        )

    normalized = {}

    for raw_id, raw_name in class_id_map.items():

        if isinstance(raw_id, bool):

            raise YOLOTXTError(
                "类别映射的 ID 必须是非负整数。"
            )

        if isinstance(raw_id, int):

            class_id = raw_id

        elif isinstance(raw_id, str):

            text_id = raw_id.strip()

            if not text_id.isdigit():

                raise YOLOTXTError(
                    f"类别映射 ID {raw_id!r} "
                    "不是有效的非负整数。"
                )

            class_id = int(text_id)

        else:

            raise YOLOTXTError(
                f"类别映射 ID {raw_id!r} "
                "必须是整数或数字字符串。"
            )

        if class_id < 0:

            raise YOLOTXTError(
                "类别映射 ID 不能为负数。"
            )

        if class_id in normalized:

            raise YOLOTXTError(
                f"类别映射中存在重复的类别 ID：{class_id}。"
            )

        if (
            not isinstance(raw_name, str)
            or not raw_name.strip()
        ):

            raise YOLOTXTError(
                f"类别 ID {class_id} "
                "对应的类别名称必须是非空字符串。"
            )

        normalized[class_id] = raw_name.strip()

    return normalized


def _parse_class_id(
    token: str,
    line_number: int,
) -> int:
    """解析单行中的类别 ID。"""

    try:

        class_id = int(token)

    except ValueError as error:

        raise YOLOTXTError(
            f"第 {line_number} 行的类别 ID "
            f"必须是整数：{token!r}。"
        ) from error

    if class_id < 0:

        raise YOLOTXTError(
            f"第 {line_number} 行的类别 ID 不能为负数。"
        )

    return class_id


def _parse_finite_float(
    token: str,
    line_number: int,
    coordinate_index: int,
) -> float:
    """解析有限数值，拒绝 NaN 和无穷大。"""

    try:

        value = float(token)

    except ValueError as error:

        raise YOLOTXTError(
            f"第 {line_number} 行第 "
            f"{coordinate_index} 个坐标不是有效数字：{token!r}。"
        ) from error

    if not math.isfinite(value):

        raise YOLOTXTError(
            f"第 {line_number} 行第 "
            f"{coordinate_index} 个坐标不是有限数值。"
        )

    return value


def _detect_row_type(
    tokens: list[str],
    line_number: int,
) -> str:
    """根据单行列数识别 YOLO 标注类型。"""

    token_count = len(tokens)

    if token_count == 5:
        return "detection"

    if token_count >= 7 and token_count % 2 == 1:
        return "segmentation"

    raise YOLOTXTError(
        f"第 {line_number} 行共有 {token_count} 列，"
        "无法识别为 YOLO Detection（5列）"
        "或 YOLO Segmentation（至少7列且为奇数列）。"
    )


def _polygon_area(
    points: list[tuple[float, float]],
) -> float:
    """使用鞋带公式计算 Polygon 面积。"""

    if len(points) < 3:
        return 0.0

    area_sum = 0.0

    for index, (x1, y1) in enumerate(points):

        x2, y2 = points[
            (index + 1) % len(points)
        ]

        area_sum += x1 * y2 - x2 * y1

    return abs(area_sum) / 2.0


def _add_issue(
    issues: list[YOLOValidationIssue],
    line_number: int,
    code: str,
    message: str,
    severity: str = "WARNING",
) -> None:

    issues.append(
        YOLOValidationIssue(
            line_number=line_number,
            code=code,
            message=message,
            severity=severity,
        )
    )


def _validate_detection_object(
    obj: YOLOObject,
    issues: list[YOLOValidationIssue],
) -> None:
    """记录 Detection 标注中的几何问题。"""

    if obj.bbox_center_xywh is None:
        return

    center_x, center_y, width, height = (
        obj.bbox_center_xywh
    )

    values = (
        ("中心点 X", center_x),
        ("中心点 Y", center_y),
        ("宽度", width),
        ("高度", height),
    )

    for name, value in values:

        if not 0.0 <= value <= 1.0:

            _add_issue(
                issues,
                obj.line_number,
                "coordinate_out_of_range",
                f"{name}为 {value}，"
                "超出归一化坐标范围 [0, 1]。",
                "ERROR",
            )

    if width <= 0.0 or height <= 0.0:

        _add_issue(
            issues,
            obj.line_number,
            "non_positive_bbox_size",
            "Bounding Box 的宽度和高度必须大于 0。",
            "ERROR",
        )

    bbox = obj.bbox_xyxy

    if bbox is not None:

        x_min, y_min, x_max, y_max = bbox

        if (
            x_min < 0.0
            or y_min < 0.0
            or x_max > 1.0
            or y_max > 1.0
        ):

            _add_issue(
                issues,
                obj.line_number,
                "bbox_out_of_bounds",
                "Bounding Box 超出图片边界。",
                "ERROR",
            )


def _validate_segmentation_object(
    obj: YOLOObject,
    issues: list[YOLOValidationIssue],
) -> None:
    """记录 Segmentation Polygon 中的几何问题。"""

    for point_index, (x, y) in enumerate(
        obj.points,
        start=1,
    ):

        if not (
            0.0 <= x <= 1.0
            and 0.0 <= y <= 1.0
        ):

            _add_issue(
                issues,
                obj.line_number,
                "coordinate_out_of_range",
                f"第 {point_index} 个 Polygon 顶点 "
                f"({x}, {y}) 超出归一化坐标范围 [0, 1]。",
                "ERROR",
            )

    if len(set(obj.points)) != len(obj.points):

        _add_issue(
            issues,
            obj.line_number,
            "duplicate_polygon_points",
            "Polygon 中存在重复顶点。",
            "WARNING",
        )

    if _polygon_area(obj.points) <= 1e-12:

        _add_issue(
            issues,
            obj.line_number,
            "zero_area_polygon",
            "Polygon 面积为零或接近零。",
            "ERROR",
        )


def parse_yolo_txt_data(
    text: str,
    annotation_type: str | None = None,
    class_id_map: Mapping[int | str, str] | None = None,
) -> YOLOAnnotation:
    """解析内存中的 YOLO Detection 或 YOLO Segmentation TXT 内容。

    Parameters
    ----------
    text:
        TXT 文件的完整文本。

    annotation_type:
        可选，detection 或 segmentation。
        不提供时，根据非空行的列数自动识别。
        空 TXT 必须显式指定格式。

    class_id_map:
        可选，当前数据集自己的 YOLO 类别 ID
        到统一类别名称的映射。

        例如：
        {
            "0": "vessel",
            "1": "cell"
        }

        不提供时保留原始 class_id，
        class_name 为 None。

    Returns
    -------
    YOLOAnnotation
        解析后的标注对象和几何质量问题。
    """

    if not isinstance(text, str):

        raise YOLOTXTError(
            "TXT 内容必须是字符串。"
        )

    expected_type = _normalize_annotation_type(
        annotation_type
    )

    normalized_class_map = _normalize_class_id_map(
        class_id_map
    )

    has_class_map = class_id_map is not None

    parsed_lines = []

    for line_number, raw_line in enumerate(
        text.splitlines(),
        start=1,
    ):

        stripped_line = raw_line.strip()

        if not stripped_line:
            continue

        tokens = stripped_line.split()

        row_type = _detect_row_type(
            tokens,
            line_number,
        )

        if (
            expected_type is not None
            and row_type != expected_type
        ):

            raise YOLOTXTError(
                f"第 {line_number} 行被识别为 {row_type}，"
                f"但指定的标注格式为 {expected_type}。"
            )

        parsed_lines.append(
            (line_number, tokens, row_type)
        )

    if not parsed_lines:

        if expected_type is None:

            raise YOLOTXTError(
                "TXT 文件为空，无法自动判断标注格式。"
                "请通过 annotation_type 显式指定 "
                "detection 或 segmentation。"
            )

        return YOLOAnnotation(
            annotation_type=expected_type,
            objects=[],
            issues=[],
        )

    detected_types = {
        row_type
        for _, _, row_type in parsed_lines
    }

    if len(detected_types) != 1:

        raise YOLOTXTError(
            "同一个 TXT 文件中混合了 Detection "
            "和 Segmentation 标注。"
            "请将两种格式分别存放在不同目录。"
        )

    detected_type = detected_types.pop()

    objects = []
    issues = []

    for line_number, tokens, row_type in parsed_lines:

        class_id = _parse_class_id(
            tokens[0],
            line_number,
        )

        class_name = normalized_class_map.get(
            class_id
        )

        if has_class_map and class_name is None:

            _add_issue(
                issues,
                line_number,
                "unmapped_class_id",
                f"类别 ID {class_id} "
                "未在当前数据集的类别映射中定义。",
                "ERROR",
            )

        coordinates = [
            _parse_finite_float(
                token,
                line_number,
                index,
            )
            for index, token in enumerate(
                tokens[1:],
                start=1,
            )
        ]

        if row_type == "detection":

            obj = YOLOObject(
                class_id=class_id,
                class_name=class_name,
                annotation_type="detection",
                line_number=line_number,
                bbox_center_xywh=(
                    coordinates[0],
                    coordinates[1],
                    coordinates[2],
                    coordinates[3],
                ),
            )

            _validate_detection_object(
                obj,
                issues,
            )

        else:

            points = [
                (
                    coordinates[index],
                    coordinates[index + 1],
                )
                for index in range(
                    0,
                    len(coordinates),
                    2,
                )
            ]

            obj = YOLOObject(
                class_id=class_id,
                class_name=class_name,
                annotation_type="segmentation",
                line_number=line_number,
                points=points,
            )

            _validate_segmentation_object(
                obj,
                issues,
            )

        objects.append(obj)

    return YOLOAnnotation(
        annotation_type=detected_type,
        objects=objects,
        issues=issues,
    )


def load_yolo_txt(
    txt_path: str | Path,
    annotation_type: str | None = None,
    class_id_map: Mapping[int | str, str] | None = None,
) -> YOLOAnnotation:
    """从磁盘读取并解析 YOLO TXT 文件。"""

    txt_path = Path(txt_path)

    if not txt_path.is_file():

        raise FileNotFoundError(
            f"找不到 YOLO TXT 文件：{txt_path}"
        )

    try:

        text = txt_path.read_text(
            encoding="utf-8"
        )

    except UnicodeDecodeError as error:

        raise YOLOTXTError(
            f"TXT 文件编码错误：{txt_path}"
        ) from error

    annotation = parse_yolo_txt_data(
        text=text,
        annotation_type=annotation_type,
        class_id_map=class_id_map,
    )

    annotation.source_path = str(txt_path)

    return annotation
