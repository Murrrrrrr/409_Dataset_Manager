import json
import math

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

class LabelMeJSONError(ValueError):
    """LabelMe JSON 格式错误。"""

@dataclass
class LabelMeShape:
    """表示 LabelMe 中的一个标注对象。"""
    label: str
    points: list[tuple[float, float]]
    shape_type: str

    group_id: int | None = None
    flags: dict[str, Any] = field(default_factory=dict)
    description: str | None = None

    @property
    def point_count(self) -> int:
        """返回多边形或其他形状的顶点数量。"""

        return len(self.points)

@dataclass
class LabelMeAnnotation:
    """表示一张图片对应的 LabelMe 标注数据。"""
    version: str | None
    image_path: str | None
    image_width: int | None
    image_height: int | None
    shapes: list[LabelMeShape]
    flags: dict[str, Any] = field(default_factory=dict)

    @property
    def shape_count(self) -> int:
        """返回标注对象总数。"""

        return len(self.shapes)

    @property
    def class_counts(self) -> dict[str, int]:
        """统计每种类别的标注数量。"""

        counts = {}

        for shape in self.shapes:
            counts[shape.label] = (
                counts.get(shape.label, 0) + 1
            )
        return counts

def _parse_optional_string(data, key):
    """读取可选字符串字段。"""
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise LabelMeJSONError(
            f"字段 {key} 必须是字符串或 null。"
        )
    return value

def _parse_optional_dimension(data, key):
    """读取可选图片尺寸字段。"""
    value = data.get(key)

    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise LabelMeJSONError(
            f"字段 {key} 必须是整数或 null。"
        )
    return value

def _parse_shape(shape_data, index):
    """解析单个 LabelMe Shape。"""

    if not isinstance(shape_data, dict):
        raise LabelMeJSONError(
            f"第 {index} 个标注对象必须是字典。"
        )

    # 获取类别名称
    label = shape_data.get("label")

    if not isinstance(label, str) or not label.strip():
        raise LabelMeJSONError(
            f"第 {index} 个标注对象缺少有效的 label。"
        )

    # 获取 Shape 类型
    shape_type = shape_data.get("shape_type")

    if not isinstance(shape_type, str) or not shape_type:
        raise LabelMeJSONError(
            f"第 {index} 个标注对象缺少有效的 shape_type。"
        )

    # 获取坐标
    raw_points = shape_data.get("points")

    if not isinstance(raw_points, list):
        raise LabelMeJSONError(
            f"第 {index} 个标注对象的 points 必须是列表。"
        )

    points = []

    for point_index, point in enumerate(raw_points):

        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise LabelMeJSONError(
                f"第 {index} 个标注对象的第 "
                f"{point_index} 个坐标必须包含 x 和 y。"
            )

        x, y = point

        for coordinate in (x, y):
            if (
                isinstance(coordinate, bool)
                or not isinstance(coordinate, (int, float))
                or not math.isfinite(coordinate)
            ):
                raise LabelMeJSONError(
                    f"第 {index} 个标注对象存在无效坐标。"
                )

        points.append((float(x), float(y)))

    # 获取 group_id
    group_id = shape_data.get("group_id")

    if group_id is not None:
        if isinstance(group_id, bool) or not isinstance(group_id, int):
            raise LabelMeJSONError(
                f"第 {index} 个标注对象的 group_id 必须是整数或 null。"
            )

    # 获取 flags
    flags = shape_data.get("flags", {})

    if not isinstance(flags, dict):
        raise LabelMeJSONError(
            f"第 {index} 个标注对象的 flags 必须是字典。"
        )

    description = shape_data.get("description")

    if description is not None and not isinstance(description, str):
        raise LabelMeJSONError(
            f"第 {index} 个标注对象的 description 必须是字符串或 null。"
        )

    return LabelMeShape(
        label=label,
        points=points,
        shape_type=shape_type,
        group_id=group_id,
        flags=flags,
        description=description
    )


def parse_labelme_data(data: dict) -> LabelMeAnnotation:
    """
    解析已经读取到内存中的 LabelMe JSON 字典。

    Parameters
    ----------
    data : dict
        LabelMe JSON 数据。

    Returns
    -------
    LabelMeAnnotation
        解析后的标注数据。
    """

    if not isinstance(data, dict):
        raise LabelMeJSONError(
            "LabelMe JSON 根节点必须是字典。"
        )

    # 获取图片信息
    version = _parse_optional_string(data, "version")
    image_path = _parse_optional_string(data, "imagePath")

    image_width = _parse_optional_dimension(
        data, "imageWidth"
    )

    image_height = _parse_optional_dimension(
        data, "imageHeight"
    )

    # 获取全局 flags
    flags = data.get("flags", {})

    if not isinstance(flags, dict):
        raise LabelMeJSONError(
            "全局 flags 必须是字典。"
        )

    # 获取标注列表
    raw_shapes = data.get("shapes")

    if not isinstance(raw_shapes, list):
        raise LabelMeJSONError(
            "LabelMe JSON 缺少有效的 shapes 列表。"
        )

    # 逐个解析标注对象
    shapes = [
        _parse_shape(shape_data, index)
        for index, shape_data in enumerate(raw_shapes, start=1)
    ]

    return LabelMeAnnotation(
        version=version,
        image_path=image_path,
        image_width=image_width,
        image_height=image_height,
        shapes=shapes,
        flags=flags
    )


def load_labelme_json(json_path: str | Path) -> LabelMeAnnotation:
    """
    从 JSON 文件读取并解析 LabelMe 标注。

    Parameters
    ----------
    json_path : str or Path
        LabelMe JSON 文件路径。

    Returns
    -------
    LabelMeAnnotation
        解析后的标注数据。
    """

    json_path = Path(json_path)

    if not json_path.is_file():
        raise FileNotFoundError(
            f"找不到 LabelMe JSON 文件：{json_path}"
        )

    try:
        with json_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as error:
        raise LabelMeJSONError(
            f"JSON 文件格式错误：{error}"
        ) from error

    except UnicodeDecodeError as error:
        raise LabelMeJSONError(
            f"JSON 文件编码错误：{error}"
        ) from error

    return parse_labelme_data(data)