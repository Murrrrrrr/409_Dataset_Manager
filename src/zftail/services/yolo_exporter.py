"""从已经划分的数据集导出标准 YOLO Detection / Segmentation。"""

import hashlib
import json
import math
import shutil
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from PIL import Image

from zftail.core.annotation import normalize_annotation
from zftail.core.labelme_json import parse_labelme_data
from zftail.core.yolo_txt import parse_yolo_txt_data
from zftail.services.dataset_exporter import DatasetExporter
from zftail.services.dataset_splitter import DatasetSplitter, file_hash


SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

SOURCE_FORMATS = {
    "labelme_json": ("annotations", ".json"),
    "yolo_detection": ("labels", ".txt"),
    "yolo_segmentation": ("labels", ".txt"),
}

TARGET_FORMATS = {
    "yolo_detection",
    "yolo_segmentation",
}


class YOLOExportError(ValueError):
    """导出失败；若已生成异常报告，可通过 report_path 获取。"""

    def __init__(self, message, report_path=None):
        super().__init__(message)
        self.report_path = report_path


def _write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def _safe_path(root, value, split, folder, extensions):
    """仅接受划分清单生成的子集相对路径。"""

    if (
        not isinstance(value, str)
        or "\\" in value
        or ":" in value
    ):
        raise YOLOExportError(
            "清单中的文件路径无效。"
        )

    p = PurePosixPath(value)

    if (
        p.is_absolute()
        or len(p.parts) != 3
        or p.parts[:2] != (split, folder)
        or p.name in (".", "..")
        or p.suffix.lower() not in extensions
    ):
        raise YOLOExportError(
            f"清单路径不符合划分目录结构：{value}"
        )

    path = root.joinpath(*p.parts)

    if (
        path.resolve() != path
        or not path.is_file()
    ):
        raise YOLOExportError(
            f"源文件不存在或不是安全的普通路径：{value}"
        )

    return path


def _overlaps(a, b):

    return (
        a.is_relative_to(b)
        or b.is_relative_to(a)
    )


def _bbox(bbox, width, height):

    if bbox is None or len(bbox) != 4:
        raise YOLOExportError(
            "缺少 Bounding Box。"
        )

    x, y, w, h = bbox

    if (
        not all(math.isfinite(v) for v in bbox)
        or w <= 0
        or h <= 0
    ):
        raise YOLOExportError(
            "Bounding Box 尺寸或坐标无效。"
        )

    # 只容许浮点计算误差；
    # 不修复实际越界的标注。
    eps = max(width, height) * 1e-12

    if (
        x < -eps
        or y < -eps
        or x + w > width + eps
        or y + h > height + eps
    ):
        raise YOLOExportError(
            "Bounding Box 超出图片边界。"
        )

    left = max(0.0, x)
    top = max(0.0, y)

    right = min(width, x + w)
    bottom = min(height, y + h)

    if right <= left or bottom <= top:
        raise YOLOExportError(
            "Bounding Box 面积无效。"
        )

    return (
        left,
        top,
        right - left,
        bottom - top,
    )


def _normalized_axis(start, length, limit):

    center = (start + length / 2) / limit

    extent = length / limit

    # 避免边缘框在浮点计算中出现
    # 1.0000000000000002。
    extent = min(
        extent,
        2 * center,
        2 * (1 - center),
    )

    if extent <= 0:
        raise YOLOExportError(
            "归一化后 Bounding Box 尺寸无效。"
        )

    return center, extent


def _polygon(points, width, height):

    points = list(points)

    # 只移除多边形末尾重复的闭合点。
    if (
        len(points) > 3
        and points[0] == points[-1]
    ):
        points.pop()

    if (
        len(points) < 3
        or len(set(points)) != len(points)
    ):
        raise YOLOExportError(
            "Polygon 顶点不足或存在重复顶点。"
        )

    if not all(
        math.isfinite(x)
        and math.isfinite(y)
        and 0 <= x <= width
        and 0 <= y <= height
        for x, y in points
    ):
        raise YOLOExportError(
            "Polygon 坐标无效或超出图片边界。"
        )

    area = abs(
        sum(
            x * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * y
            for i, (x, y) in enumerate(points)
        )
    ) / 2

    if (
        not math.isfinite(area)
        or area <= 0
    ):
        raise YOLOExportError(
            "Polygon 面积无效。"
        )

    return points


class YOLOExporter:
    """复用原有类别映射和统一像素坐标标注模型。"""

    @staticmethod
    def _load_document(
        data,
        fmt,
        image,
        width,
        height,
        mapper,
    ):

        if fmt == "labelme_json":

            raw = parse_labelme_data(
                json.loads(
                    data.decode("utf-8-sig")
                )
            )

            if (
                raw.image_path
                and Path(
                    raw.image_path.replace("\\", "/")
                ).name.casefold()
                != image.name.casefold()
            ):
                raise YOLOExportError(
                    "LabelMe imagePath 与图片名称不一致。"
                )

            if (
                raw.image_width not in (None, width)
                or raw.image_height not in (None, height)
            ):
                raise YOLOExportError(
                    "LabelMe 标注尺寸与实际图片不一致。"
                )

            return normalize_annotation(raw)

        raw = parse_yolo_txt_data(
            data.decode("utf-8-sig"),
            annotation_type=fmt.removeprefix("yolo_"),
            class_id_map=mapper.yolo_id_map,
        )

        document = normalize_annotation(
            raw,
            image_width=width,
            image_height=height,
            image_path=str(image),
        )

        errors = [
            issue.message
            for issue in document.issues
            if issue.severity.upper() == "ERROR"
            # 检测框的边界误差由 _bbox 重新严格检查。
            and not (
                fmt == "yolo_detection"
                and issue.code == "bbox_out_of_bounds"
            )
        ]

        if errors:
            raise YOLOExportError(
                "；".join(errors)
            )

        return document

    @staticmethod
    def _convert(
        obj,
        fmt,
        target,
        width,
        height,
        mapper,
        category_ids,
    ):

        key = (
            mapper.labelme_label_map.get(
                (obj.label or "").strip().casefold()
            )
            if fmt == "labelme_json"
            else obj.label
        )

        if key not in category_ids:
            raise YOLOExportError(
                f"对象 {obj.shape_index} 的类别 "
                f"{obj.label!r} 没有有效 YOLO 映射。"
            )

        if obj.geometry_type == "polygon":

            points = _polygon(
                obj.points,
                width,
                height,
            )

        elif obj.geometry_type == "bbox":

            if (
                fmt == "labelme_json"
                and len(obj.points) != 2
            ):
                raise YOLOExportError(
                    "Rectangle 必须包含两个对角顶点。"
                )

            points = None

        else:
            raise YOLOExportError(
                f"不支持的标注类型：{obj.shape_type}"
            )

        if target == "yolo_detection":

            x, y, w, h = _bbox(
                obj.bbox_xywh,
                width,
                height,
            )

            cx, nw = _normalized_axis(
                x,
                w,
                width,
            )

            cy, nh = _normalized_axis(
                y,
                h,
                height,
            )

            values = [
                cx,
                cy,
                nw,
                nh,
            ]

        else:

            if points is None:
                raise YOLOExportError(
                    "没有真实 Polygon，不能导出实例分割标注。"
                )

            values = [
                v
                for x, y in points
                for v in (
                    x / width,
                    y / height,
                )
            ]

        class_id = category_ids[key]

        return (
            str(class_id)
            + " "
            + " ".join(
                format(v, ".17g")
                for v in values
            ),
            key,
        )

    def export_dataset(
        self,
        split_manifest_path,
        output_dir,
        target_format="yolo_detection",
        allow_missing_background=False,
    ):
        """
        按原有划分清单导出，不重新划分。

        成功返回：
            metadata/export_report.json 的路径。

        失败时：
            不发布不完整的数据集。
        """

        if (
            not isinstance(target_format, str)
            or target_format not in TARGET_FORMATS
        ):
            raise YOLOExportError(
                "不支持的 YOLO 导出格式。"
            )

        if not isinstance(
            allow_missing_background,
            bool,
        ):
            raise YOLOExportError(
                "allow_missing_background 必须为布尔值。"
            )

        manifest_path = (
            Path(split_manifest_path)
            .expanduser()
            .resolve()
        )

        out = (
            Path(output_dir)
            .expanduser()
            .resolve()
        )

        if (
            manifest_path.name != "split_manifest.json"
            or manifest_path.parent.name != "metadata"
        ):
            raise YOLOExportError(
                "请选择划分目录中的 "
                "metadata/split_manifest.json。"
            )

        root = manifest_path.parent.parent

        if _overlaps(out, root):
            raise YOLOExportError(
                "输出目录不能覆盖、包含或嵌套划分源目录。"
            )

        if (
            out.exists()
            and (
                not out.is_dir()
                or any(out.iterdir())
            )
        ):
            raise YOLOExportError(
                "输出目录必须不存在或为空。"
            )

        try:

            manifest_bytes = (
                manifest_path.read_bytes()
            )

            manifest = json.loads(
                manifest_bytes.decode("utf-8-sig")
            )

        except (
            OSError,
            UnicodeError,
            ValueError,
        ) as error:

            raise YOLOExportError(
                f"无法读取划分清单：{error}"
            ) from error

        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 1
        ):
            raise YOLOExportError(
                "不支持的划分清单版本。"
            )

        fmt = manifest.get(
            "annotation_format"
        )

        items = manifest.get(
            "items"
        )

        mode = manifest.get(
            "mode"
        )

        if (
            not isinstance(fmt, str)
            or fmt not in SOURCE_FORMATS
            or mode not in ("random", "group")
        ):
            raise YOLOExportError(
                "划分清单的标注格式或划分方式无效。"
            )

        if not isinstance(items, list) or not items:
            raise YOLOExportError(
                "划分清单没有可导出的图片。"
            )

        for field in (
            "source_images",
            "source_annotations",
        ):

            value = manifest.get(field)

            if (
                isinstance(value, str)
                and Path(value).is_absolute()
            ):

                if _overlaps(
                    out,
                    Path(value).resolve(),
                ):
                    raise YOLOExportError(
                        "输出目录不能覆盖原始图片或标注目录。"
                    )

        out.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        stage = Path(
            tempfile.mkdtemp(
                prefix=".yolo-export-",
                dir=out.parent,
            )
        )

        report = {
            "schema_version": 1,

            "created_at": (
                datetime.now()
                .astimezone()
                .isoformat()
            ),

            "status": "FAILED",

            "source_format": fmt,

            "target_format": target_format,

            "source_manifest": str(
                manifest_path
            ),

            "allow_missing_background": (
                allow_missing_background
            ),

            "issues": [],

            "warnings": [],

            "items": [],

            "splits": {
                s: {
                    "images": 0,
                    "objects": 0,
                    "backgrounds": 0,
                    "classes": {},
                }
                for s in SPLITS
            },
        }

        digests = {
            manifest_path: hashlib.sha256(
                manifest_bytes
            ).hexdigest()
        }

        try:

            metadata = stage / "metadata"

            metadata.mkdir()

            (
                metadata / "split_manifest.json"
            ).write_bytes(
                manifest_bytes
            )

            config_names = [
                "labels.json",
                "category_library.json",
            ]

            if mode == "group":

                config_names.append(
                    "group_mapping.csv"
                )

            for name in config_names:

                source = (
                    manifest_path.parent / name
                )

                if (
                    source.resolve() != source
                    or not source.is_file()
                ):
                    raise YOLOExportError(
                        f"缺少安全有效的配置快照：{name}"
                    )

                data = source.read_bytes()

                digests[source] = hashlib.sha256(
                    data
                ).hexdigest()

                (
                    metadata / name
                ).write_bytes(data)

            group_map = (
                DatasetSplitter.read_groups(
                    metadata / "group_mapping.csv"
                )
                if mode == "group"
                else {}
            )

            mapper = DatasetExporter(
                metadata / "labels.json",
                metadata / "category_library.json",
            )

            ids = mapper.yolo_id_map

            if (
                not ids
                or sorted(ids) != list(range(len(ids)))
            ):
                raise YOLOExportError(
                    "YOLO ID 必须从 0 开始连续排列。"
                )

            category_ids = {
                key: i
                for i, key in ids.items()
            }

            report["classes"] = ids

            if (
                fmt == "yolo_detection"
                and target_format == "yolo_segmentation"
            ):
                raise YOLOExportError(
                    "YOLO Detection 不含真实轮廓，"
                    "不能转换成实例分割。"
                )

            for s in SPLITS:

                (
                    stage / "images" / s
                ).mkdir(
                    parents=True
                )

                (
                    stage / "labels" / s
                ).mkdir(
                    parents=True
                )

            stems = set()

            hashes = set()

            groups = {}

            ann_folder, ann_ext = (
                SOURCE_FORMATS[fmt]
            )

            for row in items:

                name = (
                    row.get("image", "")
                    if isinstance(row, dict)
                    else ""
                )

                try:

                    if (
                        not isinstance(row, dict)
                        or row.get("split") not in SPLITS
                    ):
                        raise YOLOExportError(
                            "无效的划分清单条目。"
                        )

                    s = row["split"]

                    image = _safe_path(
                        root,
                        name,
                        s,
                        "images",
                        IMAGE_EXTENSIONS,
                    )

                    stem = image.stem.casefold()

                    if stem in stems:
                        raise YOLOExportError(
                            "发现同名图片或重复清单条目。"
                        )

                    stems.add(stem)

                    digest = file_hash(image)

                    if digest != row.get(
                        "source_image_sha256"
                    ):
                        raise YOLOExportError(
                            "图片内容已不同于划分时的 SHA-256。"
                        )

                    if digest in hashes:
                        raise YOLOExportError(
                            "发现完全重复的图片内容。"
                        )

                    hashes.add(digest)

                    digests[image] = digest

                    group = row.get(
                        "group_id"
                    )

                    if mode == "group":

                        if (
                            not isinstance(group, str)
                            or not group.strip()
                        ):
                            raise YOLOExportError(
                                "分组 ID 缺失。"
                            )

                        if (
                            group_map.get(
                                image.name.casefold()
                            ) != group
                        ):
                            raise YOLOExportError(
                                "分组 CSV 与划分清单不一致。"
                            )

                        if groups.setdefault(
                            group,
                            s,
                        ) != s:
                            raise YOLOExportError(
                                "同一实验分组跨越多个子集。"
                            )

                    with Image.open(image) as im:

                        width, height = im.size

                        im.verify()

                    with Image.open(image) as im:

                        im.load()

                    lines = []

                    keys = []

                    ann_name = row.get(
                        "annotation"
                    )

                    ann_hash = None

                    source_count = row.get(
                        "object_count"
                    )

                    if (
                        type(source_count) is not int
                        or source_count < 0
                    ):
                        raise YOLOExportError(
                            "清单标注对象数量无效。"
                        )

                    if "annotation" not in row:
                        raise YOLOExportError(
                            "清单缺少 annotation 字段。"
                        )

                    if ann_name is None:

                        if (
                            not allow_missing_background
                            or source_count != 0
                        ):
                            raise YOLOExportError(
                                "缺少标注；不能自动认定为背景样本。"
                            )

                        report["warnings"].append(
                            f"{name}："
                            "按调用者明确确认的背景样本处理。"
                        )

                    else:

                        ann = _safe_path(
                            root,
                            ann_name,
                            s,
                            ann_folder,
                            {ann_ext},
                        )

                        if ann.stem.casefold() != stem:
                            raise YOLOExportError(
                                "图片和标注文件名不匹配。"
                            )

                        data = ann.read_bytes()

                        ann_hash = hashlib.sha256(
                            data
                        ).hexdigest()

                        if (
                            fmt != "labelme_json"
                            and ann_hash != row.get(
                                "source_annotation_sha256"
                            )
                        ):
                            raise YOLOExportError(
                                "TXT 标注已不同于划分时的 SHA-256。"
                            )

                        digests[ann] = ann_hash

                        doc = self._load_document(
                            data,
                            fmt,
                            image,
                            width,
                            height,
                            mapper,
                        )

                        if doc.object_count != source_count:
                            raise YOLOExportError(
                                "标注对象数量与划分清单不一致。"
                            )

                        for obj in doc.objects:

                            line, key = self._convert(
                                obj,
                                fmt,
                                target_format,
                                width,
                                height,
                                mapper,
                                category_ids,
                            )

                            lines.append(line)

                            keys.append(key)

                    image_rel = (
                        Path("images")
                        / s
                        / image.name
                    )

                    label_rel = (
                        Path("labels")
                        / s
                        / (image.stem + ".txt")
                    )

                    shutil.copy2(
                        image,
                        stage / image_rel,
                    )

                    if (
                        file_hash(stage / image_rel)
                        != digest
                    ):
                        raise YOLOExportError(
                            "复制过程中图片内容发生变化。"
                        )

                    (
                        stage / label_rel
                    ).write_text(
                        "\n".join(lines)
                        + ("\n" if lines else ""),
                        encoding="utf-8",
                    )

                    stats = report["splits"][s]

                    stats["images"] += 1

                    stats["objects"] += len(lines)

                    stats["backgrounds"] += int(
                        not lines
                    )

                    for key in keys:

                        stats["classes"][key] = (
                            stats["classes"].get(
                                key,
                                0,
                            ) + 1
                        )

                    report["items"].append({

                        "image": image_rel.as_posix(),

                        "label": label_rel.as_posix(),

                        "split": s,

                        "group_id": group,

                        "object_count": len(lines),

                        "input_annotation": ann_name,

                        "input_annotation_sha256": ann_hash,

                        "image_sha256": digest,

                        "label_sha256": file_hash(
                            stage / label_rel
                        ),
                    })

                except (
                    OSError,
                    ValueError,
                    TypeError,
                    Image.DecompressionBombError,
                ) as error:

                    report["issues"].append({
                        "image": name,
                        "reason": str(error),
                    })

            if report["issues"]:
                raise YOLOExportError(
                    "存在无效标注或源文件，整次导出已取消。"
                )

            if not report["splits"]["train"]["images"]:
                raise YOLOExportError(
                    "训练集为空。"
                )

            if not report["splits"]["val"]["images"]:

                report["warnings"].append(
                    "验证集为空，训练前需补充有效验证集。"
                )

            if not report["splits"]["train"]["objects"]:

                report["warnings"].append(
                    "训练集没有标注对象，"
                    "不能直接开展常规目标训练。"
                )

            yaml_lines = [

                "train: images/train",

                "val: images/val",

                (
                    "test: images/test"
                    if report["splits"]["test"]["images"]
                    else "test: null"
                ),

                f"nc: {len(ids)}",

                "names:",
            ]

            yaml_lines.extend(
                f"  {i}: "
                f"{json.dumps(ids[i], ensure_ascii=False)}"
                for i in sorted(ids)
            )

            # 不固定 path，使用 data.yaml 所在目录
            # 作为数据集根目录。
            (
                stage / "data.yaml"
            ).write_text(
                "\n".join(yaml_lines) + "\n",
                encoding="utf-8",
            )

            for source, digest in digests.items():

                if file_hash(source) != digest:
                    raise YOLOExportError(
                        f"导出期间源文件改变：{source.name}"
                    )

            report["status"] = "SUCCESS"

            _write_json(
                metadata / "export_report.json",
                report,
            )

            if out.exists():

                out.rmdir()

            stage.rename(out)

        except Exception as error:

            report["status"] = "FAILED"

            report["fatal_error"] = str(error)

            shutil.rmtree(
                stage,
                ignore_errors=True,
            )

            failure_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    newline="\n",
                    prefix="yolo_export_failed_",
                    suffix=".json",
                    dir=out.parent,
                    delete=False,
                ) as f:

                    json.dump(
                        report,
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

                    failure_path = Path(f.name)

            except OSError:

                pass

            message = str(error)

            if failure_path:

                message += (
                    f" 异常报告：{failure_path}"
                )

            raise YOLOExportError(
                message,
                failure_path,
            ) from error

        return (
            out
            / "metadata"
            / "export_report.json"
        )