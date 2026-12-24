"""按已有划分清单导出 COCO Train / Val / Test 数据集。"""

import hashlib
import json
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath

from zftail.services.dataset_exporter import DatasetExporter
from zftail.services.dataset_splitter import DatasetSplitter, file_hash


SPLITS = ("train", "val", "test")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

SOURCE_FORMATS = {
    "labelme_json": ("annotations", ".json"),
    "yolo_detection": ("labels", ".txt"),
    "yolo_segmentation": ("labels", ".txt"),
}


class COCOSplitExportError(ValueError):
    """划分导出失败。report_path 为异常报告路径（若已生成）。"""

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


def _overlaps(a, b):

    return (
        a.is_relative_to(b)
        or b.is_relative_to(a)
    )


def _safe_path(
    root,
    value,
    split,
    folder,
    extensions,
):
    """检查清单相对路径，防止访问划分目录之外的文件。"""

    if (
        not isinstance(value, str)
        or "\\" in value
        or ":" in value
    ):
        raise COCOSplitExportError(
            "清单文件路径无效。"
        )

    p = PurePosixPath(value)

    if (
        p.is_absolute()
        or len(p.parts) != 3
        or p.parts[:2] != (split, folder)
        or p.name in (".", "..")
        or p.suffix.lower() not in extensions
    ):
        raise COCOSplitExportError(
            f"清单路径不符合划分结构：{value}"
        )

    path = root.joinpath(*p.parts)

    if (
        path.resolve() != path
        or not path.is_file()
    ):
        raise COCOSplitExportError(
            f"源文件不存在或路径无效：{value}"
        )

    return path


def _empty_coco(categories):
    """比例为零的子集也生成合法的空 COCO JSON。"""

    return {

        "info": {
            "description": "ZFTail Studio COCO Dataset",
            "version": "1.0",
            "year": None,
            "contributor": "ZFTail Studio",
        },

        "licenses": [],

        "images": [],

        "annotations": [],

        "categories": categories,
    }


class COCOSplitExporter:
    """使用原有 DatasetExporter 转换各子集，不重新划分。"""

    def export_dataset(
        self,
        split_manifest_path,
        output_dir,
        allow_missing_background=False,
    ):
        """
        成功返回 metadata/export_report.json 的路径。

        导出时严格保持图片及标注对象数量；
        发现异常则整次回滚，不发布残缺数据集。
        """

        if not isinstance(
            allow_missing_background,
            bool,
        ):
            raise COCOSplitExportError(
                "allow_missing_background 必须是布尔值。"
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
            raise COCOSplitExportError(
                "请选择划分目录中的 "
                "metadata/split_manifest.json。"
            )

        root = manifest_path.parent.parent

        if _overlaps(out, root):
            raise COCOSplitExportError(
                "输出目录不能覆盖、包含或嵌套划分源目录。"
            )

        if (
            out.exists()
            and (
                not out.is_dir()
                or any(out.iterdir())
            )
        ):
            raise COCOSplitExportError(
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

            raise COCOSplitExportError(
                f"无法读取划分清单：{error}"
            ) from error

        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 1
        ):
            raise COCOSplitExportError(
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
            raise COCOSplitExportError(
                "划分清单格式或划分方式无效。"
            )

        if not isinstance(items, list) or not items:
            raise COCOSplitExportError(
                "划分清单中没有图片。"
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
                    raise COCOSplitExportError(
                        "不能覆盖原始图片或标注目录。"
                    )

        out.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        stage = Path(
            tempfile.mkdtemp(
                prefix=".coco-split-",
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

            "target_format": "coco",

            "source_manifest": str(
                manifest_path
            ),

            "allow_missing_background": (
                allow_missing_background
            ),

            "issues": [],

            "warnings": [],

            "items": [],

            "splits": {},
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
                    raise COCOSplitExportError(
                        f"缺少配置快照：{name}"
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

            exporter = DatasetExporter(
                metadata / "labels.json",
                metadata / "category_library.json",
            )

            categories = exporter.categories

            category_keys = {
                row["id"]: row["name"]
                for row in categories
            }

            work = stage / ".work"

            work.mkdir()

            (
                stage / "annotations"
            ).mkdir()

            for s in SPLITS:

                (
                    stage / s / "images"
                ).mkdir(
                    parents=True
                )

                (
                    work / s / "labels"
                ).mkdir(
                    parents=True
                )

            prepared = {
                s: {}
                for s in SPLITS
            }

            stems = set()

            hashes = set()

            groups = {}

            ann_folder, ann_ext = (
                SOURCE_FORMATS[fmt]
            )

            # 只复制清单列出的图片和标注，
            # 不额外扫描源目录。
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
                        raise COCOSplitExportError(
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

                        raise COCOSplitExportError(
                            "发现同名图片或重复清单条目。"
                        )

                    stems.add(stem)

                    digest = file_hash(image)

                    if digest != row.get(
                        "source_image_sha256"
                    ):
                        raise COCOSplitExportError(
                            "图片内容不同于划分时的 SHA-256。"
                        )

                    if digest in hashes:
                        raise COCOSplitExportError(
                            "发现完全重复的图片。"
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
                            raise COCOSplitExportError(
                                "分组 ID 缺失。"
                            )

                        if (
                            group_map.get(
                                image.name.casefold()
                            ) != group
                        ):
                            raise COCOSplitExportError(
                                "分组 CSV 与清单不一致。"
                            )

                        if groups.setdefault(
                            group,
                            s,
                        ) != s:
                            raise COCOSplitExportError(
                                "同一实验分组跨越多个子集。"
                            )

                    count = row.get(
                        "object_count"
                    )

                    if (
                        type(count) is not int
                        or count < 0
                    ):
                        raise COCOSplitExportError(
                            "清单标注对象数量无效。"
                        )

                    if "annotation" not in row:
                        raise COCOSplitExportError(
                            "清单缺少 annotation 字段。"
                        )

                    ann_name = row["annotation"]

                    ann_hash = None

                    if ann_name is None:

                        if (
                            not allow_missing_background
                            or count != 0
                        ):
                            raise COCOSplitExportError(
                                "缺少标注；"
                                "不能自动认定为背景样本。"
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
                            raise COCOSplitExportError(
                                "图片与标注文件名不一致。"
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
                            raise COCOSplitExportError(
                                "TXT 标注内容不同于"
                                "划分时的 SHA-256。"
                            )

                        digests[ann] = ann_hash

                        # 原 COCO 解析器使用 UTF-8；
                        # 只移除临时 TXT 副本的 UTF-8 BOM。
                        if (
                            fmt != "labelme_json"
                            and data.startswith(
                                b"\xef\xbb\xbf"
                            )
                        ):

                            data = data[3:]

                        dest = (
                            work
                            / s
                            / "labels"
                            / (image.stem + ann_ext)
                        )

                        dest.write_bytes(data)

                    image_rel = (
                        Path(s)
                        / "images"
                        / image.name
                    )

                    shutil.copy2(
                        image,
                        stage / image_rel,
                    )

                    if (
                        file_hash(stage / image_rel)
                        != digest
                    ):
                        raise COCOSplitExportError(
                            "图片在复制过程中发生变化。"
                        )

                    prepared[s][image.name] = {

                        "image": image_rel.as_posix(),

                        "split": s,

                        "group_id": group,

                        "object_count": count,

                        "image_sha256": digest,

                        "input_annotation": ann_name,

                        "input_annotation_sha256": ann_hash,
                    }

                except (
                    OSError,
                    ValueError,
                    TypeError,
                ) as error:

                    report["issues"].append({
                        "image": name,
                        "reason": str(error),
                    })

            if report["issues"]:
                raise COCOSplitExportError(
                    "源文件或清单异常，已取消导出。"
                )

            if not prepared["train"]:
                raise COCOSplitExportError(
                    "训练集为空。"
                )

            # COCO 文件内部和不同子集之间的
            # image / annotation ID 均保持唯一。
            # 类别 ID 使用原有配置，不重新编号。
            next_image_id = 1

            next_annotation_id = 1

            for s in SPLITS:

                expected = prepared[s]

                if expected:

                    result = exporter.export_dataset(
                        image_folder=stage / s / "images",

                        annotation_folder=work / s / "labels",

                        output_dir=work / s / "coco",

                        annotation_format=fmt,

                        include_unannotated=(
                            allow_missing_background
                        ),

                        copy_images=False,
                    )

                    for issue in result["issues"]:

                        report["issues"].append({
                            "split": s,
                            **issue,
                        })

                    # 原导出器允许跳过异常对象；
                    # 训练导出不接受对象丢失。
                    if (
                        result["skipped_images"]
                        or result["skipped_annotations"]
                        or result["invalid_annotations"]
                        or result["orphan_annotation_files"]
                        or any(
                            issue["level"] == "ERROR"
                            for issue in result["issues"]
                        )
                    ):
                        raise COCOSplitExportError(
                            f"{s} 子集存在异常或被跳过的对象，"
                            "整次导出取消。"
                        )

                    data = json.loads(
                        Path(
                            result["json_path"]
                        ).read_text(
                            encoding="utf-8"
                        )
                    )

                else:

                    data = _empty_coco(
                        categories
                    )

                if (
                    data["categories"] != categories
                    or len(data["images"]) != len(expected)
                    or {
                        im["file_name"]
                        for im in data["images"]
                    } != set(expected)
                ):
                    raise COCOSplitExportError(
                        f"{s} 子集的图片或类别不匹配。"
                    )

                old_ids = [
                    im["id"]
                    for im in data["images"]
                ]

                old_ann_ids = [
                    ann["id"]
                    for ann in data["annotations"]
                ]

                if (
                    len(set(old_ids)) != len(old_ids)
                    or len(set(old_ann_ids)) != len(old_ann_ids)
                ):
                    raise COCOSplitExportError(
                        f"{s} 子集 COCO ID 重复。"
                    )

                counts = Counter(
                    ann["image_id"]
                    for ann in data["annotations"]
                )

                id_map = {}

                class_counts = Counter()

                for im in data["images"]:

                    name = im["file_name"]

                    old_id = im["id"]

                    item = expected[name]

                    if (
                        counts[old_id]
                        != item["object_count"]
                    ):
                        raise COCOSplitExportError(
                            f"{name} 实际导出对象数量"
                            "与划分清单不一致。"
                        )

                    dest = (
                        stage / item["image"]
                    )

                    if (
                        not dest.is_file()
                        or file_hash(dest) != item["image_sha256"]
                    ):
                        raise COCOSplitExportError(
                            f"{name} 输出图片校验失败。"
                        )

                    id_map[old_id] = next_image_id

                    im["id"] = next_image_id

                    im["file_name"] = item["image"]

                    report["items"].append({

                        **item,

                        "image_id": next_image_id,
                    })

                    next_image_id += 1

                for ann in data["annotations"]:

                    if (
                        ann["image_id"] not in id_map
                        or ann["category_id"] not in category_keys
                    ):
                        raise COCOSplitExportError(
                            f"{s} 子集存在无效图片或类别引用。"
                        )

                    ann["image_id"] = id_map[
                        ann["image_id"]
                    ]

                    ann["id"] = next_annotation_id

                    next_annotation_id += 1

                    class_counts[
                        category_keys[
                            ann["category_id"]
                        ]
                    ] += 1

                json_rel = (
                    Path("annotations")
                    / f"instances_{s}.json"
                )

                _write_json(
                    stage / json_rel,
                    data,
                )

                report["splits"][s] = {

                    "images": len(
                        data["images"]
                    ),

                    "objects": len(
                        data["annotations"]
                    ),

                    "backgrounds": sum(
                        item["object_count"] == 0
                        for item in expected.values()
                    ),

                    "classes": dict(
                        class_counts
                    ),

                    "annotation_file": (
                        json_rel.as_posix()
                    ),

                    "annotation_sha256": file_hash(
                        stage / json_rel
                    ),
                }

            if not report["splits"]["val"]["images"]:

                report["warnings"].append(
                    "验证集为空，训练前需补充验证集。"
                )

            if not report["splits"]["train"]["objects"]:

                report["warnings"].append(
                    "训练集没有标注对象。"
                )

            if fmt == "yolo_detection":

                report["warnings"].append(
                    "输入为 YOLO Detection，"
                    "输出 COCO 仅有检测框，无真实分割轮廓。"
                )

            shutil.rmtree(work)

            for source, digest in digests.items():

                if file_hash(source) != digest:
                    raise COCOSplitExportError(
                        f"导出期间源文件发生变化：{source.name}"
                    )

            report["categories"] = categories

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
                    prefix="coco_split_failed_",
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

            raise COCOSplitExportError(
                message,
                failure_path,
            ) from error

        return (
            out
            / "metadata"
            / "export_report.json"
        )