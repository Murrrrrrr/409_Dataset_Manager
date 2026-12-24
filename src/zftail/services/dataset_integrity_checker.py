"""只读验证 ZFTail Studio 已导出的 YOLO / COCO 训练数据集。"""

import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath

from PIL import Image

from zftail.services.dataset_exporter import DatasetExporter
from zftail.services.dataset_splitter import DatasetSplitter, file_hash


SPLITS = ("train", "val", "test")
FORMATS = ("yolo_detection", "yolo_segmentation", "coco")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CHECK_ERRORS = (
    OSError, ValueError, TypeError, KeyError, OverflowError,
    RuntimeError, Image.DecompressionBombError,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive_id(value):
    return type(value) is int and value > 0


def numbers(values, length=None):
    require(isinstance(values, list), "坐标必须为数组。")
    require(length is None or len(values) == length, "坐标数量错误。")
    require(all(type(v) in (int, float) and math.isfinite(v)
                for v in values), "坐标含非有限数值或非数字。")
    return values


def bbox_area(box, width, height):
    x, y, w, h = numbers(box, 4)
    eps = max(width, height) * 1e-12
    require(w > 0 and h > 0, "Bounding Box 宽高必须大于零。")
    require(x >= -eps and y >= -eps and x + w <= width + eps
            and y + h <= height + eps, "Bounding Box 越界。")
    return w * h


def polygon_geometry(coords, width, height):
    numbers(coords)
    require(len(coords) >= 6 and len(coords) % 2 == 0,
            "Polygon 至少需要三个坐标对。")
    points = list(zip(coords[::2], coords[1::2]))
    require(len(set(points)) == len(points), "Polygon 顶点重复。")
    require(all(0 <= x <= width and 0 <= y <= height
                for x, y in points), "Polygon 越界。")
    edges = list(zip(points, points[1:] + points[:1]))

    def cross(a, b, c):
        return ((b[0] - a[0]) * (c[1] - a[1])
                - (b[1] - a[1]) * (c[0] - a[0]))

    # 检查非相邻边的交叉或接触，以及相邻边折返重叠。
    for i, (a, b) in enumerate(edges):
        c = edges[(i + 1) % len(edges)][1]
        if cross(a, b, c) == 0:
            dot = ((a[0] - b[0]) * (c[0] - b[0])
                   + (a[1] - b[1]) * (c[1] - b[1]))
            require(dot <= 0, "Polygon 相邻边折返重叠。")
        for j in range(i + 2, len(edges)):
            if i == 0 and j == len(edges) - 1:
                continue
            c, d = edges[j]
            if (max(a[0], b[0]) < min(c[0], d[0])
                    or max(c[0], d[0]) < min(a[0], b[0])
                    or max(a[1], b[1]) < min(c[1], d[1])
                    or max(c[1], d[1]) < min(a[1], b[1])):
                continue
            require(not (cross(a, b, c) * cross(a, b, d) <= 0
                         and cross(c, d, a) * cross(c, d, b) <= 0),
                    "Polygon 存在自相交。")

    area = abs(sum(a[0] * b[1] - b[0] * a[1]
                   for a, b in edges)) / 2
    require(math.isfinite(area) and area > 0, "Polygon 面积无效。")
    xs, ys = zip(*points)
    box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    return box, area


class DatasetIntegrityChecker:
    """返回结构化检查结果，不修改数据集，不依赖原始数据目录。"""

    def validate_dataset(self, dataset_dir, task=None):
        """
        task: None（自动判断）、detection 或 segmentation。
        返回 JSON 可序列化字典：PASS / WARNING / FAIL。
        """
        root = Path(dataset_dir).expanduser().resolve()
        result = {
            "schema_version": 1,
            "checked_at": datetime.now().astimezone().isoformat(),
            "dataset_dir": str(root),
            "format": None,
            "task": task,
            "status": "FAIL",
            "structurally_ready": False,
            "framework_checked": False,
            "group_checked": False,
            "issues": [],
            "splits": {
                s: {"images": 0, "objects": 0, "backgrounds": 0,
                    "classes": {}} for s in SPLITS
            },
        }
        state = _Validation(root, result)
        try:
            state.run(task)
        except CHECK_ERRORS as error:
            state.issue("ERROR", "INVALID_DATASET", str(error))

        issues = result["issues"]
        result["error_count"] = sum(x["level"] == "ERROR" for x in issues)
        result["warning_count"] = sum(x["level"] == "WARNING" for x in issues)
        result["status"] = (
            "FAIL" if result["error_count"] else
            "WARNING" if result["warning_count"] else "PASS"
        )
        stats = result["splits"]
        result["structurally_ready"] = (
            result["error_count"] == 0
            and all(stats[s]["images"] > 0 and stats[s]["objects"] > 0
                    for s in ("train", "val"))
        )
        return result

    @staticmethod
    def save_report(result, output_path):
        """显式保存报告；仅允许新建 JSON，不覆盖已有文件。"""
        path = Path(output_path).expanduser()
        require(path.suffix.lower() == ".json", "报告必须使用 .json 扩展名。")
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        with path.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
        return path


class _Validation:

    def __init__(self, root, result):
        self.root = root
        self.result = result
        self.expected = {}
        self.report_rows = {}
        self.digests = {}
        self.hashes = {}
        self.image_ids = set()
        self.annotation_ids = set()

    def issue(self, level, code, message, file="", split=""):
        self.result["issues"].append({
            "level": level, "code": code, "message": message,
            "file": str(file), "split": split,
        })

    def path(self, relative, directory=False):
        require(isinstance(relative, str) and relative
                and "\\" not in relative and ":" not in relative,
                "无效的相对路径。")
        p = PurePosixPath(relative)
        require(not p.is_absolute() and p.parts
                and ".." not in p.parts and p.as_posix() == relative,
                f"不安全的路径：{relative}")
        full = self.root.joinpath(*p.parts)
        require(full.resolve() == full, f"禁止符号链接：{relative}")
        require(full.is_dir() if directory else full.is_file(),
                f"缺少文件或目录：{relative}")
        return full

    def read(self, relative):
        path = self.path(relative)
        digest = file_hash(path)
        text = path.read_text(encoding="utf-8-sig")
        self.digests[path] = digest
        return text

    def read_json(self, relative):
        def invalid_constant(value):
            raise ValueError(f"JSON 包含非法常量：{value}")
        data = json.loads(self.read(relative), parse_constant=invalid_constant)
        require(isinstance(data, dict), f"JSON 根节点错误：{relative}")
        return data

    def remember(self, relative):
        path = self.path(relative)
        self.digests[path] = file_hash(path)
        return path

    def image_rel(self, split, name):
        return (f"{split}/images/{name}" if self.fmt == "coco"
                else f"images/{split}/{name}")

    def label_rel(self, split, name):
        return f"labels/{split}/{Path(name).stem}.txt"

    def run(self, task):
        report = self.read_json("metadata/export_report.json")
        manifest = self.read_json("metadata/split_manifest.json")
        require(report.get("schema_version") == manifest.get("schema_version") == 1
                and report.get("status") == "SUCCESS" and not report.get("issues"),
                "导出报告或划分清单不合法。")
        self.fmt = report.get("target_format")
        source = manifest.get("annotation_format")
        require(self.fmt in FORMATS and source in (
            "labelme_json", "yolo_detection", "yolo_segmentation"
        ) and report.get("source_format") == source, "标注格式不一致。")
        self.result["format"] = self.fmt
        default_task = ("detection" if self.fmt == "yolo_detection"
                        or (self.fmt == "coco" and source == "yolo_detection")
                        else "segmentation")
        self.task = default_task if task is None else task
        require(self.task in ("detection", "segmentation"), "不支持的训练任务。")
        require(self.fmt == "coco" or self.task == default_task,
                "YOLO 标注类型与目标训练任务不一致。")
        require(not (source == "yolo_detection" and self.task == "segmentation"),
                "仅有检测框，不能验证为实例分割数据集。")
        self.result["task"] = self.task

        mapper = DatasetExporter(
            self.remember("metadata/labels.json"),
            self.remember("metadata/category_library.json"),
        )
        self.categories = mapper.categories
        self.classes = ({c["id"]: c["name"] for c in mapper.categories}
                        if self.fmt == "coco" else mapper.yolo_id_map)
        require(bool(self.classes), "没有有效类别。")
        if self.fmt == "coco":
            require(report.get("categories") == self.categories,
                    "COCO 导出类别与类别快照不一致。")
        else:
            require(sorted(self.classes) == list(range(len(self.classes))),
                    "YOLO ID 不连续。")
            require(report.get("classes") == {
                str(i): n for i, n in self.classes.items()
            }, "YOLO 导出类别与类别快照不一致。")

        self.load_manifest(manifest, report)
        if self.fmt != "coco":
            self.check_yaml()
        else:
            actual = self.inventory("annotations", {".json"})
            expected = {f"annotations/instances_{s}.json" for s in SPLITS}
            for rel in sorted(actual ^ expected):
                self.issue("ERROR", "COCO_INVENTORY",
                           "COCO 标注文件缺失或多余。", rel)

        for split in SPLITS:
            rows = {k: v for k, v in self.expected.items() if v["split"] == split}
            try:
                self.check_split(split, rows, report["splits"][split])
            except CHECK_ERRORS as error:
                self.issue("ERROR", "INVALID_SPLIT", str(error), split=split)

        self.check_distribution()
        for path, digest in self.digests.items():
            try:
                require(path.resolve() == path and file_hash(path) == digest,
                        "验证期间文件内容发生变化。")
            except CHECK_ERRORS as error:
                self.issue("ERROR", "FILE_CHANGED", str(error), path)

    def load_manifest(self, manifest, report):
        mode = manifest.get("mode")
        require(mode in ("random", "group"), "划分模式无效。")
        groups = (DatasetSplitter.read_groups(
            self.remember("metadata/group_mapping.csv")
        ) if mode == "group" else {})
        assigned, stems, hashes = {}, set(), set()
        items = manifest["items"]
        require(isinstance(items, list) and items, "划分清单为空。")

        for row in items:
            split = row["split"]
            rel = row["image"]
            require(split in SPLITS and isinstance(rel, str), "清单条目无效。")
            name = PurePosixPath(rel).name
            require(rel == f"{split}/images/{name}"
                    and "\\" not in name and ":" not in name
                    and Path(name).suffix.lower() in IMAGE_EXTENSIONS,
                    "划分清单图片路径无效。")
            stem = Path(name).stem.casefold()
            digest = row["source_image_sha256"]
            require(isinstance(digest, str) and len(digest) == 64
                    and all(c in "0123456789abcdef" for c in digest),
                    "清单图片 SHA-256 无效。")
            require(stem not in stems and digest not in hashes,
                    "划分清单存在同名或完全重复图片。")
            stems.add(stem)
            hashes.add(digest)

            group = row["group_id"]
            if mode == "group":
                require(isinstance(group, str) and group.strip()
                        and groups.get(name.casefold()) == group,
                        f"{name} 的分组与 CSV 不一致。")
                require(assigned.setdefault(group, split) == split,
                        f"实验分组 {group} 跨越多个子集。")
            count = row["object_count"]
            require(type(count) is int and count >= 0, "清单对象数量无效。")
            if row["annotation"] is None:
                require(count == 0 and report.get("allow_missing_background") is True,
                        f"{name} 缺少标注且未明确确认为负样本。")
                self.issue("WARNING", "CONFIRMED_BACKGROUND",
                           "缺失标注经显式确认作为负样本。", name, split)
            else:
                folder, ext = (("annotations", ".json")
                               if manifest["annotation_format"] == "labelme_json"
                               else ("labels", ".txt"))
                ann = row["annotation"]
                require(isinstance(ann, str)
                        and ann == f"{split}/{folder}/{PurePosixPath(ann).name}"
                        and "\\" not in ann and ":" not in ann
                        and PurePosixPath(ann).suffix.lower() == ext
                        and PurePosixPath(ann).stem.casefold() == stem,
                        f"{name} 的原始标注清单路径不合法。")
            self.expected[self.image_rel(split, name)] = row

        require(isinstance(report["items"], list), "导出条目格式无效。")
        for row in report["items"]:
            rel = row["image"]
            require(rel in self.expected and rel not in self.report_rows,
                    "导出报告有额外或重复条目。")
            expected = self.expected[rel]
            require(all(row[field] == expected[field] for field in (
                "split", "group_id", "object_count"
            )) and row["image_sha256"] == expected["source_image_sha256"]
                and row["input_annotation"] == expected["annotation"],
                f"导出报告与划分清单不一致：{rel}")
            if expected["annotation"] is None:
                require(row["input_annotation_sha256"] is None,
                        "负样本报告的源标注哈希不一致。")
            elif manifest["annotation_format"] != "labelme_json":
                require(row["input_annotation_sha256"]
                        == expected["source_annotation_sha256"],
                        f"源 TXT 哈希与划分清单不一致：{rel}")
            self.report_rows[rel] = row
        require(self.expected.keys() == self.report_rows.keys(),
                "导出报告缺少划分条目。")

        for split in SPLITS:
            n = sum(r["split"] == split for r in self.expected.values())
            require(manifest["splits"][split]["images"] == n,
                    f"{split} 的划分清单统计不一致。")
        self.result["group_checked"] = mode == "group"
        if mode == "random":
            self.issue("WARNING", "GROUP_NOT_VERIFIED",
                       "随机划分未验证同一鱼体或实验批次的数据泄漏。")

    def check_yaml(self):
        # 仅验证本软件生成的固定 YAML 语法，避免增加 YAML 依赖。
        has_test = any(r["split"] == "test" for r in self.expected.values())
        lines = [
            "train: images/train", "val: images/val",
            "test: images/test" if has_test else "test: null",
            f"nc: {len(self.classes)}", "names:",
        ]
        lines += [f"  {i}: {json.dumps(self.classes[i], ensure_ascii=False)}"
                  for i in sorted(self.classes)]
        require(self.read("data.yaml").splitlines() == lines,
                "data.yaml 的路径、类别或生成格式与预期不一致。")

    def inventory(self, folder, extensions):
        directory = self.path(folder, directory=True)
        paths = set()
        for p in directory.iterdir():
            require(not p.is_symlink() and not p.is_dir(),
                    f"发现链接或非预期子目录：{p.name}")
            if p.suffix.lower() in extensions:
                paths.add(f"{folder}/{p.name}")
        return paths

    def check_split(self, split, rows, exported):
        image_folder = (f"{split}/images" if self.fmt == "coco"
                        else f"images/{split}")
        actual = self.inventory(image_folder, IMAGE_EXTENSIONS)
        for rel in sorted(actual ^ rows.keys()):
            self.issue("ERROR", "IMAGE_INVENTORY",
                       "图片缺失或未列入划分清单。", rel, split)

        sizes = {}
        for rel in sorted(actual & rows.keys()):
            try:
                path = self.remember(rel)
                digest = self.digests[path]
                require(digest == rows[rel]["source_image_sha256"],
                        "图片 SHA-256 与划分清单不一致。")
                require(digest not in self.hashes,
                        f"重复图片：{self.hashes.get(digest)}")
                self.hashes[digest] = rel
                with Image.open(path) as im:
                    require(im.format == ("PNG" if path.suffix.lower() == ".png"
                                          else "JPEG"), "图片真实格式与扩展名不符。")
                    size = im.size
                    im.verify()
                with Image.open(path) as im:
                    im.load()
                sizes[rel] = size
            except CHECK_ERRORS as error:
                self.issue("ERROR", "INVALID_IMAGE", str(error), rel, split)

        stats = self.result["splits"][split]
        stats["images"] = len(actual)
        counts = Counter()
        class_counts = Counter()
        if self.fmt == "coco":
            self.check_coco(split, sizes, exported, counts, class_counts)
        else:
            self.check_yolo(split, rows, counts, class_counts)

        for rel, row in rows.items():
            if counts[rel] != row["object_count"]:
                self.issue("ERROR", "OBJECT_COUNT",
                           "实际有效对象数量与划分清单不一致。", rel, split)
        stats["objects"] = sum(counts.values())
        stats["backgrounds"] = sum(counts[rel] == 0 for rel in rows)
        stats["classes"] = dict(sorted(class_counts.items()))
        require(all(stats[k] == exported[k] for k in (
            "images", "objects", "backgrounds", "classes"
        )), "实际统计与导出报告不一致。")

    def check_yolo(self, split, rows, counts, class_counts):
        expected = {self.label_rel(split, Path(rel).name): rel for rel in rows}
        actual = self.inventory(f"labels/{split}", {".txt"})
        for label in sorted(actual ^ expected.keys()):
            self.issue("ERROR", "LABEL_INVENTORY",
                       "标注缺失或存在孤立标注。", label, split)
        for label in sorted(actual & expected.keys()):
            rel = expected[label]
            try:
                text = self.read(label)
                row = self.report_rows[rel]
                if (row["label"] != label or row["label_sha256"]
                        != self.digests[self.path(label)]):
                    self.issue("ERROR", "LABEL_HASH",
                               "YOLO 标签 SHA-256 或路径与导出报告不一致。",
                               label, split)
            except CHECK_ERRORS as error:
                self.issue("ERROR", "INVALID_LABEL", str(error), label, split)
                continue
            for line_no, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    fields = line.split()
                    cid = int(fields[0])
                    require(fields[0] == str(cid) and cid in self.classes,
                            "YOLO 类别 ID 非法。")
                    values = [float(x) for x in fields[1:]]
                    require(all(math.isfinite(v) and 0 <= v <= 1 for v in values),
                            "YOLO 归一化坐标不在 [0, 1] 内。")
                    if self.task == "detection":
                        cx, cy, w, h = numbers(values, 4)
                        bbox_area([cx - w / 2, cy - h / 2, w, h], 1, 1)
                    else:
                        polygon_geometry(values, 1, 1)
                    counts[rel] += 1
                    class_counts[self.classes[cid]] += 1
                except CHECK_ERRORS as error:
                    self.issue("ERROR", "YOLO_GEOMETRY",
                               f"第 {line_no} 行：{error}", label, split)

    def check_coco(self, split, sizes, exported, counts, class_counts):
        rel = f"annotations/instances_{split}.json"
        data = self.read_json(rel)
        if (exported["annotation_file"] != rel or exported["annotation_sha256"]
                != self.digests[self.path(rel)]):
            self.issue("ERROR", "COCO_HASH",
                       "COCO JSON 哈希或路径不一致。", rel, split)
        require(data["categories"] == self.categories, "COCO 类别映射不一致。")
        require(isinstance(data["images"], list)
                and isinstance(data["annotations"], list), "COCO 结构非法。")
        images = {}
        names = set()
        for im in data["images"]:
            try:
                iid, name = im["id"], im["file_name"]
                require(positive_id(iid) and iid not in self.image_ids,
                        "COCO image_id 非法或重复。")
                self.image_ids.add(iid)
                require(name in sizes and name not in names,
                        "COCO 图片路径无效或重复。")
                require(self.report_rows[name]["image_id"] == iid,
                        "COCO image_id 与导出报告不一致。")
                w, h = im["width"], im["height"]
                require(positive_id(w) and positive_id(h)
                        and (w, h) == sizes[name], "COCO 图片尺寸不一致。")
                images[iid] = (name, w, h)
                names.add(name)
            except CHECK_ERRORS as error:
                self.issue("ERROR", "COCO_IMAGE", str(error), rel, split)
        require(names == sizes.keys(), "COCO 图片记录与实际图片不匹配。")

        for ann in data["annotations"]:
            try:
                aid, iid, cid = ann["id"], ann["image_id"], ann["category_id"]
                require(positive_id(aid) and aid not in self.annotation_ids,
                        "COCO annotation_id 非法或重复。")
                self.annotation_ids.add(aid)
                require(positive_id(iid) and iid in images
                        and positive_id(cid) and cid in self.classes,
                        "COCO 图片或类别引用非法。")
                name, w, h = images[iid]
                require(type(ann["iscrowd"]) is int and ann["iscrowd"] == 0,
                        "不支持 crowd / RLE 标注。")
                box = ann["bbox"]
                area = bbox_area(box, w, h)
                seg = ann["segmentation"]
                if seg == []:
                    require(self.task == "detection",
                            "实例分割对象缺少 Polygon。")
                else:
                    require(isinstance(seg, list) and len(seg) == 1,
                            "不符合本软件的单轮廓 COCO 格式。")
                    wanted_box, area = polygon_geometry(seg[0], w, h)
                    require(all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8)
                                for a, b in zip(box, wanted_box)),
                            "Polygon 与 Bounding Box 不一致。")
                actual_area = ann["area"]
                numbers([actual_area], 1)
                require(actual_area > 0 and math.isclose(
                    actual_area, area, rel_tol=1e-9, abs_tol=1e-8
                ), "COCO area 与几何面积不一致。")
                counts[name] += 1
                class_counts[self.classes[cid]] += 1
            except CHECK_ERRORS as error:
                self.issue("ERROR", "COCO_ANNOTATION", str(error), rel, split)

    def check_distribution(self):
        for split, stats in self.result["splits"].items():
            if not stats["images"]:
                self.issue("ERROR" if split == "train" else "WARNING",
                           "EMPTY_SPLIT", "子集没有图片。", split=split)
            elif not stats["objects"]:
                self.issue("ERROR" if split == "train" else "WARNING",
                           "NO_OBJECTS", "子集没有有效标注对象。", split=split)
            if stats["images"]:
                missing = sorted(set(self.classes.values()) - stats["classes"].keys())
                if missing:
                    self.issue("WARNING", "MISSING_CLASSES",
                               "子集缺少类别：" + "、".join(missing), split=split)