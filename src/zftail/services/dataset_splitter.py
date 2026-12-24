"""数据集划分：保留原标注格式，预览后复制到独立目录。"""
import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image
from zftail.core.labelme_json import load_labelme_json
from zftail.services.review_record_service import ReviewRecordError, ReviewRecordService

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
FORMATS = {
    "labelme_json": ".json",
    "yolo_detection": ".txt",
    "yolo_segmentation": ".txt",
}
SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = {"train": 70, "val": 20, "test": 10}


class DatasetSplitError(ValueError):
    pass


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scan(folder, extensions):
    folder = Path(folder)

    if not folder.is_dir():
        raise DatasetSplitError(f"文件夹不存在：{folder}")

    return sorted(
        (
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ),
        key=lambda p: (p.name.casefold(), p.name),
    )


def inventory(paths):
    """记录文件名、大小、修改时间，检测新增、删除及常规修改。"""

    result = {}

    for path in paths:
        stat = path.stat()
        result[path.name] = (
            stat.st_size,
            stat.st_mtime_ns,
        )

    return result


def check_inventory(plan):
    try:
        current = (
            inventory(
                scan(plan.image_folder, IMAGE_EXTENSIONS)
            ),
            inventory(
                scan(
                    plan.annotation_folder,
                    {FORMATS[plan.annotation_format]},
                )
            ),
        )

    except (OSError, DatasetSplitError) as error:
        raise DatasetSplitError(
            "无法确认源目录状态，请重新预览。"
        ) from error

    if current != plan.source_inventory:
        raise DatasetSplitError(
            "图片或标注目录已发生变化，请重新预览。"
        )


def index_by_stem(paths):
    index = defaultdict(list)

    for path in paths:
        index[path.stem.casefold()].append(path)

    return index


def validate_ratios(ratios):
    if set(ratios) != set(SPLITS):
        raise DatasetSplitError(
            "必须设置 train、val、test 的比例。"
        )

    if any(
        not isinstance(v, (int, float))
        or isinstance(v, bool)
        or not math.isfinite(v)
        or not 0 <= v <= 100
        for v in ratios.values()
    ):
        raise DatasetSplitError(
            "比例必须在 0–100 之间。"
        )

    if not math.isclose(
        sum(ratios.values()),
        100,
        abs_tol=1e-6,
    ):
        raise DatasetSplitError(
            "三个比例之和必须等于 100%。"
        )

    if ratios["train"] <= 0:
        raise DatasetSplitError(
            "训练集比例必须大于 0。"
        )


@dataclass(frozen=True)
class SplitItem:
    image: Path
    annotation: Path | None
    image_sha256: str
    annotation_sha256: str | None
    review_status: str
    group_id: str
    object_count: int
    split: str


@dataclass
class SplitPlan:
    image_folder: Path
    annotation_folder: Path
    annotation_format: str
    mode: str
    ratios: dict
    seed: int
    review_filter: str
    include_missing: bool
    items: list[SplitItem]
    issues: list[dict]
    source_count: int
    snapshots: dict
    review_snapshot: tuple[Path, str | None]
    source_inventory: tuple[dict, dict]

    def preview(self):
        rows = {}

        for name in SPLITS:

            subset = [
                x for x in self.items
                if x.split == name
            ]

            rows[name] = {
                "target": self.ratios[name],

                "actual": (
                    len(subset) / len(self.items) * 100
                    if self.items else 0.0
                ),

                "images": len(subset),

                "annotations": sum(
                    x.annotation is not None
                    for x in subset
                ),

                "empty_annotations": sum(
                    x.annotation is not None
                    and x.object_count == 0
                    for x in subset
                ),

                "missing": sum(
                    x.annotation is None
                    for x in subset
                ),

                "groups": (
                    len({x.group_id for x in subset})
                    if self.mode == "group" else 0
                ),
            }

        return rows


class DatasetSplitter:

    @staticmethod
    def write_group_template(
        image_folder,
        output_path,
    ):

        images = scan(
            Path(image_folder),
            IMAGE_EXTENSIONS,
        )

        if not images:
            raise DatasetSplitError(
                "没有可用图片。"
            )

        # x 模式避免覆盖已经填写好的分组表。
        with Path(output_path).open(
            "x",
            encoding="utf-8-sig",
            newline="",
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "image_name",
                "group_id",
            ])

            writer.writerows(
                (p.name, "")
                for p in images
            )

    @staticmethod
    def read_groups(path):

        result = {}

        with Path(path).open(
            encoding="utf-8-sig",
            newline="",
        ) as f:

            reader = csv.DictReader(f)

            if (
                not reader.fieldnames
                or not {
                    "image_name",
                    "group_id",
                }.issubset(reader.fieldnames)
            ):
                raise DatasetSplitError(
                    "CSV 必须包含 image_name 和 group_id 两列。"
                )

            for line, row in enumerate(reader, 2):

                name = (
                    row["image_name"] or ""
                ).strip().casefold()

                group = (
                    row["group_id"] or ""
                ).strip()

                if (
                    not name
                    or not group
                    or name in result
                ):
                    raise DatasetSplitError(
                        f"分组 CSV 第 {line} 行缺少内容或图片重复。"
                    )

                result[name] = group

        return result

    @staticmethod
    def _annotation_count(
        path,
        fmt,
        image,
        size,
    ):

        if fmt == "labelme_json":

            document = load_labelme_json(path)

            if (
                document.image_path
                and Path(
                    document.image_path.replace("\\", "/")
                ).name.casefold() != image.name.casefold()
            ):
                raise DatasetSplitError(
                    "JSON 的 imagePath 与图片不一致。"
                )

            for actual, expected in zip(
                (
                    document.image_width,
                    document.image_height,
                ),
                size,
            ):
                if (
                    actual is not None
                    and actual != expected
                ):
                    raise DatasetSplitError(
                        "JSON 记录的尺寸与图片不一致。"
                    )

            return len(document.shapes)

        # 基础 TXT 结构检查；
        # 完整几何检查继续使用 QualityChecker。
        count = 0

        lines = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        for number, line in enumerate(lines, 1):

            if not line.strip():
                continue

            parts = line.split()

            coords = [
                float(x)
                for x in parts[1:]
            ]

            valid_length = (
                len(coords) == 4
                if fmt == "yolo_detection"
                else len(coords) >= 6
                and len(coords) % 2 == 0
            )

            if (
                not parts[0].isascii()
                or not parts[0].isdigit()
                or not valid_length
                or not all(
                    math.isfinite(x)
                    and 0 <= x <= 1
                    for x in coords
                )
                or (
                    fmt == "yolo_detection"
                    and (
                        coords[2] <= 0
                        or coords[3] <= 0
                    )
                )
            ):
                raise DatasetSplitError(
                    f"TXT 第 {number} 行格式或坐标无效。"
                )

            count += 1

        return count

    @staticmethod
    def _allocate(
        groups,
        ratios,
        seed,
        mode,
    ):
        """
        groups：不可拆分的图片组；
        随机模式下每组只有一张。
        """

        rng = random.Random(seed)

        active = [
            s for s in SPLITS
            if ratios[s] > 0
        ]

        if len(groups) < len(active):
            raise DatasetSplitError(
                "有效图片或独立分组太少，"
                "无法为每个启用子集分配数据。"
            )

        total = sum(
            len(v)
            for v in groups.values()
        )

        targets = {
            s: total * ratios[s] / 100
            for s in SPLITS
        }

        buckets = {
            s: []
            for s in SPLITS
        }

        entries = list(groups.values())

        rng.shuffle(entries)

        if mode == "random":

            # 最大余数法，再保证每个非零比例子集至少一张。
            n = {
                s: math.floor(targets[s])
                for s in SPLITS
            }

            order = sorted(
                active,
                key=lambda s: targets[s] - n[s],
                reverse=True,
            )

            for s in order[:total - sum(n.values())]:
                n[s] += 1

            for s in active:

                if not n[s]:

                    donor = max(
                        active,
                        key=lambda t: n[t],
                    )

                    n[donor] -= 1
                    n[s] += 1

            cursor = 0

            for s in SPLITS:

                buckets[s] = [
                    g[0]
                    for g in entries[
                        cursor:cursor + n[s]
                    ]
                ]

                cursor += n[s]

            return buckets

        # 分组模式：
        # 完整组按大小贪心分配，近似目标比例。
        entries.sort(
            key=len,
            reverse=True,
        )

        for i, group in enumerate(entries):

            empty = [
                s for s in active
                if not buckets[s]
            ]

            candidates = (
                empty
                if len(entries) - i == len(empty)
                else active
            )

            chosen = min(
                candidates,
                key=lambda s: sum(
                    (
                        len(buckets[t])
                        + (
                            len(group)
                            if t == s else 0
                        )
                        - targets[t]
                    ) ** 2
                    for t in active
                ),
            )

            buckets[chosen].extend(group)

        return buckets

    def build_plan(
        self,
        image_folder,
        annotation_folder,
        annotation_format,
        ratios=None,
        seed=42,
        mode="random",
        group_csv=None,
        review_filter="exclude_rejected",
        include_missing=False,
        labels_path=None,
        category_library_path=None,
    ):

        ratios = (
            dict(DEFAULT_RATIOS)
            if ratios is None
            else dict(ratios)
        )

        validate_ratios(ratios)

        if (
            annotation_format not in FORMATS
            or mode not in ("random", "group")
        ):
            raise DatasetSplitError(
                "不支持的标注格式或划分方式。"
            )

        if review_filter not in (
            "all",
            "approved_only",
            "exclude_rejected",
        ):
            raise DatasetSplitError(
                "无效的审核筛选。"
            )

        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
        ):
            raise DatasetSplitError(
                "随机种子必须是整数。"
            )

        image_folder = (
            Path(image_folder)
            .expanduser()
            .resolve()
        )

        annotation_folder = (
            Path(annotation_folder)
            .expanduser()
            .resolve()
        )

        images = scan(
            image_folder,
            IMAGE_EXTENSIONS,
        )

        annotations = scan(
            annotation_folder,
            {FORMATS[annotation_format]},
        )

        if not images:
            raise DatasetSplitError(
                "图片目录中没有可用图片。"
            )

        source_inventory = (
            inventory(images),
            inventory(annotations),
        )

        image_index = index_by_stem(images)

        annotation_index = index_by_stem(
            annotations
        )

        issues = []

        def issue(name, reason):
            issues.append({
                "file": str(name),
                "reason": str(reason),
            })

        # 审核记录仅在生成预览时读取；
        # 损坏时不将其偷偷视为待审核。
        service = ReviewRecordService(
            image_folder
        )

        review_path = service.records_path

        review_digest = (
            file_hash(review_path)
            if review_path.is_file()
            else None
        )

        try:
            records = service.load_records()

        except ReviewRecordError as error:
            raise DatasetSplitError(
                str(error)
            ) from error

        if (
            file_hash(review_path)
            if review_path.is_file()
            else None
        ) != review_digest:
            raise DatasetSplitError(
                "审核记录在读取时发生变化，请重新预览。"
            )

        snapshots = {}

        for name, path in (
            (
                "labels.json",
                labels_path,
            ),
            (
                "category_library.json",
                category_library_path,
            ),
        ):

            if path:

                p = Path(path).resolve()

                snapshots[name] = (
                    p,
                    file_hash(p),
                )

        if mode == "group":

            if not group_csv:
                raise DatasetSplitError(
                    "请先选择分组 CSV。"
                )

            p = Path(group_csv).resolve()

            before = file_hash(p)

            mapping = self.read_groups(p)

            if file_hash(p) != before:
                raise DatasetSplitError(
                    "分组 CSV 在读取时发生变化，请重试。"
                )

            snapshots["group_mapping.csv"] = (
                p,
                before,
            )

        else:
            mapping = {}

        for stem, paths in annotation_index.items():

            if stem not in image_index:

                for path in paths:

                    issue(
                        path.name,
                        "孤立标注文件",
                    )

        candidates = []

        for image in images:

            try:

                if len(
                    image_index[
                        image.stem.casefold()
                    ]
                ) != 1:
                    raise DatasetSplitError(
                        "同名主体图片重复"
                    )

                matches = annotation_index.get(
                    image.stem.casefold(),
                    [],
                )

                if len(matches) > 1:
                    raise DatasetSplitError(
                        "同名标注文件重复"
                    )

                ann = (
                    matches[0]
                    if matches else None
                )

                status = records.get(
                    service.key_for(image),
                    {},
                ).get(
                    "review_status",
                    "PENDING",
                )

                if (
                    review_filter == "approved_only"
                    and status != "APPROVED"
                ):
                    raise DatasetSplitError(
                        "未审核通过"
                    )

                if (
                    review_filter == "exclude_rejected"
                    and status == "REJECTED"
                ):
                    raise DatasetSplitError(
                        "人工审核已拒绝"
                    )

                if (
                    ann is None
                    and not include_missing
                ):
                    raise DatasetSplitError(
                        "缺少标注文件"
                    )

                image_digest = file_hash(image)

                with Image.open(image) as im:

                    size = im.size

                    im.verify()

                with Image.open(image) as im:
                    im.load()

                ann_digest = (
                    file_hash(ann)
                    if ann else None
                )

                objects = (
                    self._annotation_count(
                        ann,
                        annotation_format,
                        image,
                        size,
                    )
                    if ann else 0
                )

                if (
                    file_hash(image) != image_digest
                    or (
                        ann
                        and file_hash(ann) != ann_digest
                    )
                ):
                    raise DatasetSplitError(
                        "源文件在扫描时发生变化"
                    )

                group = (
                    mapping.get(
                        image.name.casefold(),
                        "",
                    )
                    if mode == "group"
                    else image.name
                )

                if not group:

                    # 分组缺失不能静默丢弃，
                    # 否则预览容易误导。
                    group = None

                candidates.append((
                    image,
                    ann,
                    image_digest,
                    ann_digest,
                    status,
                    group,
                    objects,
                ))

            except (
                OSError,
                ValueError,
                TypeError,
                ReviewRecordError,
                Image.DecompressionBombError,
            ) as e:

                issue(
                    image.name,
                    e,
                )

        duplicates = Counter(
            x[2]
            for x in candidates
        )

        groups = defaultdict(list)

        for item in candidates:

            if duplicates[item[2]] > 1:

                issue(
                    item[0].name,
                    "SHA-256 内容完全重复：整组排除，需人工确认",
                )

                continue

            if item[5] is None:
                raise DatasetSplitError(
                    f"分组 CSV 缺少图片：{item[0].name}"
                )

            groups[item[5]].append(item)

        assignments = self._allocate(
            groups,
            ratios,
            seed,
            mode,
        )

        items = [
            SplitItem(*item, s)
            for s in SPLITS
            for item in assignments[s]
        ]

        plan = SplitPlan(
            image_folder,
            annotation_folder,
            annotation_format,
            mode,
            ratios,
            seed,
            review_filter,
            include_missing,
            items,
            issues,
            len(images),
            snapshots,
            (
                review_path,
                review_digest,
            ),
            source_inventory,
        )

        check_inventory(plan)

        return plan

    @staticmethod
    def execute_plan(
        plan,
        output_dir,
    ):

        out = (
            Path(output_dir)
            .expanduser()
            .resolve()
        )

        for source in (
            plan.image_folder,
            plan.annotation_folder,
        ):

            if (
                out == source
                or out.is_relative_to(source)
                or source.is_relative_to(out)
            ):
                raise DatasetSplitError(
                    "输出目录不能覆盖或嵌套图片/标注源目录。"
                )

        if (
            out.exists()
            and (
                not out.is_dir()
                or any(out.iterdir())
            )
        ):
            raise DatasetSplitError(
                "输出目录必须不存在或为空，禁止覆盖旧数据。"
            )

        if not plan.items:
            raise DatasetSplitError(
                "划分计划为空。"
            )

        check_inventory(plan)

        # 预览后若文件变动，拒绝执行；
        # 不能悄悄输出不同数据。
        review_path, review_digest = (
            plan.review_snapshot
        )

        if review_path.is_relative_to(out):
            raise DatasetSplitError(
                "输出目录不能包含源审核记录。"
            )

        if (
            file_hash(review_path)
            if review_path.is_file()
            else None
        ) != review_digest:
            raise DatasetSplitError(
                "审核记录已变化，请重新预览。"
            )

        for name, (path, digest) in plan.snapshots.items():

            if file_hash(path) != digest:
                raise DatasetSplitError(
                    f"{name} 已改变，请重新预览。"
                )

            if path.is_relative_to(out):
                raise DatasetSplitError(
                    "输出目录不能包含源配置文件。"
                )

        out.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        stage = Path(
            tempfile.mkdtemp(
                prefix=".split-",
                dir=out.parent,
            )
        )

        try:

            subfolder = (
                "annotations"
                if plan.annotation_format == "labelme_json"
                else "labels"
            )

            for name in SPLITS:

                (
                    stage / name / "images"
                ).mkdir(
                    parents=True
                )

                (
                    stage / name / subfolder
                ).mkdir()

            rows = []

            for item in plan.items:

                image_rel = (
                    Path(item.split)
                    / "images"
                    / item.image.name
                )

                target = stage / image_rel

                shutil.copy2(
                    item.image,
                    target,
                )

                if file_hash(target) != item.image_sha256:
                    raise DatasetSplitError(
                        f"{item.image.name} 已修改，请重新预览。"
                    )

                ann_rel = None

                if item.annotation:

                    ann_rel = (
                        Path(item.split)
                        / subfolder
                        / (
                            item.image.stem
                            + FORMATS[plan.annotation_format]
                        )
                    )

                    dest = stage / ann_rel

                    shutil.copy2(
                        item.annotation,
                        dest,
                    )

                    if file_hash(dest) != item.annotation_sha256:
                        raise DatasetSplitError(
                            f"{item.annotation.name} 已修改，请重新预览。"
                        )

                    if plan.annotation_format == "labelme_json":

                        # 仅修正复制件中的相对路径，
                        # 原标注坐标及源文件不变。
                        data = json.loads(
                            dest.read_text(
                                encoding="utf-8"
                            )
                        )

                        data["imagePath"] = (
                            "../images/"
                            + item.image.name
                        )

                        dest.write_text(
                            json.dumps(
                                data,
                                ensure_ascii=False,
                                indent=2,
                            ),
                            encoding="utf-8",
                        )

                rows.append({

                    "image": image_rel.as_posix(),

                    "annotation": (
                        ann_rel.as_posix()
                        if ann_rel else None
                    ),

                    "source_image_sha256": (
                        item.image_sha256
                    ),

                    "source_annotation_sha256": (
                        item.annotation_sha256
                    ),

                    "review_status": item.review_status,

                    "group_id": item.group_id,

                    "object_count": item.object_count,

                    "split": item.split,
                })

            meta = stage / "metadata"

            meta.mkdir()

            for name, (path, digest) in plan.snapshots.items():

                shutil.copy2(
                    path,
                    meta / name,
                )

                if file_hash(meta / name) != digest:
                    raise DatasetSplitError(
                        f"{name} 已修改，请重新预览。"
                    )

            if (
                file_hash(review_path)
                if review_path.is_file()
                else None
            ) != review_digest:
                raise DatasetSplitError(
                    "审核记录已变化，请重新预览。"
                )

            check_inventory(plan)

            manifest = {

                "schema_version": 1,

                "created_at": (
                    datetime.now()
                    .astimezone()
                    .isoformat()
                ),

                "source_images": str(
                    plan.image_folder
                ),

                "source_annotations": str(
                    plan.annotation_folder
                ),

                "annotation_format": (
                    plan.annotation_format
                ),

                "mode": plan.mode,

                "seed": plan.seed,

                "ratios": plan.ratios,

                "review_filter": plan.review_filter,

                "include_missing": plan.include_missing,

                "source_count": plan.source_count,

                "source_review_sha256": review_digest,

                "splits": plan.preview(),

                "issues": plan.issues,

                "items": rows,
            }

            (
                meta / "split_manifest.json"
            ).write_text(
                json.dumps(
                    manifest,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            if out.exists():

                # 仅删除空目录；
                # 非空目录不会被覆盖。
                out.rmdir()

            stage.rename(out)

        except Exception:

            shutil.rmtree(
                stage,
                ignore_errors=True,
            )

            raise

        return (
            out
            / "metadata"
            / "split_manifest.json"
        )