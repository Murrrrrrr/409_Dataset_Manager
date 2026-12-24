"""按图片清单创建独立批次，不修改源目录。"""

import json
import re
import shutil
import tempfile
import unicodedata

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PIL import Image

from zftail.core.labelme_json import load_labelme_json
from zftail.services.dataset_splitter import (
    IMAGE_EXTENSIONS,
    file_hash,
)
from zftail.services.review_record_service import ReviewRecordService


def key(text):
    return unicodedata.normalize(
        "NFC",
        text
    ).casefold()


def index(folder, custom):

    counts = Counter(
        key(p.stem)
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    base = folder.parent

    dirs = [custom] if custom else [
        folder,
        base / "annotations" / "labelme",
        base / "annotations",
        base / "labels",
        base / "annotation",
    ]

    labels = defaultdict(list)

    for d in dict.fromkeys(dirs):

        if custom or d.is_dir():

            for p in d.iterdir():

                if (
                    p.is_file()
                    and p.suffix.lower() in {".json", ".txt"}
                ):
                    labels[key(p.stem)].append(p)

    service = ReviewRecordService(folder)

    records = service.load_records()

    if records:

        meta = json.loads(
            service.records_path.read_text(
                encoding="utf-8"
            )
        )

        if meta.get("image_folder_name") != folder.name:

            raise ValueError(
                f"审核记录不属于此图片目录：{folder}"
            )

    return counts, labels, records


def build(rows, parent, progress=lambda n: None):
    """每行依次为原图片、新主名、指定标注目录或 None。"""

    if not rows:
        raise ValueError("请至少保留一张图片")

    parent = Path(parent).resolve(strict=True)

    used = set()
    cache = {}
    records = {}
    log = []
    formats = set()

    now = datetime.now().strftime("%Y%m%d_%H%M%S")

    out = parent / (
        f"batch_{now}_{uuid4().hex[:8]}"
    )

    with tempfile.TemporaryDirectory(
        dir=parent,
        prefix=".zftail-"
    ) as tmp:

        root = Path(tmp) / "work"

        dst = root / "image"

        dst.mkdir(parents=True)

        for i, (p, name, custom) in enumerate(
            rows,
            1
        ):

            # 检查文件名合法性
            if (
                not name
                or name.startswith(".")
                or name != name.strip()
                or name.endswith(".")
                or re.search(
                    r'[<>:"/\\|?*\x00-\x1f]',
                    name
                )
                or re.fullmatch(
                    r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]",
                    name.split(".")[0],
                    re.I
                )
            ):
                raise ValueError(
                    f"第 {i} 行文件名无效：{name}"
                )

            if key(name) in used:

                raise ValueError(
                    f"第 {i} 行主名重复：{name}"
                )

            used.add(key(name))

            if (
                p.is_symlink()
                or p.suffix.lower() not in IMAGE_EXTENSIONS
            ):
                raise ValueError(
                    f"不支持此图片：{p}"
                )

            p = p.resolve(strict=True)

            k = (p.parent, custom)

            if k not in cache:

                cache[k] = index(*k)

            counts, labels, review = cache[k]

            matches = labels[key(p.stem)]

            if custom and not matches:

                raise ValueError(
                    f"指定目录没有对应标注：{p.name}"
                )

            if (
                counts[key(p.stem)] != 1
                or len(matches) > 1
            ):
                raise ValueError(
                    f"同名图片或标注有歧义：{p}"
                )

            target = dst / (name + p.suffix)

            # 复制图片并检查哈希
            digest = file_hash(p)

            shutil.copyfile(
                p,
                target
            )

            if file_hash(target) != digest:

                raise ValueError(
                    f"复制校验失败：{p}"
                )

            with Image.open(target) as im:

                im.load()

                w, h = im.size

            ann = matches[0] if matches else None

            if ann:

                ext = ann.suffix.lower()

                formats.add(ext)

                if len(formats) > 1:

                    raise ValueError(
                        "请将 LabelMe 和 YOLO 分为不同批次"
                    )

                dest = target.with_suffix(ext)

                if ext == ".json":

                    doc = load_labelme_json(ann)

                    old = (
                        doc.image_path or ""
                    ).replace(
                        "\\",
                        "/"
                    ).split("/")[-1]

                    if (
                        (old and key(old) != key(p.name))
                        or doc.image_width not in (None, w)
                        or doc.image_height not in (None, h)
                    ):
                        raise ValueError(
                            f"标注与图片不匹配：{ann}"
                        )

                    data = json.loads(
                        ann.read_text(
                            encoding="utf-8-sig"
                        )
                    )

                    data["imagePath"] = target.name

                    dest.write_text(
                        json.dumps(
                            data,
                            ensure_ascii=False
                        ),
                        encoding="utf-8"
                    )

                else:

                    shutil.copyfile(
                        ann,
                        dest
                    )

                # 关联人工审核记录
                if p.name in review:

                    records[target.name] = review[p.name]

            elif p.name in review:

                raise ValueError(
                    f"图片有审核记录但未找到标注："
                    f"{p.name}，请指定标注目录"
                )

            # 保存来源信息
            log.append(
                dict(
                    source=str(p),
                    annotation=str(ann) if ann else None,
                    image=target.name,
                    sha256=digest
                )
            )

            progress(i)

        # 保存新批次审核记录
        ReviewRecordService(
            dst
        ).save_records(records)

        # 保存来源映射
        (
            root
            / "metadata"
            / "source_map.json"
        ).write_text(
            json.dumps(
                log,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        if out.exists():

            raise FileExistsError(
                str(out)
            )

        # 全部成功后发布新目录
        root.rename(out)

    return out / "image"