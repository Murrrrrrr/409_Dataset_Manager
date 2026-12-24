"""为人工确认的负样本新建空 LabelMe 标注。"""

import json
import os

from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from zftail.services.dataset_splitter import IMAGE_EXTENSIONS
from zftail.services.review_record_service import ReviewRecordService


class NegativeBatch:

    def __init__(self, images, annotations):

        self.src = Path(images).resolve(strict=True)
        self.dst = Path(annotations).resolve(strict=True)

        self.review = ReviewRecordService(
            self.src
        ).load_records()

        # 统计同名主体图片
        self.counts = Counter(
            p.stem.casefold()
            for p in self.src.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        base = self.src.parent

        # 检查常见的标注存储位置
        folders = {
            self.src,
            self.dst,
            base / "annotations" / "labelme",
            base / "annotations",
            base / "labels",
            base / "annotation",
        }

        # 记录已经存在的 JSON 或 TXT
        self.taken = {
            p.stem.casefold()
            for d in folders
            if d.is_dir()
            for p in d.iterdir()
            if p.suffix.lower() in {".json", ".txt"}
        }

    def create(self, image, *, confirmed=False):

        if confirmed is not True:
            raise ValueError("需要人工确认无目标")

        p = Path(image)

        if (
            p.is_symlink()
            or p.resolve(strict=True).parent != self.src
        ):
            raise ValueError(
                "图片不在选定目录或为符号链接"
            )

        key = p.stem.casefold()

        if (
            p.suffix.lower() not in IMAGE_EXTENSIONS
            or self.counts[key] != 1
        ):
            raise ValueError(
                "格式不支持或图片主名重复"
            )

        if key in self.taken:
            raise FileExistsError(
                "已存在同名 JSON 或 TXT"
            )

        # 保护已经拥有审核结论的图片
        if (
            self.review.get(
                p.name, {}
            ).get(
                "review_status", "PENDING"
            )
            != "PENDING"
        ):
            raise ValueError(
                "已有审核结论，请先核对"
            )

        # 读取图片真实尺寸
        with Image.open(p) as im:

            if (
                im.getexif().get(274, 1) != 1
                or getattr(im, "n_frames", 1) != 1
            ):
                raise ValueError(
                    "请先核对图像方向及帧数"
                )

            im.load()

            w, h = im.size

        target = self.dst / (p.stem + ".json")

        # 构建 LabelMe 空标注
        data = {
            "version": version("labelme"),
            "flags": {},
            "shapes": [],
            "imagePath": Path(
                os.path.relpath(p, self.dst)
            ).as_posix(),
            "imageWidth": w,
            "imageHeight": h,
            "imageData": None,
            "zftail_empty_created_at": (
                datetime.now()
                .astimezone()
                .isoformat()
            ),
        }

        text = json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ) + "\n"

        # 使用独占新建模式，防止覆盖已有文件
        with target.open(
            "x",
            encoding="utf-8"
        ) as f:
            f.write(text)

        self.taken.add(key)

        return target