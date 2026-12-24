import json
import tempfile
import unittest

from pathlib import Path

from PIL import Image

from zftail.services.negative_samples import NegativeBatch
from zftail.services.review_record_service import ReviewRecordService


class TestNegativeSamples(unittest.TestCase):

    def setUp(self):

        tmp = tempfile.TemporaryDirectory()

        self.addCleanup(tmp.cleanup)

        root = Path(tmp.name)

        self.src = root / "image"

        self.dst = (
            root
            / "annotations"
            / "labelme"
        )

        self.src.mkdir()

        self.dst.mkdir(parents=True)

        self.p = self.src / "鱼尾 01.jpg"

        Image.new(
            "RGB",
            (40, 30)
        ).save(self.p)

    def create(self):

        return NegativeBatch(
            self.src,
            self.dst
        ).create(
            self.p,
            confirmed=True
        )

    def test_confirmation(self):
        """未经人工确认不得生成负样本。"""

        with self.assertRaises(ValueError):

            NegativeBatch(
                self.src,
                self.dst
            ).create(self.p)

        self.assertFalse(
            list(self.dst.iterdir())
        )

    def test_relative_path(self):
        """测试空标注、真实尺寸与原始图片保护。"""

        original = self.p.read_bytes()

        path = self.create()

        d = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            d["shapes"],
            []
        )

        self.assertEqual(
            (
                d["imageWidth"],
                d["imageHeight"]
            ),
            (40, 30)
        )

        self.assertEqual(
            (
                path.parent
                / d["imagePath"]
            ).resolve(),
            self.p.resolve()
        )

        self.assertEqual(
            self.p.read_bytes(),
            original
        )

        self.assertEqual(
            ReviewRecordService(
                self.src
            ).load_records(),
            {}
        )

    def test_existing_json(self):
        """已有 JSON 不允许覆盖。"""

        path = self.dst / (
            self.p.stem + ".json"
        )

        path.write_bytes(b"existing")

        with self.assertRaises(FileExistsError):

            self.create()

        self.assertEqual(
            path.read_bytes(),
            b"existing"
        )

    def test_existing_txt(self):
        """已有 TXT 不允许重复生成。"""

        self.p.with_suffix(
            ".TXT"
        ).touch()

        with self.assertRaises(FileExistsError):

            self.create()

    def test_duplicate(self):
        """拒绝主体名称重复的图片。"""

        self.p.with_suffix(
            ".png"
        ).touch()

        with self.assertRaises(ValueError):

            self.create()

    def test_corrupt(self):
        """损坏图片不得生成对应标注。"""

        self.p.write_bytes(b"invalid")

        with self.assertRaises(OSError):

            self.create()

        self.assertFalse(
            list(self.dst.iterdir())
        )

    def test_review(self):
        """保护已有审核记录。"""

        service = ReviewRecordService(
            self.src
        )

        for status in (
            "REJECTED",
            "APPROVED"
        ):

            service.save_records({
                self.p.name: {
                    "review_status": status
                }
            })

            before = (
                service.records_path.read_bytes()
            )

            with self.assertRaises(ValueError):

                self.create()

            self.assertEqual(
                service.records_path.read_bytes(),
                before
            )

    def test_race(self):
        """扫描后出现新的标注文件时不得覆盖。"""

        b = NegativeBatch(
            self.src,
            self.src
        )

        path = self.p.with_suffix(
            ".json"
        )

        path.write_bytes(b"new")

        with self.assertRaises(FileExistsError):

            b.create(
                self.p,
                confirmed=True
            )

        self.assertEqual(
            path.read_bytes(),
            b"new"
        )