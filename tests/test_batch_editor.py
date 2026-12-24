import json
import tempfile
import unittest

from pathlib import Path

from PIL import Image

from zftail.services.batch_editor import build
from zftail.services.review_record_service import ReviewRecordService


class BatchTests(unittest.TestCase):

    def setUp(self):

        tmp = tempfile.TemporaryDirectory()

        self.addCleanup(tmp.cleanup)

        self.root = Path(tmp.name)

        self.src = self.root / "image"

        self.src.mkdir()

        self.p = self.src / "鱼尾.jpg"

        Image.new(
            "RGB",
            (20, 15)
        ).save(self.p)

        self.rows = [
            (self.p, "新 01", None)
        ]

    def test_review_and_json(self):
        """测试 JSON 与人工审核记录联动。"""

        folder = (
            self.root
            / "annotations"
            / "labelme"
        )

        folder.mkdir(parents=True)

        ann = folder / "鱼尾.json"

        ann.write_text(
            '{"shapes":[],"imagePath":"鱼尾.jpg"}',
            encoding="utf-8"
        )

        service = ReviewRecordService(
            self.src
        )

        service.save_records({
            "鱼尾.jpg": dict(
                review_status="APPROVED",
                review_note="已核对"
            )
        })

        before = {
            p: p.read_bytes()
            for p in [
                self.p,
                ann,
                service.records_path
            ]
        }

        dst = build(
            self.rows,
            self.root
        )

        data = json.loads(
            (
                dst / "新 01.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            data["imagePath"],
            "新 01.jpg"
        )

        self.assertEqual(
            data["shapes"],
            []
        )

        r = ReviewRecordService(
            dst
        ).load_records()["新 01.jpg"]

        self.assertEqual(
            (
                r["review_status"],
                r["review_note"]
            ),
            (
                "APPROVED",
                "已核对"
            )
        )

        self.assertEqual(
            before,
            {
                p: p.read_bytes()
                for p in before
            }
        )

    def test_txt_and_remove(self):
        """测试空 TXT 和非破坏性移除。"""

        other = self.src / "exclude.png"

        Image.new(
            "RGB",
            (12, 15)
        ).save(other)

        self.p.with_suffix(
            ".txt"
        ).write_bytes(b"")

        dst = build(
            self.rows,
            self.root
        )

        self.assertEqual(
            (
                dst / "新 01.txt"
            ).read_bytes(),
            b""
        )

        self.assertFalse(
            (dst / other.name).exists()
        )

        self.assertTrue(
            other.exists()
        )

    def test_names(self):
        """测试非法文件名拦截。"""

        for n in (
            "",
            "../x",
            "x/y",
            "bad.",
            "con",
            "A:B"
        ):

            with (
                self.subTest(n=n),
                self.assertRaises(ValueError)
            ):

                build(
                    [(self.p, n, None)],
                    self.root
                )

    def test_collision(self):
        """测试重复文件名保护。"""

        with self.assertRaises(ValueError):

            build(
                self.rows * 2,
                self.root
            )

        self.assertFalse(
            list(
                self.root.glob("batch_*")
            )
        )

    def test_ambiguous(self):
        """测试多个同名标注文件。"""

        self.p.with_suffix(
            ".txt"
        ).touch()

        self.p.with_suffix(
            ".json"
        ).write_bytes(
            b'{"shapes":[]}'
        )

        with self.assertRaises(ValueError):

            build(
                self.rows,
                self.root
            )

    def test_invalid(self):
        """测试损坏图片及失败清理。"""

        self.p.write_bytes(b"bad")

        with self.assertRaises(OSError):

            build(
                self.rows,
                self.root
            )

        self.assertEqual(
            list(self.root.iterdir()),
            [self.src]
        )

    def test_custom(self):
        """测试自定义标注目录。"""

        folder = self.root / "自定义"

        folder.mkdir()

        (
            folder / "鱼尾.txt"
        ).write_bytes(
            b"2 0.5 0.5 0.1 0.1"
        )

        dst = build(
            [
                (
                    self.p,
                    "test",
                    folder
                )
            ],
            self.root
        )

        self.assertEqual(
            (
                dst / "test.txt"
            ).read_bytes(),
            b"2 0.5 0.5 0.1 0.1"
        )

    def test_mismatch(self):
        """测试标注引用错误的图片。"""

        self.p.with_suffix(
            ".json"
        ).write_bytes(
            b'{"imagePath":"a.jpg","shapes":[]}'
        )

        with self.assertRaises(ValueError):

            build(
                self.rows,
                self.root
            )