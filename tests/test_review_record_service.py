
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from zftail.services.review_record_service import (
    ReviewRecordService,
    ReviewRecordError,
)


class TestReviewRecordService(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.root = Path(
            self.temp_dir.name
        )

        self.image_folder = (
            self.root / "images"
        )

        self.image_folder.mkdir()

        self.image_path = (
            self.image_folder / "ZF001.jpg"
        )

        self.image_path.touch()

        self.service = ReviewRecordService(
            self.image_folder
        )

    def tearDown(self):

        self.temp_dir.cleanup()

    def test_empty_records(self):

        records = self.service.load_records()

        self.assertEqual(
            records,
            {}
        )

    def test_save_and_load_records(self):

        key = self.service.key_for(
            self.image_path
        )

        records = {
            key: {
                "review_status": "APPROVED",
                "reviewed_at": "2026-12-08T10:30:00+08:00",
                "review_note": "标注质量正常",
                "updated_at": "2026-12-08T10:30:00+08:00",
            }
        }

        self.service.save_records(
            records
        )

        loaded = self.service.load_records()

        self.assertEqual(
            loaded[key]["review_status"],
            "APPROVED"
        )

        self.assertEqual(
            loaded[key]["review_note"],
            "标注质量正常"
        )

    def test_record_file_exists(self):

        key = self.service.key_for(
            self.image_path
        )

        self.service.save_records({
            key: {
                "review_status": "REJECTED",
                "reviewed_at": "",
                "review_note": "",
                "updated_at": "",
            }
        })

        self.assertTrue(
            self.service.records_path.is_file()
        )

    def test_invalid_status(self):

        key = self.service.key_for(
            self.image_path
        )

        with self.assertRaises(
            ReviewRecordError
        ):

            self.service.save_records({
                key: {
                    "review_status": "UNKNOWN",
                    "reviewed_at": "",
                    "review_note": "",
                    "updated_at": "",
                }
            })

    def test_image_outside_folder(self):

        outside_image = (
            self.root / "other.jpg"
        )

        outside_image.touch()

        with self.assertRaises(
            ReviewRecordError
        ):

            self.service.key_for(
                outside_image
            )

    def test_corrupted_json(self):

        self.service.metadata_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        self.service.records_path.write_text(
            "{invalid json",
            encoding="utf-8"
        )

        with self.assertRaises(
            ReviewRecordError
        ):

            self.service.load_records()

        # 确保损坏文件没有被自动覆盖
        self.assertEqual(
            self.service.records_path.read_text(
                encoding="utf-8"
            ),
            "{invalid json"
        )


if __name__ == "__main__":

    unittest.main()
