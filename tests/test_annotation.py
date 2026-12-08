import json
import tempfile
import unittest

from pathlib import Path

from zftail.services.annotation_service import (
    AnnotationService,
    AnnotationStatus,
)


class TestAnnotationService(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.folder = Path(self.temp_dir.name)

        self.service = AnnotationService()

    def tearDown(self):

        self.temp_dir.cleanup()

    def create_image(self, name):

        image_path = self.folder / name

        # 创建测试用占位文件
        image_path.write_bytes(b"test image")

        return image_path

    def create_json(self, name, shapes=None):

        json_path = self.folder / name

        data = {
            "version": "5.5.0",
            "flags": {},
            "shapes": shapes if shapes is not None else [
                {
                    "label": "cell",
                    "points": [
                        [100, 100],
                        [150, 100],
                        [150, 150],
                        [100, 150]
                    ],
                    "shape_type": "polygon"
                }
            ],
            "imagePath": name.replace(".json", ".jpg"),
            "imageHeight": 1080,
            "imageWidth": 1920
        }

        json_path.write_text(
            json.dumps(data),
            encoding="utf-8"
        )

        return json_path

    def test_annotated_image(self):

        self.create_image("ZF001.jpg")
        self.create_json("ZF001.json")

        records = self.service.scan_folder(self.folder)

        self.assertEqual(len(records), 1)

        self.assertEqual(
            records[0].status,
            AnnotationStatus.ANNOTATED
        )

        self.assertEqual(records[0].annotation_count, 1)

    def test_not_annotated_image(self):

        self.create_image("ZF001.jpg")

        records = self.service.scan_folder(self.folder)

        self.assertEqual(
            records[0].status,
            AnnotationStatus.NOT_ANNOTATED
        )

    def test_empty_annotation(self):

        self.create_image("ZF001.jpg")
        self.create_json("ZF001.json", shapes=[])

        records = self.service.scan_folder(self.folder)

        self.assertEqual(
            records[0].status,
            AnnotationStatus.EMPTY_ANNOTATION
        )

    def test_invalid_annotation(self):

        self.create_image("ZF001.jpg")

        json_path = self.folder / "ZF001.json"
        json_path.write_text(
            "{invalid json}",
            encoding="utf-8"
        )

        records = self.service.scan_folder(self.folder)

        self.assertEqual(
            records[0].status,
            AnnotationStatus.INVALID_ANNOTATION
        )

        self.assertIsNotNone(records[0].error_message)

    def test_class_counts(self):

        self.create_image("ZF001.jpg")

        shapes = [
            {
                "label": "cell",
                "points": [[1, 1], [2, 2], [3, 3]],
                "shape_type": "polygon"
            },
            {
                "label": "cell",
                "points": [[4, 4], [5, 5], [6, 6]],
                "shape_type": "polygon"
            },
            {
                "label": "vessel",
                "points": [[7, 7], [8, 8], [9, 9]],
                "shape_type": "polygon"
            }
        ]

        self.create_json("ZF001.json", shapes=shapes)

        records = self.service.scan_folder(self.folder)

        self.assertEqual(
            records[0].class_counts,
            {
                "cell": 2,
                "vessel": 1
            }
        )

    def test_summary(self):

        self.create_image("ZF001.jpg")
        self.create_json("ZF001.json")

        self.create_image("ZF002.jpg")

        records = self.service.scan_folder(self.folder)

        summary = self.service.get_summary(records)

        self.assertEqual(summary["total_images"], 2)
        self.assertEqual(summary["annotated"], 1)
        self.assertEqual(summary["not_annotated"], 1)
        self.assertEqual(summary["total_shapes"], 1)

    def test_missing_folder(self):

        with self.assertRaises(NotADirectoryError):
            self.service.scan_folder(
                self.folder / "not_exist"
            )


if __name__ == "__main__":
    unittest.main()