import json
import tempfile
import unittest

from pathlib import Path

from zftail.core.labelme_json import (
    LabelMeJSONError,
    load_labelme_json,
    parse_labelme_data
)


class TestLabelMeJSON(unittest.TestCase):

    def setUp(self):
        """准备测试用的 LabelMe JSON 数据。"""

        self.sample_data = {
            "version": "5.5.0",
            "flags": {},
            "shapes": [
                {
                    "label": "vessel",
                    "points": [
                        [100.0, 120.0],
                        [200.0, 120.0],
                        [180.0, 220.0],
                        [110.0, 210.0]
                    ],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {}
                },
                {
                    "label": "cell",
                    "points": [
                        [300.0, 200.0],
                        [330.0, 210.0],
                        [320.0, 240.0],
                        [290.0, 230.0]
                    ],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {}
                }
            ],
            "imagePath": "ZF001.jpg",
            "imageHeight": 1080,
            "imageWidth": 1920,
            "imageData": None
        }

    def test_parse_image_information(self):
        """测试图片基本信息解析。"""

        annotation = parse_labelme_data(self.sample_data)

        self.assertEqual(annotation.image_path, "ZF001.jpg")
        self.assertEqual(annotation.image_width, 1920)
        self.assertEqual(annotation.image_height, 1080)
        self.assertEqual(annotation.version, "5.5.0")

    def test_parse_shape_count(self):
        """测试标注对象数量。"""

        annotation = parse_labelme_data(self.sample_data)

        self.assertEqual(annotation.shape_count, 2)

    def test_parse_class_counts(self):
        """测试类别统计。"""

        annotation = parse_labelme_data(self.sample_data)

        self.assertEqual(
            annotation.class_counts,
            {
                "vessel": 1,
                "cell": 1
            }
        )

    def test_parse_polygon_points(self):
        """测试 Polygon 坐标解析。"""

        annotation = parse_labelme_data(self.sample_data)

        vessel = annotation.shapes[0]

        self.assertEqual(vessel.label, "vessel")
        self.assertEqual(vessel.shape_type, "polygon")
        self.assertEqual(vessel.point_count, 4)

        self.assertEqual(
            vessel.points[0],
            (100.0, 120.0)
        )

    def test_parse_empty_shapes(self):
        """测试没有标注对象的图片。"""

        data = self.sample_data.copy()
        data["shapes"] = []

        annotation = parse_labelme_data(data)

        self.assertEqual(annotation.shape_count, 0)
        self.assertEqual(annotation.class_counts, {})

    def test_load_json_file(self):
        """测试从硬盘读取 JSON 文件。"""

        with tempfile.TemporaryDirectory() as temp_dir:

            json_path = Path(temp_dir) / "ZF001.json"

            with json_path.open("w", encoding="utf-8") as file:
                json.dump(
                    self.sample_data,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            annotation = load_labelme_json(json_path)

            self.assertEqual(annotation.image_path, "ZF001.jpg")
            self.assertEqual(annotation.shape_count, 2)

    def test_missing_json_file(self):
        """测试不存在的 JSON 文件。"""

        with self.assertRaises(FileNotFoundError):
            load_labelme_json("not_exist.json")

    def test_invalid_json_structure(self):
        """测试错误的 JSON 数据结构。"""

        with self.assertRaises(LabelMeJSONError):
            parse_labelme_data({
                "version": "5.5.0",
                "shapes": "invalid"
            })

    def test_invalid_polygon_points(self):
        """测试无效的坐标数据。"""

        data = self.sample_data.copy()

        data["shapes"] = [
            {
                "label": "cell",
                "points": [
                    [100, 120],
                    ["invalid", 200]
                ],
                "shape_type": "polygon"
            }
        ]

        with self.assertRaises(LabelMeJSONError):
            parse_labelme_data(data)

    def test_invalid_json_file(self):
        """测试无法解析的 JSON 文件。"""

        with tempfile.TemporaryDirectory() as temp_dir:

            json_path = Path(temp_dir) / "invalid.json"
            json_path.write_text(
                "{invalid json}",
                encoding="utf-8"
            )

            with self.assertRaises(LabelMeJSONError):
                load_labelme_json(json_path)


if __name__ == "__main__":
    unittest.main()