
import json
import tempfile
import unittest

from pathlib import Path

from PIL import Image, ImageDraw

from zftail.services.quality_checker import (
    QualityChecker,
    CheckStatus,
)


class TestQualityChecker(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp_dir.name)

        self.image_path = self.folder / "ZF001.jpg"
        self.json_path = self.folder / "ZF001.json"
        self.labels_path = self.folder / "labels.json"

        # 使用棋盘式图案创建测试图片
        image = Image.new("RGB", (100, 100), "white")
        draw = ImageDraw.Draw(image)

        for x in range(0, 100, 20):
            for y in range(0, 100, 20):
                if (x // 20 + y // 20) % 2 == 0:
                    draw.rectangle(
                        [x, y, x + 9, y + 9],
                        fill="black"
                    )

        image.save(self.image_path)

        # 测试类别配置
        labels = {
            "classes": [
                {
                    "id": 0,
                    "name": "vessel"
                },
                {
                    "id": 1,
                    "name": "tissue_region"
                },
                {
                    "id": 2,
                    "name": "cell"
                }
            ]
        }

        self.labels_path.write_text(
            json.dumps(labels),
            encoding="utf-8"
        )

        # 正常 Polygon
        self.valid_shape = {
            "label": "cell",
            "points": [
                [10, 10],
                [50, 10],
                [50, 50],
                [10, 50]
            ],
            "shape_type": "polygon"
        }

        self.checker = QualityChecker(
            min_brightness=0,
            max_brightness=255,
            min_contrast=0,
            min_sharpness=0
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_json(
        self,
        shapes=None,
        image_name="ZF001.jpg"
    ):

        data = {
            "version": "5.5.0",
            "flags": {},
            "shapes": (
                [self.valid_shape]
                if shapes is None
                else shapes
            ),
            "imagePath": image_name,
            "imageHeight": 100,
            "imageWidth": 100
        }

        self.json_path.write_text(
            json.dumps(data),
            encoding="utf-8"
        )

    def test_valid_image_and_annotation(self):
        """正常图片和标注应当通过检测。"""

        self.create_json()

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(
            report.overall_status,
            CheckStatus.PASS
        )

        self.assertEqual(report.image_width, 100)
        self.assertEqual(report.image_height, 100)

        self.assertEqual(report.fail_count, 0)

    def test_missing_image(self):
        """不存在的图片应当判定为 FAIL。"""

        report = self.checker.check(
            self.folder / "missing.jpg"
        )

        self.assertEqual(
            report.overall_status,
            CheckStatus.FAIL
        )

    def test_invalid_image(self):
        """无法读取的图片应当判定为 FAIL。"""

        bad_image = self.folder / "bad.jpg"
        bad_image.write_bytes(b"not an image")

        report = self.checker.check(bad_image)

        self.assertEqual(
            report.overall_status,
            CheckStatus.FAIL
        )

    def test_missing_annotation(self):
        """缺少 JSON 应当产生 WARNING。"""

        report = self.checker.check(
            self.image_path
        )

        self.assertEqual(
            report.overall_status,
            CheckStatus.WARNING
        )

    def test_invalid_json(self):
        """损坏的 JSON 应当判定为 FAIL。"""

        self.json_path.write_text(
            "{invalid json}",
            encoding="utf-8"
        )

        report = self.checker.check(
            self.image_path,
            self.json_path
        )

        self.assertEqual(
            report.overall_status,
            CheckStatus.FAIL
        )

    def test_image_name_mismatch(self):
        """图片名称不匹配应当判定为 FAIL。"""

        self.create_json(
            image_name="ZF002.jpg"
        )

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(
            report.overall_status,
            CheckStatus.FAIL
        )

    def test_polygon_out_of_bounds(self):
        """Polygon 坐标越界应当判定为 FAIL。"""

        invalid_shape = {
            "label": "cell",
            "points": [
                [10, 10],
                [120, 10],
                [50, 50]
            ],
            "shape_type": "polygon"
        }

        self.create_json(
            shapes=[invalid_shape]
        )

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(
            report.overall_status,
            CheckStatus.FAIL
        )

    def test_unknown_class(self):
        """未定义类别应当判定为 FAIL。"""

        invalid_shape = {
            "label": "unknown_cell",
            "points": [
                [10, 10],
                [50, 10],
                [50, 50]
            ],
            "shape_type": "polygon"
        }

        self.create_json(
            shapes=[invalid_shape]
        )

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(
            report.overall_status,
            CheckStatus.FAIL
        )

    def test_polygon_visualization_data(self):
        """正常 Polygon 应输出可视化数据。"""

        self.create_json()

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(len(report.polygon_shapes), 1)

        self.assertEqual(
            report.polygon_shapes[0].shape_index,
            1
        )

        self.assertEqual(
            report.polygon_shapes[0].label,
            "cell"
        )

        self.assertEqual(
            report.polygon_shapes[0].status,
            CheckStatus.PASS
        )

        self.assertEqual(report.polygon_issues, [])

    def test_out_of_bounds_polygon_has_structured_issue(self):
        """越界 Polygon 应输出完整异常信息。"""

        invalid_shape = {
            "label": "cell",
            "points": [
                [10, 10],
                [120, 10],
                [50, 50]
            ],
            "shape_type": "polygon"
        }

        self.create_json(shapes=[invalid_shape])

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(len(report.polygon_issues), 1)

        issue = report.polygon_issues[0]

        self.assertEqual(issue.shape_index, 1)
        self.assertEqual(issue.label, "cell")
        self.assertEqual(issue.issue_type, "out_of_bounds")
        self.assertEqual(issue.status, CheckStatus.FAIL)
        self.assertEqual(issue.points[1], (120.0, 10.0))

    def test_duplicate_vertices_are_warning(self):
        """重复顶点应保留 WARNING 级别。"""

        invalid_shape = {
            "label": "cell",
            "points": [
                [10, 10],
                [50, 10],
                [50, 50],
                [10, 10]
            ],
            "shape_type": "polygon"
        }

        self.create_json(shapes=[invalid_shape])

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(
            report.overall_status,
            CheckStatus.WARNING
        )

        self.assertEqual(
            report.polygon_issues[0].issue_type,
            "duplicate_vertices"
        )

        self.assertEqual(
            report.polygon_issues[0].status,
            CheckStatus.WARNING
        )

    def test_polygon_with_less_than_three_points(self):
        """少于三个顶点应判定为 FAIL。"""

        invalid_shape = {
            "label": "cell",
            "points": [
                [10, 10],
                [50, 10]
            ],
            "shape_type": "polygon"
        }

        self.create_json(shapes=[invalid_shape])

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(
            report.polygon_issues[0].issue_type,
            "insufficient_points"
        )

        self.assertEqual(
            report.polygon_shapes[0].status,
            CheckStatus.FAIL
        )

    def test_zero_area_polygon(self):
        """共线顶点构成的零面积 Polygon 应判定为 FAIL。"""

        invalid_shape = {
            "label": "cell",
            "points": [
                [10, 10],
                [30, 30],
                [50, 50]
            ],
            "shape_type": "polygon"
        }

        self.create_json(shapes=[invalid_shape])

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertTrue(
            any(
                issue.issue_type == "zero_area"
                and issue.status == CheckStatus.FAIL
                for issue in report.polygon_issues
            )
        )

    def test_non_polygon_shape_is_warning(self):
        """非 Polygon 对象应输出 WARNING。"""

        invalid_shape = {
            "label": "cell",
            "points": [
                [10, 10],
                [50, 50]
            ],
            "shape_type": "line"
        }

        self.create_json(shapes=[invalid_shape])

        report = self.checker.check(
            self.image_path,
            self.json_path,
            self.labels_path
        )

        self.assertEqual(
            report.polygon_issues[0].issue_type,
            "non_polygon_shape"
        )

        self.assertEqual(
            report.polygon_issues[0].status,
            CheckStatus.WARNING
        )

        self.assertEqual(
            report.polygon_shapes[0].shape_type,
            "line"
        )


if __name__ == "__main__":
    unittest.main()
