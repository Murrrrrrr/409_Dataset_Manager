import tempfile
import unittest

from pathlib import Path

from zftail.core.yolo_txt import (
    YOLOTXTError,
    load_yolo_txt,
    parse_yolo_txt_data,
)


class TestYOLOTXT(unittest.TestCase):

    def test_parse_detection(self):
        """测试 YOLO Detection 五列格式。"""

        annotation = parse_yolo_txt_data(
            "0 0.5 0.5 0.2 0.4"
        )

        self.assertEqual(
            annotation.annotation_type,
            "detection"
        )

        self.assertEqual(
            annotation.object_count,
            1
        )

        obj = annotation.objects[0]

        self.assertEqual(obj.class_id, 0)

        self.assertEqual(
            obj.bbox_center_xywh,
            (0.5, 0.5, 0.2, 0.4)
        )

        self.assertEqual(
            obj.bbox_xyxy,
            (0.4, 0.3, 0.6, 0.7)
        )

    def test_parse_detection_with_class_mapping(self):
        """测试数据集独立类别映射。"""

        annotation = parse_yolo_txt_data(
            "0 0.5 0.5 0.2 0.2\n"
            "1 0.3 0.3 0.1 0.1",
            class_id_map={
                "0": "vessel",
                "1": "cell",
            },
        )

        self.assertEqual(
            annotation.objects[0].class_name,
            "vessel"
        )

        self.assertEqual(
            annotation.objects[1].class_name,
            "cell"
        )

        self.assertEqual(
            annotation.class_name_counts,
            {
                "vessel": 1,
                "cell": 1,
            }
        )

    def test_parse_segmentation(self):
        """测试 YOLO Segmentation Polygon 格式。"""

        text = (
            "0 "
            "0.1 0.1 "
            "0.8 0.1 "
            "0.8 0.8 "
            "0.1 0.8"
        )

        annotation = parse_yolo_txt_data(text)

        self.assertEqual(
            annotation.annotation_type,
            "segmentation"
        )

        self.assertEqual(
            annotation.object_count,
            1
        )

        obj = annotation.objects[0]

        self.assertEqual(
            obj.point_count,
            4
        )

        self.assertEqual(
            obj.points,
            [
                (0.1, 0.1),
                (0.8, 0.1),
                (0.8, 0.8),
                (0.1, 0.8),
            ],
        )

        self.assertEqual(
            obj.bbox_xyxy,
            (0.1, 0.1, 0.8, 0.8)
        )

    def test_parse_uploaded_style_segmentation_line(self):
        """测试包含27个顶点的实际分割标注结构。"""

        text = (
            "0 0.060026 0.431189 0.100339 0.428409 "
            "0.151774 0.429799 0.240742 0.418678 "
            "0.372804 0.417288 0.496525 0.417288 "
            "0.614685 0.424238 0.643878 0.431189 "
            "0.749527 0.429799 0.856567 0.424238 "
            "0.891320 0.397826 0.955266 0.406167 "
            "0.999555 0.397309 0.999555 0.535448 "
            "0.924683 0.542399 0.870468 0.535448 "
            "0.771769 0.541009 0.688362 0.534058 "
            "0.670290 0.528498 0.581322 0.541009 "
            "0.493744 0.529888 0.425628 0.538228 "
            "0.324149 0.517377 0.180966 0.541009 "
            "0.061416 0.553520 0.000000 0.557090 "
            "0.000000 0.417288"
        )

        annotation = parse_yolo_txt_data(text)

        self.assertEqual(
            annotation.annotation_type,
            "segmentation"
        )

        self.assertEqual(
            annotation.object_count,
            1
        )

        self.assertEqual(
            annotation.objects[0].point_count,
            27
        )

        self.assertEqual(
            annotation.issues,
            []
        )

    def test_parse_multiple_objects(self):
        """测试一个 TXT 文件中包含多个标注对象。"""

        text = (
            "0 0.5 0.5 0.2 0.2\n"
            "1 0.3 0.3 0.1 0.1\n"
        )

        annotation = parse_yolo_txt_data(text)

        self.assertEqual(
            annotation.object_count,
            2
        )

        self.assertEqual(
            annotation.class_id_counts,
            {
                0: 1,
                1: 1,
            }
        )

    def test_infer_segmentation_with_many_points(self):
        """测试多顶点 Polygon 格式识别。"""

        text = (
            "0 "
            "0.1 0.1 "
            "0.2 0.1 "
            "0.3 0.2 "
            "0.2 0.3 "
            "0.1 0.2"
        )

        annotation = parse_yolo_txt_data(text)

        self.assertEqual(
            annotation.annotation_type,
            "segmentation"
        )

        self.assertEqual(
            annotation.objects[0].point_count,
            5
        )

    def test_pixel_coordinate_conversion(self):
        """测试归一化坐标到像素坐标的转换。"""

        annotation = parse_yolo_txt_data(
            "0 0.5 0.5 0.2 0.4"
        )

        obj = annotation.objects[0]

        actual = obj.to_pixel_bbox_xywh(
            1000,
            500,
        )

        expected = (
            400.0,
            150.0,
            200.0,
            200.0,
        )

        for actual_value, expected_value in zip(
            actual,
            expected,
        ):

            self.assertAlmostEqual(
                actual_value,
                expected_value,
            )

    def test_pixel_polygon_conversion(self):
        """测试 Polygon 坐标转换为像素坐标。"""

        annotation = parse_yolo_txt_data(
            "0 0.1 0.2 0.5 0.2 0.5 0.6"
        )

        obj = annotation.objects[0]

        self.assertEqual(
            obj.to_pixel_points(100, 200),
            [
                (10.0, 40.0),
                (50.0, 40.0),
                (50.0, 120.0),
            ],
        )

    def test_empty_detection_file(self):
        """测试显式指定格式的空标注文件。"""

        annotation = parse_yolo_txt_data(
            "",
            annotation_type="detection",
        )

        self.assertEqual(
            annotation.annotation_type,
            "detection"
        )

        self.assertTrue(annotation.is_empty)

        self.assertEqual(
            annotation.object_count,
            0
        )

    def test_empty_file_requires_annotation_type(self):
        """测试空 TXT 未指定格式时给出明确错误。"""

        with self.assertRaises(YOLOTXTError):

            parse_yolo_txt_data("")

    def test_mixed_formats_are_rejected(self):
        """测试同一 TXT 混合两种格式时拒绝解析。"""

        text = (
            "0 0.5 0.5 0.2 0.2\n"
            "0 0.1 0.1 0.8 0.1 0.8 0.8"
        )

        with self.assertRaises(YOLOTXTError):

            parse_yolo_txt_data(text)

    def test_invalid_column_count(self):
        """测试不符合两种 YOLO 格式的列数。"""

        with self.assertRaises(YOLOTXTError):

            parse_yolo_txt_data(
                "0 0.5 0.5 0.2"
            )

    def test_invalid_class_id(self):
        """测试非法类别 ID。"""

        with self.assertRaises(YOLOTXTError):

            parse_yolo_txt_data(
                "abc 0.5 0.5 0.2 0.2"
            )

    def test_negative_class_id(self):
        """测试负数类别 ID。"""

        with self.assertRaises(YOLOTXTError):

            parse_yolo_txt_data(
                "-1 0.5 0.5 0.2 0.2"
            )

    def test_non_numeric_coordinate(self):
        """测试非数字坐标。"""

        with self.assertRaises(YOLOTXTError):

            parse_yolo_txt_data(
                "0 0.5 abc 0.2 0.2"
            )

    def test_non_finite_coordinate(self):
        """测试 NaN 坐标。"""

        with self.assertRaises(YOLOTXTError):

            parse_yolo_txt_data(
                "0 nan 0.5 0.2 0.2"
            )

    def test_out_of_range_detection_is_recorded(self):
        """测试超出范围的 Detection 坐标。"""

        annotation = parse_yolo_txt_data(
            "0 1.2 0.5 0.2 0.2"
        )

        issue_codes = {
            issue.code
            for issue in annotation.issues
        }

        self.assertIn(
            "coordinate_out_of_range",
            issue_codes
        )

        self.assertIn(
            "bbox_out_of_bounds",
            issue_codes
        )

    def test_duplicate_polygon_points_are_recorded(self):
        """测试 Polygon 重复顶点问题。"""

        annotation = parse_yolo_txt_data(
            "0 0.1 0.1 0.8 0.1 "
            "0.8 0.8 0.1 0.1"
        )

        issue_codes = {
            issue.code
            for issue in annotation.issues
        }

        self.assertIn(
            "duplicate_polygon_points",
            issue_codes
        )

    def test_zero_area_polygon_is_recorded(self):
        """测试零面积 Polygon 问题。"""

        annotation = parse_yolo_txt_data(
            "0 0.1 0.1 0.2 0.2 0.3 0.3"
        )

        issue_codes = {
            issue.code
            for issue in annotation.issues
        }

        self.assertIn(
            "zero_area_polygon",
            issue_codes
        )

    def test_unmapped_class_id_is_recorded(self):
        """测试未映射的类别 ID。"""

        annotation = parse_yolo_txt_data(
            "2 0.5 0.5 0.2 0.2",
            class_id_map={
                "0": "vessel",
                "1": "cell",
            },
        )

        issue_codes = {
            issue.code
            for issue in annotation.issues
        }

        self.assertIn(
            "unmapped_class_id",
            issue_codes
        )

        self.assertIsNone(
            annotation.objects[0].class_name
        )

    def test_invalid_class_mapping(self):
        """测试非法类别映射。"""

        with self.assertRaises(YOLOTXTError):

            parse_yolo_txt_data(
                "0 0.5 0.5 0.2 0.2",
                class_id_map={
                    "zero": "vessel"
                },
            )

    def test_load_txt_file(self):
        """测试从磁盘读取 TXT 文件。"""

        with tempfile.TemporaryDirectory() as temp_dir:

            txt_path = Path(temp_dir) / "ZF001.txt"

            txt_path.write_text(
                "0 0.5 0.5 0.2 0.2",
                encoding="utf-8",
            )

            annotation = load_yolo_txt(
                txt_path,
                class_id_map={
                    0: "vessel"
                },
            )

            self.assertEqual(
                annotation.object_count,
                1
            )

            self.assertEqual(
                annotation.source_path,
                str(txt_path)
            )

            self.assertEqual(
                annotation.objects[0].class_name,
                "vessel"
            )

    def test_missing_txt_file(self):
        """测试不存在的 TXT 文件。"""

        with self.assertRaises(FileNotFoundError):

            load_yolo_txt(
                "not_exist.txt"
            )


if __name__ == "__main__":
    unittest.main()
