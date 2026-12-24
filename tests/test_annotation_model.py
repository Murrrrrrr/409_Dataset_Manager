import unittest

from zftail.core.annotation import (
    AnnotationModelError,
    from_labelme_annotation,
    from_yolo_annotation,
    normalize_annotation,
)

from zftail.core.labelme_json import (
    parse_labelme_data,
)

from zftail.core.yolo_txt import (
    parse_yolo_txt_data,
)


class TestUnifiedAnnotation(unittest.TestCase):

    def setUp(self):
        """准备 LabelMe 测试数据。"""

        self.labelme_data = {
            "version": "5.5.0",
            "flags": {},
            "imagePath": "ZF001.jpg",
            "imageWidth": 1000,
            "imageHeight": 500,
            "shapes": [
                {
                    "label": "vessel",
                    "points": [
                        [100, 100],
                        [300, 100],
                        [300, 250],
                        [100, 250],
                    ],
                    "shape_type": "polygon",
                    "group_id": None,
                    "flags": {},
                },
                {
                    "label": "cell",
                    "points": [
                        [400, 100],
                        [500, 200],
                    ],
                    "shape_type": "rectangle",
                    "group_id": None,
                    "flags": {},
                },
            ],
        }

    def assert_tuple_almost_equal(
        self,
        actual,
        expected,
        places=7,
    ):
        """比较两个元组，允许极小的浮点数误差。"""

        self.assertEqual(
            len(actual),
            len(expected),
        )

        for actual_value, expected_value in zip(
            actual,
            expected,
        ):

            self.assertAlmostEqual(
                actual_value,
                expected_value,
                places=places,
            )

    def test_convert_labelme_annotation(self):
        """测试 LabelMe 转换。"""

        original = parse_labelme_data(
            self.labelme_data
        )

        annotation = from_labelme_annotation(
            original
        )

        self.assertEqual(
            annotation.source_format,
            "labelme_json",
        )

        self.assertEqual(
            annotation.annotation_type,
            "labelme",
        )

        self.assertEqual(
            annotation.object_count,
            2,
        )

        self.assertEqual(
            annotation.image_width,
            1000,
        )

        self.assertEqual(
            annotation.image_height,
            500,
        )

        self.assertEqual(
            annotation.coordinate_space,
            "pixel",
        )

    def test_labelme_polygon_points(self):
        """测试 LabelMe Polygon 坐标保持不变。"""

        original = parse_labelme_data(
            self.labelme_data
        )

        annotation = from_labelme_annotation(
            original
        )

        obj = annotation.objects[0]

        self.assertEqual(
            obj.label,
            "vessel",
        )

        self.assertEqual(
            obj.geometry_type,
            "polygon",
        )

        self.assertEqual(
            obj.point_count,
            4,
        )

        self.assertEqual(
            obj.points[0],
            (100.0, 100.0),
        )

        self.assertEqual(
            obj.bbox_xywh,
            (100.0, 100.0, 200.0, 150.0),
        )

    def test_labelme_rectangle(self):
        """测试 LabelMe 矩形标注转换。"""

        original = parse_labelme_data(
            self.labelme_data
        )

        annotation = from_labelme_annotation(
            original
        )

        obj = annotation.objects[1]

        self.assertEqual(
            obj.label,
            "cell",
        )

        self.assertEqual(
            obj.geometry_type,
            "bbox",
        )

        self.assertEqual(
            obj.bbox_xywh,
            (400.0, 100.0, 100.0, 100.0),
        )

    def test_labelme_class_counts(self):
        """测试统一类别统计。"""

        original = parse_labelme_data(
            self.labelme_data
        )

        annotation = from_labelme_annotation(
            original
        )

        self.assertEqual(
            annotation.class_counts,
            {
                "vessel": 1,
                "cell": 1,
            },
        )

    def test_convert_yolo_detection(self):
        """测试 YOLO Detection 转换为像素 Bounding Box。"""

        original = parse_yolo_txt_data(
            "0 0.5 0.5 0.2 0.4",
            class_id_map={
                "0": "vessel",
            },
        )

        annotation = from_yolo_annotation(
            original,
            image_width=1000,
            image_height=500,
            image_path="ZF001.jpg",
        )

        self.assertEqual(
            annotation.source_format,
            "yolo_detection",
        )

        self.assertEqual(
            annotation.annotation_type,
            "detection",
        )

        obj = annotation.objects[0]

        self.assertEqual(
            obj.class_id,
            0,
        )

        self.assertEqual(
            obj.label,
            "vessel",
        )

        self.assertEqual(
            obj.geometry_type,
            "bbox",
        )

        # 浮点数计算结果使用近似比较
        self.assert_tuple_almost_equal(
            obj.bbox_xywh,
            (400.0, 150.0, 200.0, 200.0),
        )

        self.assert_tuple_almost_equal(
            obj.bbox_xyxy,
            (400.0, 150.0, 600.0, 350.0),
        )

        self.assertEqual(
            annotation.image_path,
            "ZF001.jpg",
        )

    def test_convert_yolo_segmentation(self):
        """测试 YOLO Segmentation 转换为像素 Polygon。"""

        original = parse_yolo_txt_data(
            "0 0.1 0.1 0.8 0.1 0.8 0.8",
            class_id_map={
                "0": "vessel",
            },
        )

        annotation = from_yolo_annotation(
            original,
            image_width=100,
            image_height=200,
        )

        self.assertEqual(
            annotation.source_format,
            "yolo_segmentation",
        )

        self.assertEqual(
            annotation.annotation_type,
            "segmentation",
        )

        obj = annotation.objects[0]

        self.assertEqual(
            obj.geometry_type,
            "polygon",
        )

        self.assertEqual(
            obj.point_count,
            3,
        )

        self.assertEqual(
            obj.points,
            [
                (10.0, 20.0),
                (80.0, 20.0),
                (80.0, 160.0),
            ],
        )

        self.assertEqual(
            obj.bbox_xywh,
            (10.0, 20.0, 70.0, 140.0),
        )

    def test_unmapped_class_is_preserved(self):
        """测试未映射类别仍保留原始 ID。"""

        original = parse_yolo_txt_data(
            "5 0.5 0.5 0.2 0.2",
            class_id_map={
                "0": "vessel",
            },
        )

        annotation = from_yolo_annotation(
            original,
            image_width=1000,
            image_height=500,
        )

        obj = annotation.objects[0]

        self.assertEqual(
            obj.class_id,
            5,
        )

        self.assertIsNone(
            obj.label,
        )

        self.assertEqual(
            annotation.class_id_counts,
            {
                5: 1,
            },
        )

        self.assertTrue(
            annotation.has_errors,
        )

    def test_yolo_issues_are_preserved(self):
        """测试 YOLO 几何异常传递。"""

        original = parse_yolo_txt_data(
            "0 1.2 0.5 0.2 0.2",
            class_id_map={
                "0": "vessel",
            },
        )

        annotation = from_yolo_annotation(
            original,
            image_width=1000,
            image_height=500,
        )

        self.assertGreater(
            annotation.issue_count,
            0,
        )

        self.assertTrue(
            annotation.has_errors,
        )

        self.assertTrue(
            any(
                issue.shape_index == 1
                for issue in annotation.issues
            )
        )

    def test_normalize_labelme_entry(self):
        """测试统一入口处理 LabelMe。"""

        original = parse_labelme_data(
            self.labelme_data
        )

        annotation = normalize_annotation(
            original
        )

        self.assertEqual(
            annotation.source_format,
            "labelme_json",
        )

    def test_normalize_yolo_entry(self):
        """测试统一入口处理 YOLO。"""

        original = parse_yolo_txt_data(
            "0 0.5 0.5 0.2 0.2"
        )

        annotation = normalize_annotation(
            original,
            image_width=1000,
            image_height=500,
        )

        self.assertEqual(
            annotation.source_format,
            "yolo_detection",
        )

        self.assertEqual(
            annotation.object_count,
            1,
        )

    def test_yolo_requires_image_size(self):
        """测试 YOLO 转换必须提供图片尺寸。"""

        original = parse_yolo_txt_data(
            "0 0.5 0.5 0.2 0.2"
        )

        with self.assertRaises(
            AnnotationModelError
        ):

            normalize_annotation(
                original
            )

    def test_invalid_image_size(self):
        """测试非法图片尺寸。"""

        original = parse_yolo_txt_data(
            "0 0.5 0.5 0.2 0.2"
        )

        with self.assertRaises(
            AnnotationModelError
        ):

            from_yolo_annotation(
                original,
                image_width=0,
                image_height=500,
            )

    def test_empty_annotation(self):
        """测试空标注文件转换。"""

        original = parse_yolo_txt_data(
            "",
            annotation_type="detection",
        )

        annotation = from_yolo_annotation(
            original,
            image_width=1000,
            image_height=500,
        )

        self.assertTrue(
            annotation.is_empty
        )

        self.assertEqual(
            annotation.object_count,
            0,
        )

        self.assertEqual(
            annotation.class_counts,
            {},
        )

    def test_unsupported_annotation(self):
        """测试不支持的数据类型。"""

        with self.assertRaises(
            AnnotationModelError
        ):

            normalize_annotation(
                {"invalid": "data"}
            )


if __name__ == "__main__":
    unittest.main()