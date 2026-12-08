import json
import tempfile
import unittest

from pathlib import Path
from PIL import Image
from zftail.services.dataset_exporter import (
    DatasetExporter,
    DatasetExportError,
)

class TestDatasetExporter(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.image_folder = self.root / "images"
        self.output_folder = self.root / "output"

        self.image_folder.mkdir()

        self.labels_path = self.root / "labels.json"

        labels = {
            "classes": [
                {
                    "id": 0,
                    "name": "vessel",
                    "display_name": "血管"
                },
                {
                    "id": 1,
                    "name": "tissue_region",
                    "display_name": "组织结构"
                },
                {
                    "id": 2,
                    "name": "cell",
                    "display_name": "细胞"
                }
            ]
        }

        self.labels_path.write_text(
            json.dumps(labels, ensure_ascii=False),
            encoding="utf-8"
        )

        self.exporter = DatasetExporter(
            self.labels_path
        )

        # 创建测试图片
        self.image_path = self.image_folder / "ZF001.jpg"

        Image.new(
            "RGB",
            (100, 100),
            "white"
        ).save(self.image_path)

        self.valid_shape = {
            "label": "cell",
            "points": [
                [10, 20],
                [50, 20],
                [50, 60],
                [10, 60]
            ],
            "shape_type": "polygon"
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_json(self, shapes=None):

        data = {
            "version": "5.5.0",
            "flags": {},
            "shapes": (
                [self.valid_shape]
                if shapes is None
                else shapes
            ),
            "imagePath": "ZF001.jpg",
            "imageHeight": 100,
            "imageWidth": 100
        }

        json_path = self.image_folder / "ZF001.json"

        json_path.write_text(
            json.dumps(data),
            encoding="utf-8"
        )

        return json_path

    def test_export_basic(self):
        """测试基本 COCO 导出。"""

        self.create_json()

        result = self.exporter.export_dataset(
            self.image_folder,
            self.output_folder
        )

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 1)
        self.assertEqual(result["category_count"], 3)

        self.assertTrue(
            (self.output_folder / "instances.json").is_file()
        )

        self.assertTrue(
            (self.output_folder / "images" / "ZF001.jpg").is_file()
        )

    def test_coco_image_information(self):
        """测试 COCO 图片信息。"""

        self.create_json()

        self.exporter.export_dataset(
            self.image_folder,
            self.output_folder
        )

        data = json.loads(
            (self.output_folder / "instances.json").read_text(
                encoding="utf-8"
            )
        )

        image = data["images"][0]

        self.assertEqual(image["id"], 1)
        self.assertEqual(image["file_name"], "images/ZF001.jpg")
        self.assertEqual(image["width"], 100)
        self.assertEqual(image["height"], 100)

    def test_coco_segmentation(self):
        """测试 Polygon 转 segmentation。"""

        self.create_json()

        self.exporter.export_dataset(
            self.image_folder,
            self.output_folder
        )

        data = json.loads(
            (self.output_folder / "instances.json").read_text(
                encoding="utf-8"
            )
        )

        annotation = data["annotations"][0]

        self.assertEqual(
            annotation["segmentation"],
            [[
                10.0, 20.0,
                50.0, 20.0,
                50.0, 60.0,
                10.0, 60.0
            ]]
        )

    def test_coco_bbox_and_area(self):
        """测试 Bounding Box 和面积计算。"""

        self.create_json()

        self.exporter.export_dataset(
            self.image_folder,
            self.output_folder
        )

        data = json.loads(
            (self.output_folder / "instances.json").read_text(
                encoding="utf-8"
            )
        )

        annotation = data["annotations"][0]

        self.assertEqual(
            annotation["bbox"],
            [10.0, 20.0, 40.0, 40.0]
        )

        self.assertEqual(
            annotation["area"],
            1600.0
        )

    def test_category_mapping(self):
        """测试类别 ID 映射。"""

        self.create_json()

        self.exporter.export_dataset(
            self.image_folder,
            self.output_folder
        )

        data = json.loads(
            (self.output_folder / "instances.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            data["categories"][0]["id"],
            1
        )

        self.assertEqual(
            data["categories"][2]["id"],
            3
        )

        self.assertEqual(
            data["annotations"][0]["category_id"],
            3
        )

    def test_empty_annotation(self):
        """测试空标注图片。"""

        self.create_json(shapes=[])

        result = self.exporter.export_dataset(
            self.image_folder,
            self.output_folder
        )

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 0)

    def test_unannotated_image_skipped(self):
        """测试默认跳过没有 JSON 的图片。"""

        result = self.exporter.export_dataset(
            self.image_folder,
            self.output_folder
        )

        self.assertEqual(result["image_count"], 0)
        self.assertEqual(result["skipped_images"], 1)

    def test_unannotated_image_included(self):
        """测试允许导出没有 JSON 的图片。"""

        result = self.exporter.export_dataset(
            self.image_folder,
            self.output_folder,
            include_unannotated=True
        )

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 0)

    def test_unknown_category(self):
        """测试未定义类别。"""

        invalid_shape = {
            "label": "unknown",
            "points": [
                [10, 10],
                [50, 10],
                [50, 50]
            ],
            "shape_type": "polygon"
        }

        self.create_json(shapes=[invalid_shape])

        with self.assertRaises(DatasetExportError):

            self.exporter.export_dataset(
                self.image_folder,
                self.output_folder
            )

    def test_polygon_out_of_bounds(self):
        """测试越界 Polygon。"""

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

        with self.assertRaises(DatasetExportError):

            self.exporter.export_dataset(
                self.image_folder,
                self.output_folder
            )

    def test_unsupported_shape(self):
        """测试不支持的 Shape 类型。"""

        invalid_shape = {
            "label": "cell",
            "points": [
                [10, 10],
                [50, 50]
            ],
            "shape_type": "rectangle"
        }

        self.create_json(shapes=[invalid_shape])

        with self.assertRaises(DatasetExportError):

            self.exporter.export_dataset(
                self.image_folder,
                self.output_folder
            )


if __name__ == "__main__":
    unittest.main()