import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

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
        self.labelme_folder = self.root / "annotations" / "labelme"
        self.detection_folder = self.root / "annotations" / "detection"
        self.segmentation_folder = self.root / "annotations" / "segmentation"
        self.output_folder = self.root / "output"

        for folder in (
            self.image_folder,
            self.labelme_folder,
            self.detection_folder,
            self.segmentation_folder,
        ):
            folder.mkdir(parents=True, exist_ok=True)

        self.labels_path = self.root / "labels.json"
        self.category_library_path = self.root / "category_library.json"

        # 全局类别库
        category_library = {
            "schema_version": 1,
            "library_version": "1.0",
            "categories": [
                {
                    "key": "vessel",
                    "display_name": "血管",
                    "supercategory": "anatomical_structure"
                },
                {
                    "key": "tissue_region",
                    "display_name": "组织区域",
                    "supercategory": "anatomical_structure"
                },
                {
                    "key": "red_blood_cell",
                    "display_name": "红细胞",
                    "supercategory": "blood_component"
                },
                {
                    "key": "white_blood_cell",
                    "display_name": "白细胞",
                    "supercategory": "blood_component"
                },
                {
                    "key": "platelet",
                    "display_name": "血小板",
                    "supercategory": "blood_component"
                },
                {
                    "key": "cell",
                    "display_name": "历史通用细胞类别",
                    "supercategory": "legacy",
                    "legacy": True,
                    "mapping_required": True
                }
            ]
        }

        # 当前数据集独立类别映射
        # 特意使用不同的 YOLO ID 和 COCO ID，
        # 验证程序不会错误地使用 class_id + 1。
        dataset_config = {
            "schema_version": 1,
            "dataset": {
                "name": "test_dataset",
                "display_name": "测试数据集",
                "category_library_version": "1.0"
            },
            "classes": [
                {
                    "yolo_id": 4,
                    "coco_id": 10,
                    "category_key": "vessel",
                    "labelme_labels": ["vessel"]
                },
                {
                    "yolo_id": 2,
                    "coco_id": 20,
                    "category_key": "tissue_region",
                    "labelme_labels": ["tissue_region"]
                },
                {
                    "yolo_id": 7,
                    "coco_id": 30,
                    "category_key": "red_blood_cell",
                    "labelme_labels": ["red_blood_cell"]
                },
                {
                    "yolo_id": 3,
                    "coco_id": 40,
                    "category_key": "white_blood_cell",
                    "labelme_labels": ["white_blood_cell"]
                },
                {
                    "yolo_id": 5,
                    "coco_id": 50,
                    "category_key": "platelet",
                    "labelme_labels": ["platelet"]
                }
            ]
        }

        self.labels_path.write_text(
            json.dumps(dataset_config, ensure_ascii=False),
            encoding="utf-8"
        )

        self.category_library_path.write_text(
            json.dumps(category_library, ensure_ascii=False),
            encoding="utf-8"
        )

        self.exporter = DatasetExporter(
            self.labels_path,
            self.category_library_path
        )

        self.image_path = self.create_image()

        self.valid_polygon = {
            "label": "red_blood_cell",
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

    def create_image(self, filename="ZF001.jpg", size=(100, 100)):

        image_path = self.image_folder / filename

        Image.new(
            "RGB",
            size,
            "white"
        ).save(image_path)

        return image_path

    def create_labelme_json(
        self,
        shapes=None,
        filename="ZF001.json",
        image_name="ZF001.jpg",
        width=100,
        height=100,
        folder=None
    ):

        target_folder = folder or self.labelme_folder
        target_folder.mkdir(parents=True, exist_ok=True)

        data = {
            "version": "5.5.0",
            "flags": {},
            "shapes": (
                [self.valid_polygon]
                if shapes is None
                else shapes
            ),
            "imagePath": image_name,
            "imageHeight": height,
            "imageWidth": width
        }

        json_path = target_folder / filename

        json_path.write_text(
            json.dumps(data, ensure_ascii=False),
            encoding="utf-8"
        )

        return json_path

    def read_coco(self):

        return json.loads(
            (self.output_folder / "instances.json").read_text(
                encoding="utf-8"
            )
        )

    def export_data(
        self,
        annotation_folder=None,
        annotation_format="labelme_json",
        **kwargs
    ):

        if annotation_folder is None:

            annotation_folder = {
                "labelme_json": self.labelme_folder,
                "yolo_detection": self.detection_folder,
                "yolo_segmentation": self.segmentation_folder
            }[annotation_format]

        return self.exporter.export_dataset(
            self.image_folder,
            self.output_folder,
            annotation_folder,
            annotation_format=annotation_format,
            **kwargs
        )

    # --------------------------------------------------
    # 1. LabelMe JSON 测试
    # --------------------------------------------------

    def test_labelme_polygon_export_from_separate_folder(self):

        self.create_labelme_json()

        result = self.export_data()
        data = self.read_coco()

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 1)
        self.assertEqual(result["category_count"], 5)

        self.assertEqual(
            data["images"][0]["file_name"],
            "images/ZF001.jpg"
        )

        self.assertEqual(data["images"][0]["width"], 100)
        self.assertEqual(data["images"][0]["height"], 100)

        self.assertTrue(
            (self.output_folder / "images" / "ZF001.jpg").is_file()
        )

        annotation = data["annotations"][0]

        self.assertEqual(annotation["category_id"], 30)

        self.assertEqual(
            annotation["segmentation"],
            [[
                10.0, 20.0,
                50.0, 20.0,
                50.0, 60.0,
                10.0, 60.0
            ]]
        )

        self.assertEqual(
            annotation["bbox"],
            [10.0, 20.0, 40.0, 40.0]
        )

        self.assertEqual(annotation["area"], 1600.0)

    def test_category_ids_use_explicit_coco_id(self):

        self.create_labelme_json()
        self.export_data()

        data = self.read_coco()

        self.assertEqual(
            [item["id"] for item in data["categories"]],
            [10, 20, 30, 40, 50]
        )

        self.assertEqual(
            data["annotations"][0]["category_id"],
            30
        )

    def test_labelme_rectangle_converts_to_polygon(self):

        rectangle = {
            "label": "vessel",
            "points": [
                [20, 30],
                [60, 70]
            ],
            "shape_type": "rectangle"
        }

        self.create_labelme_json(shapes=[rectangle])

        self.export_data()

        annotation = self.read_coco()["annotations"][0]

        self.assertEqual(annotation["category_id"], 10)

        self.assertEqual(
            annotation["bbox"],
            [20.0, 30.0, 40.0, 40.0]
        )

        self.assertEqual(
            annotation["segmentation"],
            [[
                20.0, 30.0,
                60.0, 30.0,
                60.0, 70.0,
                20.0, 70.0
            ]]
        )

        self.assertEqual(annotation["area"], 1600.0)

    # --------------------------------------------------
    # 2. YOLO Detection 测试
    # --------------------------------------------------

    def test_yolo_detection_export(self):

        (self.detection_folder / "ZF001.txt").write_text(
            "7 0.5 0.5 0.4 0.4\n",
            encoding="utf-8"
        )

        result = self.export_data(
            annotation_format="yolo_detection"
        )

        annotation = self.read_coco()["annotations"][0]

        self.assertEqual(result["annotation_count"], 1)
        self.assertEqual(annotation["category_id"], 30)

        self.assertEqual(
            annotation["bbox"],
            [30.0, 30.0, 40.0, 40.0]
        )

        self.assertEqual(annotation["segmentation"], [])
        self.assertEqual(annotation["area"], 1600.0)

    def test_empty_yolo_detection_file_is_valid(self):

        (self.detection_folder / "ZF001.txt").write_text(
            "",
            encoding="utf-8"
        )

        result = self.export_data(
            annotation_format="yolo_detection"
        )

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 0)

    def test_unmapped_yolo_id_skips_only_that_object(self):

        (self.detection_folder / "ZF001.txt").write_text(
            "99 0.5 0.5 0.2 0.2\n",
            encoding="utf-8"
        )

        result = self.export_data(
            annotation_format="yolo_detection"
        )

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 0)
        self.assertEqual(result["skipped_annotations"], 1)

    # --------------------------------------------------
    # 3. YOLO Segmentation 测试
    # --------------------------------------------------

    def test_yolo_segmentation_export(self):

        (self.segmentation_folder / "ZF001.txt").write_text(
            "4 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6\n",
            encoding="utf-8"
        )

        result = self.export_data(
            annotation_format="yolo_segmentation"
        )

        annotation = self.read_coco()["annotations"][0]

        self.assertEqual(result["annotation_count"], 1)
        self.assertEqual(annotation["category_id"], 10)

        self.assertEqual(
            annotation["segmentation"],
            [[
                10.0, 20.0,
                50.0, 20.0,
                50.0, 60.0,
                10.0, 60.0
            ]]
        )

        self.assertEqual(
            annotation["bbox"],
            [10.0, 20.0, 40.0, 40.0]
        )

        self.assertEqual(annotation["area"], 1600.0)

    # --------------------------------------------------
    # 4. 图片和标注匹配测试
    # --------------------------------------------------

    def test_missing_annotation_is_skipped_by_default(self):

        result = self.export_data()

        self.assertEqual(result["image_count"], 0)
        self.assertEqual(result["skipped_images"], 1)

    def test_unannotated_image_can_be_included(self):

        result = self.export_data(
            include_unannotated=True
        )

        data = self.read_coco()

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 0)
        self.assertEqual(data["annotations"], [])

    def test_orphan_annotation_file_is_reported(self):

        self.create_labelme_json(
            filename="ZF999.json",
            image_name="ZF999.jpg"
        )

        result = self.export_data()

        self.assertEqual(
            result["orphan_annotation_files"],
            1
        )

        self.assertEqual(result["image_count"], 0)

    def test_duplicate_annotation_match_skips_image(self):

        json_path = self.create_labelme_json()

        original_builder = self.exporter._build_file_index

        def duplicate_index(folder, extensions):

            index = original_builder(folder, extensions)

            if folder == self.labelme_folder:
                index["zf001"] = [
                    json_path,
                    json_path
                ]

            return index

        with patch.object(
            self.exporter,
            "_build_file_index",
            side_effect=duplicate_index
        ):

            result = self.export_data()

        self.assertEqual(result["image_count"], 0)
        self.assertEqual(result["invalid_annotations"], 2)
        self.assertEqual(result["skipped_images"], 1)

    # --------------------------------------------------
    # 5. 异常文件测试
    # --------------------------------------------------

    def test_invalid_json_skips_corresponding_image(self):

        (self.labelme_folder / "ZF001.json").write_text(
            "{invalid json",
            encoding="utf-8"
        )

        result = self.export_data()

        self.assertEqual(result["image_count"], 0)
        self.assertEqual(result["invalid_annotations"], 1)
        self.assertEqual(result["skipped_images"], 1)

    def test_invalid_yolo_txt_skips_corresponding_image(self):

        (self.detection_folder / "ZF001.txt").write_text(
            "not a valid yolo row",
            encoding="utf-8"
        )

        result = self.export_data(
            annotation_format="yolo_detection"
        )

        self.assertEqual(result["image_count"], 0)
        self.assertEqual(result["invalid_annotations"], 1)
        self.assertEqual(result["skipped_images"], 1)

    def test_labelme_image_dimension_mismatch_skips_image(self):

        self.create_labelme_json(
            width=99,
            height=100
        )

        result = self.export_data()

        self.assertEqual(result["image_count"], 0)
        self.assertEqual(result["invalid_annotations"], 1)

    def test_unknown_labelme_category_skips_only_that_object(self):

        unknown = {
            "label": "unknown_label",
            "points": [
                [5, 5],
                [15, 5],
                [15, 15]
            ],
            "shape_type": "polygon"
        }

        self.create_labelme_json(
            shapes=[
                self.valid_polygon,
                unknown
            ]
        )

        result = self.export_data()

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 1)
        self.assertEqual(result["skipped_annotations"], 1)

    def test_out_of_bounds_polygon_skips_only_that_object(self):

        invalid = {
            "label": "red_blood_cell",
            "points": [
                [10, 10],
                [120, 10],
                [50, 50]
            ],
            "shape_type": "polygon"
        }

        self.create_labelme_json(
            shapes=[
                self.valid_polygon,
                invalid
            ]
        )

        result = self.export_data()

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 1)
        self.assertEqual(result["skipped_annotations"], 1)

    def test_legacy_cell_label_is_not_automatically_mapped_to_white_blood_cell(self):

        legacy_shape = {
            "label": "cell",
            "points": [
                [10, 20],
                [50, 20],
                [50, 60]
            ],
            "shape_type": "polygon"
        }

        self.create_labelme_json(
            shapes=[legacy_shape]
        )

        result = self.export_data()

        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["annotation_count"], 0)
        self.assertEqual(result["skipped_annotations"], 1)

    # --------------------------------------------------
    # 6. 配置与输出测试
    # --------------------------------------------------

    def test_copy_images_false_does_not_copy_image(self):

        self.create_labelme_json()

        self.export_data(
            copy_images=False
        )

        data = self.read_coco()

        self.assertEqual(
            data["images"][0]["file_name"],
            "ZF001.jpg"
        )

        self.assertFalse(
            (self.output_folder / "images").exists()
        )

    def test_missing_dataset_mapping_is_rejected(self):

        bad_config_path = self.root / "bad_labels.json"

        bad_config_path.write_text(
            json.dumps({
                "classes": [
                    {
                        "category_key": "vessel",
                        "yolo_id": 0
                    }
                ]
            }),
            encoding="utf-8"
        )

        with self.assertRaises(DatasetExportError):

            DatasetExporter(
                bad_config_path,
                self.category_library_path
            )


if __name__ == "__main__":
    unittest.main()
