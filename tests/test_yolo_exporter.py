"""YOLO 导出服务单元测试，不读写真实显微图像或项目配置。"""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from zftail.core.yolo_txt import load_yolo_txt
from zftail.services.dataset_splitter import DatasetSplitter, file_hash
from zftail.services.yolo_exporter import YOLOExporter, YOLOExportError


class YOLOExporterTests(unittest.TestCase):

    CLASSES = {
        0: "vessel",
        1: "tissue_region",
        2: "red_blood_cell",
        3: "white_blood_cell",
        4: "platelet",
    }

    RATIOS = {"train": 70, "val": 20, "test": 10}
    SPLITS = ("train", "val", "test")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

        self.images = self.root / "image"
        self.annotations = self.root / "annotations"
        self.configs = self.root / "configs"

        for folder in (
            self.images,
            self.annotations,
            self.configs,
        ):
            folder.mkdir()

        self.labels = self.configs / "labels.json"
        self.library = self.configs / "category_library.json"
        self.splitter = DatasetSplitter()
        self.exporter = YOLOExporter()
        self.output = self.root / "yolo_output"

        aliases = {
            "red_blood_cell": ["red_blood_cell", "rbc"],
            "white_blood_cell": ["white_blood_cell", "wbc"],
            "platelet": ["platelet", "plt"],
        }

        self.write_json(self.labels, {
            "schema_version": 1,

            "dataset": {
                "category_library_version": "1.0"
            },

            "classes": [
                {
                    "category_key": key,
                    "yolo_id": i,
                    "coco_id": i + 1,
                    "labelme_labels": aliases.get(key, [key]),
                }
                for i, key in self.CLASSES.items()
            ],
        })

        self.write_json(self.library, {
            "schema_version": 1,

            "library_version": "1.0",

            "categories": [
                {
                    "key": key,
                    "display_name": key,
                }
                for key in self.CLASSES.values()
            ] + [{
                "key": "cell",
                "display_name": "历史通用细胞类别",
                "legacy": True,
                "mapping_required": True,
            }],
        })

        for i in range(10):

            name = f"img_{i:02d}"

            Image.new(
                "RGB",
                (100, 80),
                (i * 20, 40, 60),
            ).save(
                self.images / f"{name}.png"
            )

            self.write_json(
                self.annotations / f"{name}.json",
                {
                    "imagePath": f"{name}.png",

                    "imageWidth": 100,

                    "imageHeight": 80,

                    "shapes": [] if i == 0 else [{
                        "label": "rbc",
                        "shape_type": "polygon",
                        "points": [
                            [10, 10],
                            [30, 10],
                            [30, 30],
                            [10, 30],
                        ],
                    }],
                },
            )

    @staticmethod
    def write_json(path, data):

        path.write_text(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def read_json(path):

        return json.loads(
            path.read_text(encoding="utf-8")
        )

    def update_shape(self, index, **changes):

        path = (
            self.annotations / f"img_{index:02d}.json"
        )

        data = self.read_json(path)

        data["shapes"][0].update(changes)

        self.write_json(path, data)

    def make_split(
        self,
        fmt="labelme_json",
        **kwargs,
    ):

        args = {
            "image_folder": self.images,

            "annotation_folder": self.annotations,

            "annotation_format": fmt,

            "ratios": self.RATIOS,

            "seed": 42,

            "labels_path": self.labels,

            "category_library_path": self.library,
        }

        args.update(kwargs)

        plan = self.splitter.build_plan(**args)

        return self.splitter.execute_plan(
            plan,
            self.root / "split",
        )

    def make_yolo_split(self, fmt):

        folder = self.root / "source_labels"

        folder.mkdir()

        line = (
            "2 0.2 0.25 0.2 0.25"
            if fmt == "yolo_detection"
            else "2 0.1 0.125 0.3 0.125 0.3 0.375 0.1 0.375"
        )

        for i in range(10):

            (
                folder / f"img_{i:02d}.txt"
            ).write_text(
                "" if i == 0 else line + "\n",
                encoding="utf-8",
            )

        return self.make_split(
            fmt,
            annotation_folder=folder,
        )

    def make_group_split(self):

        csv_path = self.root / "groups.csv"

        with csv_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "image_name",
                "group_id",
            ])

            for i in range(10):

                writer.writerow([
                    f"img_{i:02d}.png",
                    f"fish_{i // 2}",
                ])

        return self.make_split(
            mode="group",
            group_csv=csv_path,
        )

    def export(
        self,
        manifest,
        target="yolo_detection",
        **kwargs,
    ):

        report_path = self.exporter.export_dataset(
            manifest,
            self.output,
            target,
            **kwargs,
        )

        self.assertEqual(
            report_path,
            self.output / "metadata" / "export_report.json",
        )

        report = self.read_json(report_path)

        self.assertEqual(
            report["status"],
            "SUCCESS",
        )

        return report

    def assert_failed(
        self,
        manifest,
        target="yolo_detection",
        **kwargs,
    ):

        with self.assertRaises(
            YOLOExportError
        ) as context:

            self.exporter.export_dataset(
                manifest,
                self.output,
                target,
                **kwargs,
            )

        self.assertFalse(
            self.output.exists()
        )

        path = context.exception.report_path

        self.assertIsNotNone(path)

        self.assertTrue(path.is_file())

        report = self.read_json(path)

        self.assertEqual(
            report["status"],
            "FAILED",
        )

        self.assertFalse(
            list(self.root.glob(".yolo-export-*"))
        )

        return report

    def assert_conversion(
        self,
        manifest,
        target,
    ):

        report = self.export(
            manifest,
            target,
        )

        original = self.read_json(manifest)

        self.assertEqual(
            len(report["items"]),
            10,
        )

        self.assertEqual(
            sum(
                row["object_count"]
                for row in report["items"]
            ),
            9,
        )

        self.assertEqual(
            {
                Path(row["image"]).name: row["split"]
                for row in report["items"]
            },
            {
                Path(row["image"]).name: row["split"]
                for row in original["items"]
            },
        )

        for row in report["items"]:

            image = self.output / row["image"]

            label = self.output / row["label"]

            self.assertTrue(image.is_file())

            self.assertTrue(label.is_file())

            self.assertEqual(
                file_hash(image),
                row["image_sha256"],
            )

            self.assertEqual(
                file_hash(label),
                row["label_sha256"],
            )

            parsed = load_yolo_txt(
                label,
                annotation_type=target.removeprefix("yolo_"),
                class_id_map=self.CLASSES,
            )

            self.assertFalse(
                any(
                    issue.severity == "ERROR"
                    for issue in parsed.issues
                ),
                parsed.issues,
            )

            self.assertEqual(
                parsed.object_count,
                row["object_count"],
            )

            if row["object_count"] == 0:

                self.assertEqual(
                    label.read_text(encoding="utf-8"),
                    "",
                )

                continue

            obj = parsed.objects[0]

            self.assertEqual(
                obj.class_id,
                2,
            )

            if target == "yolo_detection":

                for actual, expected in zip(
                    obj.bbox_center_xywh,
                    (0.2, 0.25, 0.2, 0.25),
                ):

                    self.assertAlmostEqual(
                        actual,
                        expected,
                    )

            else:

                points = [
                    (0.1, 0.125),
                    (0.3, 0.125),
                    (0.3, 0.375),
                    (0.1, 0.375),
                ]

                self.assertEqual(
                    len(obj.points),
                    4,
                )

                for actual, expected in zip(
                    obj.points,
                    points,
                ):

                    self.assertAlmostEqual(
                        actual[0],
                        expected[0],
                    )

                    self.assertAlmostEqual(
                        actual[1],
                        expected[1],
                    )

        return report

    def test_labelme_to_detection(self):

        self.assert_conversion(
            self.make_split(),
            "yolo_detection",
        )

    def test_labelme_to_segmentation(self):

        self.assert_conversion(
            self.make_split(),
            "yolo_segmentation",
        )

    def test_yolo_detection_to_detection(self):

        self.assert_conversion(
            self.make_yolo_split("yolo_detection"),
            "yolo_detection",
        )

    def test_yolo_segmentation_to_segmentation(self):

        self.assert_conversion(
            self.make_yolo_split("yolo_segmentation"),
            "yolo_segmentation",
        )

    def test_yolo_segmentation_to_detection(self):

        self.assert_conversion(
            self.make_yolo_split("yolo_segmentation"),
            "yolo_detection",
        )

    def test_rectangle_to_detection(self):

        self.update_shape(
            1,
            shape_type="rectangle",
            points=[
                [10, 10],
                [30, 30],
            ],
        )

        self.assert_conversion(
            self.make_split(),
            "yolo_detection",
        )

    def test_rectangle_to_segmentation_rejected(self):

        self.update_shape(
            1,
            shape_type="rectangle",
            points=[
                [10, 10],
                [30, 30],
            ],
        )

        report = self.assert_failed(
            self.make_split(),
            "yolo_segmentation",
        )

        self.assertTrue(
            any(
                "Polygon" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_detection_to_segmentation_rejected(self):

        report = self.assert_failed(
            self.make_yolo_split("yolo_detection"),
            "yolo_segmentation",
        )

        self.assertIn(
            "真实轮廓",
            report["fatal_error"],
        )

    def test_aliases_and_class_ids(self):

        for i, label in enumerate(
            [
                "vessel",
                "tissue_region",
                "rbc",
                "wbc",
                "plt",
            ],
            1,
        ):

            self.update_shape(
                i,
                label=label,
            )

        report = self.export(
            self.make_split()
        )

        self.assertEqual(
            {
                int(i): key
                for i, key in report["classes"].items()
            },
            self.CLASSES,
        )

        for i in range(1, 6):

            row = next(
                x for x in report["items"]
                if Path(x["image"]).stem == f"img_{i:02d}"
            )

            label = self.output / row["label"]

            self.assertEqual(
                int(
                    label.read_text(
                        encoding="utf-8"
                    ).split()[0]
                ),
                i - 1,
            )

    def test_unmapped_legacy_class_rejected(self):

        self.update_shape(
            1,
            label="cell",
        )

        report = self.assert_failed(
            self.make_split()
        )

        self.assertTrue(
            any(
                "cell" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_non_contiguous_class_ids_rejected(self):

        cfg = self.read_json(self.labels)

        cfg["classes"][-1]["yolo_id"] = 6

        self.write_json(
            self.labels,
            cfg,
        )

        report = self.assert_failed(
            self.make_split()
        )

        self.assertIn(
            "连续",
            report["fatal_error"],
        )

    def test_invalid_polygon_rejected(self):

        self.update_shape(
            1,
            points=[
                [10, 10],
                [30, 10],
                [30, 10],
            ],
        )

        report = self.assert_failed(
            self.make_split()
        )

        self.assertTrue(
            any(
                "Polygon" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_out_of_bounds_detection_rejected(self):

        folder = self.root / "bad_labels"

        folder.mkdir()

        for i in range(10):

            (
                folder / f"img_{i:02d}.txt"
            ).write_text(
                "2 0.9 0.5 0.4 0.2\n",
                encoding="utf-8",
            )

        manifest = self.make_split(
            "yolo_detection",
            annotation_folder=folder,
        )

        report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "边界" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_missing_annotation_rejected(self):

        (
            self.annotations / "img_01.json"
        ).unlink()

        report = self.assert_failed(
            self.make_split(
                include_missing=True
            )
        )

        self.assertTrue(
            any(
                "缺少标注" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_explicitly_confirmed_missing_background(self):

        (
            self.annotations / "img_01.json"
        ).unlink()

        report = self.export(
            self.make_split(
                include_missing=True
            ),
            allow_missing_background=True,
        )

        self.assertEqual(
            sum(
                s["backgrounds"]
                for s in report["splits"].values()
            ),
            2,
        )

        self.assertEqual(
            sum(
                s["objects"]
                for s in report["splits"].values()
            ),
            8,
        )

        self.assertTrue(
            any(
                "明确确认" in warning
                for warning in report["warnings"]
            )
        )

    def test_data_yaml_and_output_layout(self):

        report = self.export(
            self.make_split()
        )

        yaml = (
            self.output / "data.yaml"
        ).read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "nc: 5",
            yaml,
        )

        self.assertNotIn(
            "path:",
            yaml,
        )

        for s, count in zip(
            self.SPLITS,
            (7, 2, 1),
        ):

            self.assertIn(
                f"{s}: images/{s}",
                yaml,
            )

            self.assertEqual(
                len(list(
                    (self.output / "images" / s).iterdir()
                )),
                count,
            )

            self.assertEqual(
                len(list(
                    (self.output / "labels" / s).iterdir()
                )),
                count,
            )

            self.assertEqual(
                report["splits"][s]["images"],
                count,
            )

        for i, key in self.CLASSES.items():

            self.assertIn(
                f'  {i}: "{key}"',
                yaml,
            )

    def test_group_preserved_and_snapshots(self):

        manifest = self.make_group_split()

        report = self.export(manifest)

        groups = {}

        for row in report["items"]:

            groups.setdefault(
                row["group_id"],
                set(),
            ).add(
                row["split"]
            )

        self.assertTrue(
            all(
                len(v) == 1
                for v in groups.values()
            )
        )

        for name in (
            "labels.json",
            "category_library.json",
            "group_mapping.csv",
            "split_manifest.json",
        ):

            self.assertEqual(
                (
                    self.output / "metadata" / name
                ).read_bytes(),
                (
                    manifest.parent / name
                ).read_bytes(),
            )

    def test_group_csv_conflict_rejected(self):

        manifest = self.make_group_split()

        path = (
            manifest.parent / "group_mapping.csv"
        )

        text = path.read_text(
            encoding="utf-8-sig"
        )

        path.write_text(
            text.replace(
                "fish_0",
                "wrong_group",
            ),
            encoding="utf-8",
        )

        report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "分组 CSV" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_cross_split_group_rejected(self):

        manifest = self.make_group_split()

        data = self.read_json(manifest)

        rows = data["items"]

        first = rows[0]

        second = next(
            row for row in rows
            if row["split"] != first["split"]
        )

        second["group_id"] = first["group_id"]

        self.write_json(
            manifest,
            data,
        )

        path = (
            manifest.parent / "group_mapping.csv"
        )

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as f:

            groups = list(
                csv.DictReader(f)
            )

        for row in groups:

            if row["image_name"] == Path(
                second["image"]
            ).name:

                row["group_id"] = second["group_id"]

        with path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "image_name",
                    "group_id",
                ],
            )

            writer.writeheader()

            writer.writerows(groups)

        report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "跨越多个子集" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_duplicate_image_hash_rejected(self):

        manifest = self.make_split()

        data = self.read_json(manifest)

        first, second = data["items"][:2]

        root = manifest.parent.parent

        shutil.copy2(
            root / first["image"],
            root / second["image"],
        )

        second["source_image_sha256"] = (
            first["source_image_sha256"]
        )

        self.write_json(
            manifest,
            data,
        )

        report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "完全重复" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_invalid_manifest_path_rejected(self):

        manifest = self.make_split()

        data = self.read_json(manifest)

        data["items"][0]["image"] = (
            "../image/img_01.png"
        )

        self.write_json(
            manifest,
            data,
        )

        report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "清单路径" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_uses_split_config_not_live_config(self):

        manifest = self.make_split()

        original = (
            manifest.parent / "labels.json"
        ).read_bytes()

        self.labels.write_text(
            "{}",
            encoding="utf-8",
        )

        self.export(manifest)

        self.assertEqual(
            (
                self.output / "metadata" / "labels.json"
            ).read_bytes(),
            original,
        )

    def test_modified_image_rejected(self):

        manifest = self.make_split()

        row = self.read_json(manifest)["items"][0]

        path = (
            manifest.parent.parent / row["image"]
        )

        Image.new(
            "RGB",
            (100, 80),
            (255, 0, 0),
        ).save(path)

        report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "SHA-256" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_modified_yolo_label_rejected(self):

        manifest = self.make_yolo_split(
            "yolo_segmentation"
        )

        row = next(
            x for x in self.read_json(manifest)["items"]
            if x["object_count"]
        )

        path = (
            manifest.parent.parent / row["annotation"]
        )

        path.write_text(
            "2 0.2 0.2 0.5 0.2 0.5 0.5\n",
            encoding="utf-8",
        )

        report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "SHA-256" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_changed_labelme_object_count_rejected(self):

        manifest = self.make_split()

        row = next(
            x for x in self.read_json(manifest)["items"]
            if x["object_count"]
        )

        path = (
            manifest.parent.parent / row["annotation"]
        )

        data = self.read_json(path)

        data["shapes"] = []

        self.write_json(
            path,
            data,
        )

        report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "对象数量" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_sources_unchanged(self):

        manifest = self.make_split()

        before = {
            p: file_hash(p)
            for folder in (
                self.images,
                self.annotations,
                self.configs,
                manifest.parent.parent,
            )
            for p in folder.rglob("*")
            if p.is_file()
        }

        self.export(manifest)

        for path, digest in before.items():

            self.assertEqual(
                file_hash(path),
                digest,
            )

    def test_existing_output_not_overwritten(self):

        manifest = self.make_split()

        self.output.mkdir()

        sentinel = self.output / "keep.txt"

        sentinel.write_text(
            "original",
            encoding="utf-8",
        )

        with self.assertRaises(YOLOExportError):

            self.exporter.export_dataset(
                manifest,
                self.output,
            )

        self.assertEqual(
            sentinel.read_text(encoding="utf-8"),
            "original",
        )

        self.assertFalse(
            (self.output / "data.yaml").exists()
        )

    def test_source_directory_protected(self):

        manifest = self.make_split()

        for path in (
            manifest.parent.parent,
            manifest.parent.parent / "new_output",
            self.images / "new_output",
            self.annotations / "new_output",
        ):

            with self.subTest(path=path):

                with self.assertRaises(YOLOExportError):

                    self.exporter.export_dataset(
                        manifest,
                        path,
                    )

    def test_copy_failure_rolls_back(self):

        manifest = self.make_split()

        with patch(
            "zftail.services.yolo_exporter.shutil.copy2",
            side_effect=OSError("模拟磁盘写入失败"),
        ):

            report = self.assert_failed(manifest)

        self.assertTrue(
            any(
                "模拟磁盘写入失败" in issue["reason"]
                for issue in report["issues"]
            )
        )

    def test_zero_val_and_test_ratios(self):

        report = self.export(
            self.make_split(
                ratios={
                    "train": 100,
                    "val": 0,
                    "test": 0,
                }
            )
        )

        self.assertEqual(
            report["splits"]["train"]["images"],
            10,
        )

        for folder in (
            "images",
            "labels",
        ):

            for s in (
                "val",
                "test",
            ):

                self.assertFalse(
                    any(
                        (
                            self.output / folder / s
                        ).iterdir()
                    )
                )

        self.assertTrue(
            any(
                "验证集为空" in warning
                for warning in report["warnings"]
            )
        )

        self.assertIn(
            "test: null",
            (
                self.output / "data.yaml"
            ).read_text(
                encoding="utf-8"
            ),
        )

    def test_bbox_on_image_edge(self):

        self.update_shape(
            1,
            points=[
                [90.123456789, 0],
                [100, 0],
                [100, 80],
                [90.123456789, 80],
            ],
        )

        report = self.export(
            self.make_split()
        )

        row = next(
            x for x in report["items"]
            if Path(x["image"]).stem == "img_01"
        )

        doc = load_yolo_txt(
            self.output / row["label"],
            annotation_type="detection",
            class_id_map=self.CLASSES,
        )

        self.assertFalse(
            any(
                issue.severity == "ERROR"
                for issue in doc.issues
            )
        )

        self.assertEqual(
            doc.object_count,
            1,
        )

        x_min, y_min, x_max, y_max = (
            doc.objects[0].bbox_xyxy
        )

        self.assertGreaterEqual(x_min, 0)

        self.assertGreaterEqual(y_min, 0)

        self.assertLessEqual(x_max, 1)

        self.assertLessEqual(y_max, 1)


if __name__ == "__main__":
    unittest.main()