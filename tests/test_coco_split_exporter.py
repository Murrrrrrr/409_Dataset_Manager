"""COCO 划分导出服务测试；全部数据均在临时目录中生成。"""

import csv
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from zftail.services.coco_split_exporter import (
    COCOSplitExporter,
    COCOSplitExportError,
)
from zftail.services.dataset_exporter import DatasetExporter
from zftail.services.dataset_splitter import DatasetSplitter, file_hash


class COCOSplitExporterTests(unittest.TestCase):

    SPLITS = ("train", "val", "test")
    CLASSES = {
        1: "vessel",
        2: "tissue_region",
        3: "red_blood_cell",
        4: "white_blood_cell",
        5: "platelet",
    }
    POINTS = [[10, 10], [30, 10], [30, 30], [10, 30]]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

        self.images = self.root / "image"
        self.annotations = self.root / "annotations"
        self.configs = self.root / "configs"
        self.output = self.root / "coco_dataset"
        self.splitter = DatasetSplitter()
        self.exporter = COCOSplitExporter()

        for folder in (self.images, self.annotations, self.configs):
            folder.mkdir()

        self.labels = self.configs / "labels.json"
        self.library = self.configs / "category_library.json"

        aliases = {
            "red_blood_cell": ["red_blood_cell", "rbc"],
            "white_blood_cell": ["white_blood_cell", "wbc"],
            "platelet": ["platelet", "plt"],
        }
        self.write_json(self.labels, {
            "schema_version": 1,
            "dataset": {"category_library_version": "1.0"},
            "classes": [
                {
                    "category_key": name,
                    "coco_id": i,
                    "yolo_id": i - 1,
                    "labelme_labels": aliases.get(name, [name]),
                }
                for i, name in self.CLASSES.items()
            ],
        })
        self.write_json(self.library, {
            "schema_version": 1,
            "library_version": "1.0",
            "categories": [
                {"key": name, "display_name": name}
                for name in self.CLASSES.values()
            ] + [{
                "key": "cell",
                "display_name": "历史类别",
                "legacy": True,
                "mapping_required": True,
            }],
        })

        for i in range(10):
            stem = f"img_{i:02d}"
            Image.new("RGB", (100, 80), (i * 20, 40, 60)).save(
                self.images / f"{stem}.png"
            )
            self.write_json(self.annotations / f"{stem}.json", {
                "imagePath": f"{stem}.png",
                "imageWidth": 100,
                "imageHeight": 80,
                "shapes": [] if i == 0 else [{
                    "label": "rbc",
                    "shape_type": "polygon",
                    "points": self.POINTS,
                }],
            })

    @staticmethod
    def write_json(path, data):
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def update_shape(self, index, **changes):
        path = self.annotations / f"img_{index:02d}.json"
        data = self.read_json(path)
        data["shapes"][0].update(changes)
        self.write_json(path, data)

    def make_split(self, fmt="labelme_json", **kwargs):
        args = {
            "image_folder": self.images,
            "annotation_folder": self.annotations,
            "annotation_format": fmt,
            "ratios": {"train": 70, "val": 20, "test": 10},
            "seed": 42,
            "labels_path": self.labels,
            "category_library_path": self.library,
        }
        args.update(kwargs)
        return self.splitter.execute_plan(
            self.splitter.build_plan(**args),
            self.root / "split",
        )

    def make_yolo_split(self, fmt, encoding="utf-8"):
        folder = self.root / "source_labels"
        folder.mkdir()
        line = (
            "2 0.2 0.25 0.2 0.25"
            if fmt == "yolo_detection"
            else "2 0.1 0.125 0.3 0.125 0.3 0.375 0.1 0.375"
        )
        for i in range(10):
            (folder / f"img_{i:02d}.txt").write_text(
                "" if i == 0 else line + "\n",
                encoding=encoding,
            )
        return self.make_split(fmt, annotation_folder=folder)

    def make_group_split(self):
        path = self.root / "groups.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_name", "group_id"])
            for i in range(10):
                writer.writerow([f"img_{i:02d}.png", f"fish_{i // 2}"])
        return self.make_split(mode="group", group_csv=path)

    def export(self, manifest, **kwargs):
        path = self.exporter.export_dataset(
            manifest, self.output, **kwargs
        )
        self.assertEqual(path, self.output / "metadata" / "export_report.json")
        report = self.read_json(path)
        self.assertEqual(report["status"], "SUCCESS")
        self.assertFalse((self.output / ".work").exists())
        return report

    def assert_failed(self, manifest, **kwargs):
        with self.assertRaises(COCOSplitExportError) as context:
            self.exporter.export_dataset(manifest, self.output, **kwargs)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".coco-split-*")))
        path = context.exception.report_path
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())
        report = self.read_json(path)
        self.assertEqual(report["status"], "FAILED")
        return report

    def assert_conversion(self, manifest, segmentation, **kwargs):
        report = self.export(manifest, **kwargs)
        source = self.read_json(manifest)
        expected = {
            Path(row["image"]).name: row for row in source["items"]
        }
        all_image_ids = set()
        all_annotation_ids = set()
        actual_names = set()
        object_total = 0

        for s in self.SPLITS:
            json_path = self.output / "annotations" / f"instances_{s}.json"
            data = self.read_json(json_path)
            self.assertEqual(
                {item["id"]: item["name"] for item in data["categories"]},
                self.CLASSES,
            )
            images = data["images"]
            annotations = data["annotations"]
            self.assertEqual(len(images), source["splits"][s]["images"])
            self.assertEqual(len(images), report["splits"][s]["images"])
            self.assertEqual(len(annotations), report["splits"][s]["objects"])
            self.assertEqual(
                file_hash(json_path), report["splits"][s]["annotation_sha256"]
            )

            ids = {im["id"] for im in images}
            self.assertEqual(len(ids), len(images))
            self.assertFalse(ids & all_image_ids)
            all_image_ids.update(ids)
            counts = Counter(ann["image_id"] for ann in annotations)

            for im in images:
                name = Path(im["file_name"]).name
                self.assertNotIn(name, actual_names)
                actual_names.add(name)
                row = expected[name]
                self.assertEqual(row["split"], s)
                self.assertEqual(im["file_name"], f"{s}/images/{name}")
                self.assertEqual((im["width"], im["height"]), (100, 80))
                self.assertEqual(counts[im["id"]], row["object_count"])
                destination = self.output / im["file_name"]
                self.assertTrue(destination.is_file())
                self.assertEqual(file_hash(destination), row["source_image_sha256"])

            for ann in annotations:
                self.assertIn(ann["image_id"], ids)
                self.assertNotIn(ann["id"], all_annotation_ids)
                all_annotation_ids.add(ann["id"])
                self.assertEqual(ann["category_id"], 3)
                self.assertEqual(ann["iscrowd"], 0)
                for actual, wanted in zip(ann["bbox"], [10, 10, 20, 20]):
                    self.assertAlmostEqual(actual, wanted)
                self.assertAlmostEqual(ann["area"], 400)
                if segmentation:
                    self.assertEqual(len(ann["segmentation"]), 1)
                    self.assertEqual(len(ann["segmentation"][0]), 8)
                    for actual, wanted in zip(
                        ann["segmentation"][0],
                        [10, 10, 30, 10, 30, 30, 10, 30],
                    ):
                        self.assertAlmostEqual(actual, wanted)
                else:
                    self.assertEqual(ann["segmentation"], [])
            object_total += len(annotations)

        self.assertEqual(actual_names, set(expected))
        self.assertEqual(len(report["items"]), len(expected))
        self.assertEqual(
            object_total, sum(row["object_count"] for row in expected.values())
        )
        return report

    def test_labelme_polygon_to_coco(self):
        self.assert_conversion(self.make_split(), True)

    def test_labelme_rectangle_to_coco(self):
        self.update_shape(
            1, shape_type="rectangle", points=[[10, 10], [30, 30]]
        )
        self.assert_conversion(self.make_split(), True)

    def test_yolo_detection_to_coco(self):
        report = self.assert_conversion(
            self.make_yolo_split("yolo_detection"), False
        )
        self.assertTrue(any(
            "无真实分割轮廓" in text for text in report["warnings"]
        ))

    def test_yolo_segmentation_to_coco(self):
        self.assert_conversion(
            self.make_yolo_split("yolo_segmentation"), True
        )

    def test_yolo_utf8_bom(self):
        self.assert_conversion(
            self.make_yolo_split("yolo_detection", encoding="utf-8-sig"),
            False,
        )

    def test_category_aliases_and_ids(self):
        for i, name in enumerate(
            ("vessel", "tissue_region", "rbc", "wbc", "plt"), 1
        ):
            self.update_shape(i, label=name)
        self.export(self.make_split())
        actual = {}
        for s in self.SPLITS:
            data = self.read_json(
                self.output / "annotations" / f"instances_{s}.json"
            )
            names = {
                im["id"]: Path(im["file_name"]).stem for im in data["images"]
            }
            for ann in data["annotations"]:
                actual[names[ann["image_id"]]] = ann["category_id"]
        for i in range(1, 6):
            self.assertEqual(actual[f"img_{i:02d}"], i)

    def test_unknown_legacy_label_rejected(self):
        self.update_shape(1, label="cell")
        report = self.assert_failed(self.make_split())
        self.assertTrue(any(
            "cell" in issue.get("message", "")
            for issue in report["issues"]
        ))

    def test_duplicate_category_ids_rejected(self):
        cfg = self.read_json(self.labels)
        cfg["classes"][1]["coco_id"] = 1
        self.write_json(self.labels, cfg)
        report = self.assert_failed(self.make_split())
        self.assertIn("coco_id 重复", report["fatal_error"])

    def test_invalid_polygon_rejected(self):
        self.update_shape(1, points=[[10, 10], [30, 10], [30, 10]])
        report = self.assert_failed(self.make_split())
        self.assertIn("跳过", report["fatal_error"])

    def test_out_of_bounds_bbox_rejected(self):
        folder = self.root / "bad_labels"
        folder.mkdir()
        for image in self.images.iterdir():
            (folder / f"{image.stem}.txt").write_text(
                "2 0.9 0.5 0.4 0.2\n", encoding="utf-8"
            )
        report = self.assert_failed(self.make_split(
            "yolo_detection", annotation_folder=folder
        ))
        self.assertTrue(report["issues"])

    def test_empty_annotation_retained(self):
        report = self.assert_conversion(self.make_split(), True)
        self.assertEqual(sum(
            s["backgrounds"] for s in report["splits"].values()
        ), 1)

    def test_missing_annotation_rejected(self):
        (self.annotations / "img_01.json").unlink()
        report = self.assert_failed(
            self.make_split(include_missing=True)
        )
        self.assertTrue(any(
            "缺少标注" in issue["reason"] for issue in report["issues"]
        ))

    def test_confirmed_background_allowed(self):
        (self.annotations / "img_01.json").unlink()
        report = self.assert_conversion(
            self.make_split(include_missing=True),
            True, allow_missing_background=True,
        )
        self.assertEqual(sum(
            s["backgrounds"] for s in report["splits"].values()
        ), 2)
        self.assertTrue(any(
            "明确确认" in text for text in report["warnings"]
        ))

    def test_group_consistency_and_snapshots(self):
        manifest = self.make_group_split()
        report = self.assert_conversion(manifest, True)
        groups = {}
        for row in report["items"]:
            groups.setdefault(row["group_id"], set()).add(row["split"])
        self.assertTrue(all(len(v) == 1 for v in groups.values()))
        for name in (
            "labels.json", "category_library.json",
            "group_mapping.csv", "split_manifest.json",
        ):
            self.assertEqual(
                (self.output / "metadata" / name).read_bytes(),
                (manifest.parent / name).read_bytes(),
            )

    def test_group_csv_conflict_rejected(self):
        manifest = self.make_group_split()
        path = manifest.parent / "group_mapping.csv"
        path.write_text(
            path.read_text(encoding="utf-8-sig").replace("fish_0", "wrong"),
            encoding="utf-8",
        )
        report = self.assert_failed(manifest)
        self.assertTrue(any(
            "分组 CSV" in issue["reason"] for issue in report["issues"]
        ))

    def test_cross_split_group_rejected(self):
        manifest = self.make_group_split()
        data = self.read_json(manifest)
        first = data["items"][0]
        second = next(x for x in data["items"] if x["split"] != first["split"])
        second["group_id"] = first["group_id"]
        self.write_json(manifest, data)
        path = manifest.parent / "group_mapping.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            groups = list(csv.DictReader(f))
        for row in groups:
            if row["image_name"] == Path(second["image"]).name:
                row["group_id"] = second["group_id"]
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_name", "group_id"])
            writer.writeheader()
            writer.writerows(groups)
        report = self.assert_failed(manifest)
        self.assertTrue(any(
            "跨越多个子集" in issue["reason"] for issue in report["issues"]
        ))

    def test_duplicate_hash_rejected(self):
        manifest = self.make_split()
        data = self.read_json(manifest)
        first, second = data["items"][:2]
        root = manifest.parent.parent
        shutil.copy2(root / first["image"], root / second["image"])
        second["source_image_sha256"] = first["source_image_sha256"]
        self.write_json(manifest, data)
        report = self.assert_failed(manifest)
        self.assertTrue(any(
            "完全重复" in issue["reason"] for issue in report["issues"]
        ))

    def test_unsafe_manifest_path_rejected(self):
        manifest = self.make_split()
        data = self.read_json(manifest)
        data["items"][0]["image"] = "../image/img_01.png"
        self.write_json(manifest, data)
        report = self.assert_failed(manifest)
        self.assertTrue(any(
            "清单路径" in issue["reason"] for issue in report["issues"]
        ))

    def test_snapshot_isolation(self):
        manifest = self.make_split()
        original = (manifest.parent / "labels.json").read_bytes()
        self.labels.write_text("{}", encoding="utf-8")
        self.export(manifest)
        self.assertEqual(
            (self.output / "metadata" / "labels.json").read_bytes(),
            original,
        )

    def test_missing_snapshot_rejected(self):
        manifest = self.make_split()
        (manifest.parent / "labels.json").unlink()
        report = self.assert_failed(manifest)
        self.assertIn("缺少配置快照", report["fatal_error"])

    def test_modified_image_rejected(self):
        manifest = self.make_split()
        row = self.read_json(manifest)["items"][0]
        Image.new("RGB", (100, 80), (255, 0, 0)).save(
            manifest.parent.parent / row["image"]
        )
        report = self.assert_failed(manifest)
        self.assertTrue(any(
            "SHA-256" in issue["reason"] for issue in report["issues"]
        ))

    def test_modified_txt_rejected(self):
        manifest = self.make_yolo_split("yolo_detection")
        row = next(x for x in self.read_json(manifest)["items"]
                   if x["object_count"])
        (manifest.parent.parent / row["annotation"]).write_text(
            "2 0.3 0.2 0.2 0.2\n", encoding="utf-8"
        )
        report = self.assert_failed(manifest)
        self.assertTrue(any(
            "SHA-256" in issue["reason"] for issue in report["issues"]
        ))

    def test_changed_labelme_count_rejected(self):
        manifest = self.make_split()
        row = next(x for x in self.read_json(manifest)["items"]
                   if x["object_count"])
        path = manifest.parent.parent / row["annotation"]
        data = self.read_json(path)
        data["shapes"] = []
        self.write_json(path, data)
        report = self.assert_failed(manifest)
        self.assertIn("对象数量", report["fatal_error"])

    def test_sources_unchanged(self):
        manifest = self.make_split()
        before = {
            p: file_hash(p)
            for folder in (
                self.images, self.annotations, self.configs,
                manifest.parent.parent,
            )
            for p in folder.rglob("*")
            if p.is_file()
        }
        self.export(manifest)
        for p, digest in before.items():
            self.assertEqual(file_hash(p), digest)

    def test_existing_output_not_overwritten(self):
        manifest = self.make_split()
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("original", encoding="utf-8")
        with self.assertRaises(COCOSplitExportError):
            self.exporter.export_dataset(manifest, self.output)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "original")

    def test_source_directory_protected(self):
        manifest = self.make_split()
        for folder in (
            manifest.parent.parent,
            manifest.parent.parent / "new_output",
            self.images / "new_output",
            self.annotations / "new_output",
        ):
            with self.subTest(folder=folder):
                with self.assertRaises(COCOSplitExportError):
                    self.exporter.export_dataset(manifest, folder)

    def test_disk_failure_rollback(self):
        manifest = self.make_split()
        with patch(
            "zftail.services.coco_split_exporter.shutil.copy2",
            side_effect=OSError("模拟磁盘写入失败"),
        ):
            report = self.assert_failed(manifest)
        self.assertTrue(any(
            "模拟磁盘写入失败" in issue["reason"]
            for issue in report["issues"]
        ))

    def test_source_changed_during_export(self):
        manifest = self.make_split()
        row = self.read_json(manifest)["items"][0]
        target = manifest.parent.parent / row["image"]
        original_copy = shutil.copy2

        def copy_then_change(source, destination, *args, **kwargs):
            result = original_copy(source, destination, *args, **kwargs)
            if Path(source) == target:
                with target.open("ab") as f:
                    f.write(b"changed")
            return result

        with patch(
            "zftail.services.coco_split_exporter.shutil.copy2",
            side_effect=copy_then_change,
        ):
            report = self.assert_failed(manifest)
        self.assertIn("导出期间源文件发生变化", report["fatal_error"])

    def test_zero_val_and_test_ratios(self):
        manifest = self.make_split(
            ratios={"train": 100, "val": 0, "test": 0}
        )
        report = self.assert_conversion(manifest, True)
        self.assertEqual(report["splits"]["train"]["images"], 10)
        for s in ("val", "test"):
            data = self.read_json(
                self.output / "annotations" / f"instances_{s}.json"
            )
            self.assertEqual(data["images"], [])
            self.assertEqual(data["annotations"], [])
            self.assertEqual(len(data["categories"]), 5)
        self.assertTrue(any(
            "验证集为空" in text for text in report["warnings"]
        ))

    def test_original_single_folder_export_unchanged(self):
        original_out = self.root / "original_coco"
        result = DatasetExporter(
            self.labels, self.library
        ).export_dataset(
            image_folder=self.images,
            annotation_folder=self.annotations,
            output_dir=original_out,
        )
        self.assertEqual(result["image_count"], 10)
        self.assertEqual(result["annotation_count"], 9)
        data = self.read_json(Path(result["json_path"]))
        self.assertTrue(all(
            im["file_name"].startswith("images/")
            and (original_out / im["file_name"]).is_file()
            for im in data["images"]
        ))

if __name__ == "__main__":
    unittest.main()