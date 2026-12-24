"""最终训练数据集完整性验证测试；全部数据在临时目录中生成。"""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from zftail.services.coco_split_exporter import COCOSplitExporter
from zftail.services.dataset_integrity_checker import DatasetIntegrityChecker
from zftail.services.dataset_splitter import DatasetSplitter, file_hash
from zftail.services.yolo_exporter import YOLOExporter


class DatasetIntegrityCheckerTests(unittest.TestCase):

    CLASSES = (
        "vessel", "tissue_region", "red_blood_cell",
        "white_blood_cell", "platelet",
    )
    SPLITS = ("train", "val", "test")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.images = self.root / "image"
        self.annotations = self.root / "annotations"
        self.configs = self.root / "configs"
        self.output = self.root / "training_dataset"

        for folder in (self.images, self.annotations, self.configs):
            folder.mkdir()

        self.labels = self.configs / "labels.json"
        self.library = self.configs / "category_library.json"
        self.groups = self.configs / "groups.csv"
        self.manifest = self.output / "metadata" / "split_manifest.json"
        self.report = self.output / "metadata" / "export_report.json"
        self.checker = DatasetIntegrityChecker()

        self.write_json(self.labels, {
            "schema_version": 1,
            "dataset": {"category_library_version": "1.0"},
            "classes": [
                {
                    "category_key": key,
                    "yolo_id": i,
                    "coco_id": i + 1,
                    "labelme_labels": [key],
                }
                for i, key in enumerate(self.CLASSES)
            ],
        })
        self.write_json(self.library, {
            "schema_version": 1,
            "library_version": "1.0",
            "categories": [
                {"key": key, "display_name": key}
                for key in self.CLASSES
            ],
        })

        for i in range(20):
            name = f"img_{i:02d}"
            Image.new("RGB", (100, 80), (i * 10, 40, 80)).save(
                self.images / f"{name}.png"
            )
            self.write_json(self.annotations / f"{name}.json", {
                "imagePath": f"{name}.png",
                "imageWidth": 100,
                "imageHeight": 80,
                "shapes": [
                    {
                        "label": key,
                        "shape_type": "polygon",
                        "points": [
                            [5 + j * 17, 10], [15 + j * 17, 10],
                            [15 + j * 17, 20], [5 + j * 17, 20],
                        ],
                    }
                    for j, key in enumerate(self.CLASSES)
                ],
            })

        with self.groups.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_name", "group_id"])
            for i in range(20):
                writer.writerow([f"img_{i:02d}.png", f"fish_{i // 2}"])

    @staticmethod
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def write_json(path, data):
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def make_export(self, fmt="yolo_detection", mode="group",
                    ratios=None, source="labelme_json",
                    allow_missing=False):
        folder = self.annotations
        if source == "yolo_detection":
            folder = self.root / "source_labels"
            folder.mkdir()
            for p in self.images.iterdir():
                lines = [
                    f"{i} {(10 + i * 17) / 100} 0.1875 0.1 0.125"
                    for i in range(5)
                ]
                (folder / f"{p.stem}.txt").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8"
                )

        splitter = DatasetSplitter()
        args = {
            "image_folder": self.images,
            "annotation_folder": folder,
            "annotation_format": source,
            "ratios": ratios or {"train": 70, "val": 20, "test": 10},
            "seed": 42,
            "labels_path": self.labels,
            "category_library_path": self.library,
            "mode": mode,
            "include_missing": allow_missing,
        }
        if mode == "group":
            args["group_csv"] = self.groups
        manifest = splitter.execute_plan(
            splitter.build_plan(**args), self.root / "split"
        )
        if fmt == "coco":
            COCOSplitExporter().export_dataset(
                manifest, self.output,
                allow_missing_background=allow_missing,
            )
        else:
            YOLOExporter().export_dataset(
                manifest, self.output,
                target_format=fmt,
                allow_missing_background=allow_missing,
            )

    def validate(self, task=None):
        return self.checker.validate_dataset(self.output, task=task)

    def assert_pass(self, fmt, task):
        result = self.validate()
        self.assertEqual(result["status"], "PASS", result["issues"])
        self.assertEqual(result["error_count"], 0)
        self.assertEqual(result["warning_count"], 0)
        self.assertTrue(result["structurally_ready"])
        self.assertTrue(result["group_checked"])
        self.assertFalse(result["framework_checked"])
        self.assertEqual(result["format"], fmt)
        self.assertEqual(result["task"], task)
        for split, expected in zip(self.SPLITS, (14, 4, 2)):
            stats = result["splits"][split]
            self.assertEqual(stats["images"], expected)
            self.assertEqual(stats["objects"], expected * 5)
            self.assertEqual(stats["backgrounds"], 0)
            self.assertEqual(
                stats["classes"], dict.fromkeys(self.CLASSES, expected)
            )
        return result

    def assert_failure(self, code, message=None, task=None):
        result = self.validate(task)
        self.assertEqual(result["status"], "FAIL", result)
        self.assertGreater(result["error_count"], 0)
        self.assertFalse(result["structurally_ready"])
        matches = [
            issue for issue in result["issues"]
            if issue["level"] == "ERROR" and issue["code"] == code
        ]
        self.assertTrue(matches, result["issues"])
        if message:
            self.assertTrue(
                any(message in issue["message"] for issue in matches),
                matches,
            )
        return result

    def label(self, split="train"):
        return sorted((self.output / "labels" / split).glob("*.txt"))[0]

    def image(self, split="train"):
        return sorted((self.output / "images" / split).glob("*.png"))[0]

    def edit_label(self, line, update_hash=False):
        path = self.label()
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[0] = line
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if update_hash:
            report = self.read_json(self.report)
            rel = path.relative_to(self.output).as_posix()
            row = next(r for r in report["items"] if r["label"] == rel)
            row["label_sha256"] = file_hash(path)
            self.write_json(self.report, report)
        return path

    def coco_path(self, split="train"):
        return self.output / "annotations" / f"instances_{split}.json"

    def write_coco(self, data, split="train", update_hash=True):
        path = self.coco_path(split)
        self.write_json(path, data)
        if update_hash:
            report = self.read_json(self.report)
            report["splits"][split]["annotation_sha256"] = file_hash(path)
            self.write_json(self.report, report)

    # 正常数据及警告状态。

    def test_valid_yolo_detection(self):
        self.make_export()
        self.assert_pass("yolo_detection", "detection")

    def test_valid_yolo_segmentation(self):
        self.make_export("yolo_segmentation")
        self.assert_pass("yolo_segmentation", "segmentation")

    def test_valid_coco_segmentation(self):
        self.make_export("coco")
        self.assert_pass("coco", "segmentation")
        self.assertEqual(self.validate("detection")["status"], "PASS")

    def test_valid_coco_detection(self):
        self.make_export("coco", source="yolo_detection")
        self.assert_pass("coco", "detection")
        self.assert_failure("INVALID_DATASET", "仅有检测框", "segmentation")

    def test_random_split_warning(self):
        self.make_export(mode="random")
        result = self.validate()
        self.assertEqual(result["status"], "WARNING")
        self.assertTrue(result["structurally_ready"])
        self.assertFalse(result["group_checked"])
        self.assertIn("GROUP_NOT_VERIFIED",
                      {i["code"] for i in result["issues"]})

    def test_empty_validation_split(self):
        self.make_export(ratios={"train": 80, "val": 0, "test": 20})
        result = self.validate()
        self.assertEqual(result["status"], "WARNING")
        self.assertFalse(result["structurally_ready"])
        self.assertEqual(result["splits"]["val"]["images"], 0)

    def test_empty_test_split(self):
        self.make_export(ratios={"train": 80, "val": 20, "test": 0})
        result = self.validate()
        self.assertEqual(result["status"], "WARNING")
        self.assertTrue(result["structurally_ready"])
        self.assertEqual(result["splits"]["test"]["images"], 0)
        self.assertIn("test: null",
                      (self.output / "data.yaml").read_text(encoding="utf-8"))

    def test_missing_category_warning(self):
        for path in self.annotations.glob("*.json"):
            data = self.read_json(path)
            data["shapes"].pop()
            self.write_json(path, data)
        self.make_export()
        result = self.validate()
        self.assertEqual(result["status"], "WARNING")
        self.assertTrue(result["structurally_ready"])
        warnings = [i for i in result["issues"] if i["code"] == "MISSING_CLASSES"]
        self.assertEqual({i["split"] for i in warnings}, set(self.SPLITS))
        self.assertTrue(all("platelet" in i["message"] for i in warnings))

    def test_negative_sample_with_empty_annotation(self):
        path = self.annotations / "img_00.json"
        data = self.read_json(path)
        data["shapes"] = []
        self.write_json(path, data)
        self.make_export()
        result = self.validate()
        self.assertEqual(result["status"], "PASS", result["issues"])
        self.assertEqual(sum(v["backgrounds"] for v in result["splits"].values()), 1)
        self.assertEqual(sum(v["objects"] for v in result["splits"].values()), 95)
        labels = list(self.output.glob("labels/*/img_00.txt"))
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0].read_text(encoding="utf-8"), "")

    def test_confirmed_missing_annotation(self):
        (self.annotations / "img_00.json").unlink()
        self.make_export("coco", allow_missing=True)
        result = self.validate()
        self.assertEqual(result["status"], "WARNING")
        self.assertTrue(result["structurally_ready"])
        self.assertIn("CONFIRMED_BACKGROUND",
                      {i["code"] for i in result["issues"]})

    def test_unconfirmed_missing_annotation(self):
        (self.annotations / "img_00.json").unlink()
        self.make_export(allow_missing=True)
        data = self.read_json(self.report)
        data["allow_missing_background"] = False
        self.write_json(self.report, data)
        self.assert_failure("INVALID_DATASET", "未明确确认为负样本")

    # 文件、目录及 YOLO 标注。

    def test_missing_export_report(self):
        self.make_export()
        self.report.unlink()
        self.assert_failure("INVALID_DATASET", "export_report.json")

    def test_invalid_json(self):
        self.make_export()
        self.report.write_text('{"schema_version": NaN}', encoding="utf-8")
        self.assert_failure("INVALID_DATASET", "非法常量")

    def test_missing_category_snapshot(self):
        self.make_export()
        (self.output / "metadata" / "labels.json").unlink()
        self.assert_failure("INVALID_DATASET", "labels.json")

    def test_invalid_data_yaml(self):
        self.make_export()
        path = self.output / "data.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace(
            "nc: 5", "nc: 6"
        ), encoding="utf-8")
        self.assert_failure("INVALID_DATASET", "data.yaml")

    def test_missing_image(self):
        self.make_export()
        self.image().unlink()
        self.assert_failure("IMAGE_INVENTORY")

    def test_corrupted_image(self):
        self.make_export()
        self.image().write_bytes(b"not an image")
        self.assert_failure("INVALID_IMAGE", "SHA-256")

    def test_corrupted_image_with_updated_hashes(self):
        self.make_export()
        path = self.image()
        path.write_bytes(b"not an image")
        digest = file_hash(path)
        manifest = self.read_json(self.manifest)
        row = next(r for r in manifest["items"]
                   if Path(r["image"]).name == path.name)
        row["source_image_sha256"] = digest
        self.write_json(self.manifest, manifest)
        report = self.read_json(self.report)
        row = next(r for r in report["items"]
                   if r["image"] == path.relative_to(self.output).as_posix())
        row["image_sha256"] = digest
        self.write_json(self.report, report)
        result = self.assert_failure("INVALID_IMAGE")
        self.assertFalse(any("SHA-256" in i["message"]
                             for i in result["issues"]
                             if i["code"] == "INVALID_IMAGE"))

    def test_extra_image(self):
        self.make_export()
        shutil.copy2(self.image(), self.image().parent / "extra.png")
        self.assert_failure("IMAGE_INVENTORY")

    def test_missing_label(self):
        self.make_export()
        self.label().unlink()
        self.assert_failure("LABEL_INVENTORY")

    def test_orphan_label(self):
        self.make_export()
        (self.label().parent / "orphan.txt").write_text("", encoding="utf-8")
        self.assert_failure("LABEL_INVENTORY")

    def test_label_hash_changed(self):
        self.make_export()
        path = self.label()
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        self.assert_failure("LABEL_HASH")

    def test_illegal_yolo_class(self):
        self.make_export()
        self.edit_label("99 0.5 0.5 0.1 0.1", update_hash=True)
        self.assert_failure("YOLO_GEOMETRY", "类别 ID")

    def test_illegal_yolo_bbox(self):
        self.make_export()
        for line, message in (
            ("0 0.95 0.5 0.2 0.2", "越界"),
            ("0 0.5 0.5 0 0.2", "宽高"),
            ("0 NaN 0.5 0.2 0.2", "归一化"),
            ("0 0.5 0.5 0.2", "坐标数量"),
        ):
            with self.subTest(line=line):
                self.edit_label(line, update_hash=True)
                self.assert_failure("YOLO_GEOMETRY", message)

    def test_illegal_yolo_polygon(self):
        self.make_export("yolo_segmentation")
        for line, message in (
            ("0 0.1 0.1 0.8 0.8 0.8 0.1 0.1 0.7", "自相交"),
            ("0 0.1 0.1 0.2 0.2 0.2 0.2", "重复"),
            ("0 0.1 0.1 1.2 0.2 0.1 0.3", "归一化"),
            ("0 0.1 0.1 0.2 0.2", "三个坐标对"),
        ):
            with self.subTest(line=line):
                self.edit_label(line, update_hash=True)
                self.assert_failure("YOLO_GEOMETRY", message)

    def test_actual_object_count_mismatch(self):
        self.make_export()
        path = self.label()
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
        report = self.read_json(self.report)
        rel = path.relative_to(self.output).as_posix()
        row = next(r for r in report["items"] if r["label"] == rel)
        row["label_sha256"] = file_hash(path)
        self.write_json(self.report, report)
        self.assert_failure("OBJECT_COUNT")

    def test_wrong_yolo_task(self):
        self.make_export()
        self.assert_failure("INVALID_DATASET", "训练任务不一致", "segmentation")

    # COCO 的 ID、引用及几何检查。

    def test_coco_annotation_hash_changed(self):
        self.make_export("coco")
        path = self.coco_path()
        with path.open("a", encoding="utf-8") as f:
            f.write("\n")
        self.assert_failure("COCO_HASH")

    def test_coco_invalid_category(self):
        self.make_export("coco")
        data = self.read_json(self.coco_path())
        data["annotations"][0]["category_id"] = 999
        self.write_coco(data)
        self.assert_failure("COCO_ANNOTATION", "引用非法")

    def test_coco_invalid_image_reference(self):
        self.make_export("coco")
        data = self.read_json(self.coco_path())
        data["annotations"][0]["image_id"] = 99999
        self.write_coco(data)
        self.assert_failure("COCO_ANNOTATION", "引用非法")

    def test_coco_duplicate_annotation_id_across_splits(self):
        self.make_export("coco")
        train = self.read_json(self.coco_path())
        val = self.read_json(self.coco_path("val"))
        val["annotations"][0]["id"] = train["annotations"][0]["id"]
        self.write_coco(val, "val")
        self.assert_failure("COCO_ANNOTATION", "annotation_id 非法或重复")

    def test_coco_duplicate_image_id_across_splits(self):
        self.make_export("coco")
        train = self.read_json(self.coco_path())
        val = self.read_json(self.coco_path("val"))
        val["images"][0]["id"] = train["images"][0]["id"]
        self.write_coco(val, "val")
        self.assert_failure("COCO_IMAGE", "image_id 非法或重复")

    def test_coco_invalid_image_size(self):
        self.make_export("coco")
        data = self.read_json(self.coco_path())
        data["images"][0]["width"] += 1
        self.write_coco(data)
        self.assert_failure("COCO_IMAGE", "尺寸不一致")

    def test_coco_illegal_bbox(self):
        self.make_export("coco")
        data = self.read_json(self.coco_path())
        data["annotations"][0]["bbox"] = [95, 10, 10, 10]
        self.write_coco(data)
        self.assert_failure("COCO_ANNOTATION", "Bounding Box 越界")

    def test_coco_missing_polygon(self):
        self.make_export("coco")
        data = self.read_json(self.coco_path())
        data["annotations"][0]["segmentation"] = []
        self.write_coco(data)
        self.assert_failure("COCO_ANNOTATION", "缺少 Polygon")

    def test_coco_polygon_bbox_mismatch(self):
        self.make_export("coco")
        data = self.read_json(self.coco_path())
        data["annotations"][0]["bbox"][2] += 1
        self.write_coco(data)
        self.assert_failure("COCO_ANNOTATION", "Bounding Box 不一致")

    def test_coco_area_mismatch(self):
        self.make_export("coco")
        data = self.read_json(self.coco_path())
        data["annotations"][0]["area"] += 10
        self.write_coco(data)
        self.assert_failure("COCO_ANNOTATION", "area 与几何面积不一致")

    def test_coco_self_intersecting_polygon(self):
        self.make_export("coco")
        data = self.read_json(self.coco_path())
        data["annotations"][0]["segmentation"] = [
            [10, 10, 30, 30, 30, 10, 10, 25]
        ]
        self.write_coco(data)
        self.assert_failure("COCO_ANNOTATION", "自相交")

    def test_coco_extra_json(self):
        self.make_export("coco")
        self.write_json(self.output / "annotations" / "extra.json", {})
        self.assert_failure("COCO_INVENTORY")

    # 清单一致性、数据泄漏及报告安全。

    def test_manifest_object_count_changed(self):
        self.make_export()
        data = self.read_json(self.manifest)
        data["items"][0]["object_count"] += 1
        self.write_json(self.manifest, data)
        self.assert_failure("INVALID_DATASET", "划分清单不一致")

    def test_duplicate_report_entry(self):
        self.make_export()
        data = self.read_json(self.report)
        data["items"].append(data["items"][0])
        self.write_json(self.report, data)
        self.assert_failure("INVALID_DATASET", "重复条目")

    def test_duplicate_image_sha256_across_splits(self):
        self.make_export()
        data = self.read_json(self.manifest)
        first = next(r for r in data["items"] if r["split"] == "train")
        second = next(r for r in data["items"] if r["split"] == "val")
        a = self.output / "images" / "train" / Path(first["image"]).name
        b = self.output / "images" / "val" / Path(second["image"]).name
        shutil.copy2(a, b)
        second["source_image_sha256"] = first["source_image_sha256"]
        self.write_json(self.manifest, data)
        self.assert_failure("INVALID_DATASET", "完全重复图片")

    def test_group_csv_mismatch(self):
        self.make_export()
        path = self.output / "metadata" / "group_mapping.csv"
        text = path.read_text(encoding="utf-8-sig").replace("fish_0", "other_0")
        path.write_text(text, encoding="utf-8")
        self.assert_failure("INVALID_DATASET", "分组与 CSV 不一致")

    def test_cross_split_group_leakage(self):
        self.make_export()
        data = self.read_json(self.manifest)
        first = next(r for r in data["items"] if r["split"] == "train")
        second = next(r for r in data["items"] if r["split"] == "val")
        second["group_id"] = first["group_id"]
        self.write_json(self.manifest, data)

        path = self.output / "metadata" / "group_mapping.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if row["image_name"] == Path(second["image"]).name:
                row["group_id"] = first["group_id"]
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_name", "group_id"])
            writer.writeheader()
            writer.writerows(rows)

        self.assert_failure("INVALID_DATASET", "跨越多个子集")

    def test_unsafe_manifest_path(self):
        self.make_export()
        data = self.read_json(self.manifest)
        data["items"][0]["image"] = "../outside.png"
        self.write_json(self.manifest, data)
        self.assert_failure("INVALID_DATASET", "图片路径无效")

    def test_file_changed_during_validation(self):
        self.make_export()
        path = self.label()
        calls = 0

        def hash_then_change(p):
            nonlocal calls
            if Path(p) == path:
                calls += 1
                if calls == 2:
                    with path.open("a", encoding="utf-8") as f:
                        f.write("\n")
            return file_hash(p)

        with patch("zftail.services.dataset_integrity_checker.file_hash",
                   side_effect=hash_then_change):
            self.assert_failure("FILE_CHANGED", "文件内容发生变化")

    def test_validation_does_not_modify_dataset(self):
        self.make_export("coco")
        before = {
            p.relative_to(self.output): file_hash(p)
            for p in self.output.rglob("*") if p.is_file()
        }
        self.assert_pass("coco", "segmentation")
        after = {
            p.relative_to(self.output): file_hash(p)
            for p in self.output.rglob("*") if p.is_file()
        }
        self.assertEqual(before, after)

    def test_original_source_not_required(self):
        self.make_export()
        shutil.rmtree(self.images)
        shutil.rmtree(self.annotations)
        shutil.rmtree(self.configs)
        shutil.rmtree(self.root / "split")
        self.assert_pass("yolo_detection", "detection")

    def test_report_saved_without_overwrite(self):
        self.make_export()
        result = self.validate()
        path = self.output / "metadata" / "integrity_report.json"
        self.assertEqual(self.checker.save_report(result, path), path)
        self.assertEqual(self.read_json(path), result)
        digest = file_hash(path)
        with self.assertRaises(FileExistsError):
            self.checker.save_report(result, path)
        self.assertEqual(file_hash(path), digest)


if __name__ == "__main__":
    unittest.main()