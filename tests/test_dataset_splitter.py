import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from zftail.services.dataset_splitter import DatasetSplitter, DatasetSplitError
from zftail.services.review_record_service import ReviewRecordService


class DatasetSplitterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.ann = self.root / "annotations"
        self.images.mkdir()
        self.ann.mkdir()
        self.splitter = DatasetSplitter()
        self.ratios = {"train": 70, "val": 20, "test": 10}
        for i in range(10):
            name = f"img_{i:02d}"
            Image.new("RGB", (30, 30), (i * 20, 50, 100)).save(self.images / f"{name}.png")
            (self.ann / f"{name}.json").write_text(json.dumps({
                "imagePath": f"{name}.png", "imageWidth": 30, "imageHeight": 30,
                "shapes": [{"label": "rbc", "shape_type": "polygon",
                            "points": [[1, 1], [10, 1], [10, 10]]}]
            }), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def plan(self, **kwargs):
        args = dict(image_folder=self.images, annotation_folder=self.ann,
                    annotation_format="labelme_json", ratios=self.ratios, seed=42)
        args.update(kwargs)
        return self.splitter.build_plan(**args)

    def test_random_reproducible(self):
        a, b = self.plan(), self.plan()
        self.assertEqual(a.items, b.items)
        self.assertEqual([a.preview()[s]["images"] for s in ("train", "val", "test")],
                         [7, 2, 1])
        self.assertEqual(len({x.image for x in a.items}), 10)

    def test_groups_not_split(self):
        groups = self.root / "groups.csv"
        with groups.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_name", "group_id"])
            for i in range(10):
                w.writerow([f"img_{i:02d}.png", f"fish_{i//2}"])
        plan = self.plan(mode="group", group_csv=groups)
        self.assertEqual(len(plan.items), 10)
        for group in {x.group_id for x in plan.items}:
            self.assertEqual(len({x.split for x in plan.items if x.group_id == group}), 1)
        self.assertTrue(all(v["images"] > 0 for v in plan.preview().values()))

    def test_missing_group_fails(self):
        csv_path = self.root / "groups.csv"
        csv_path.write_text("image_name,group_id\nimg_00.png,fish_1\n", encoding="utf-8")
        with self.assertRaises(DatasetSplitError):
            self.plan(mode="group", group_csv=csv_path)

    def test_duplicate_content_excluded(self):
        shutil.copy2(self.images / "img_00.png", self.images / "img_01.png")
        plan = self.plan()
        self.assertEqual(len(plan.items), 8)
        self.assertFalse(any(x.image.name in ("img_00.png", "img_01.png") for x in plan.items))
        self.assertTrue(any("SHA-256" in x["reason"] for x in plan.issues))

    def test_missing_annotation_distinguished_from_empty(self):
        (self.ann / "img_00.json").unlink()
        p = self.ann / "img_01.json"
        doc = json.loads(p.read_text())
        doc["shapes"] = []
        p.write_text(json.dumps(doc))
        self.assertEqual(len(self.plan().items), 9)
        full = self.plan(include_missing=True)
        self.assertEqual(sum(x.annotation is None for x in full.items), 1)
        self.assertEqual(sum(x.annotation is not None and x.object_count == 0 for x in full.items), 1)

    def test_malformed_annotation_excluded(self):
        (self.ann / "img_00.json").write_text("{broken")
        plan = self.plan()
        self.assertEqual(len(plan.items), 9)
        self.assertTrue(any(x["file"] == "img_00.png" for x in plan.issues))

    def test_duplicate_stem_excluded(self):
        Image.new("RGB", (30, 30), (200, 200, 200)).save(self.images / "img_00.jpg")
        plan = self.plan()
        self.assertEqual(len(plan.items), 9)
        self.assertFalse(any(x.image.stem == "img_00" for x in plan.items))

    def test_review_filter(self):
        review = ReviewRecordService(self.images)
        review.save_records({"img_00.png": {"review_status": "REJECTED"},
                             "img_01.png": {"review_status": "APPROVED"}})
        self.assertEqual(len(self.plan().items), 9)
        approved = self.plan(review_filter="approved_only",
                             ratios={"train": 100, "val": 0, "test": 0})
        self.assertEqual([x.image.name for x in approved.items], ["img_01.png"])

    def test_export_and_source_unchanged(self):
        original = (self.ann / "img_00.json").read_bytes()
        plan = self.plan()
        manifest_path = self.splitter.execute_plan(plan, self.root / "out")
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(len(manifest["items"]), 10)
        for row in manifest["items"]:
            image = self.root / "out" / row["image"]
            annotation = self.root / "out" / row["annotation"]
            self.assertTrue(image.is_file())
            doc = json.loads(annotation.read_text())
            self.assertEqual((annotation.parent / doc["imagePath"]).resolve(), image.resolve())
        self.assertEqual((self.ann / "img_00.json").read_bytes(), original)
        with self.assertRaises(DatasetSplitError):
            self.splitter.execute_plan(plan, self.root / "out")
        with self.assertRaises(DatasetSplitError):
            self.splitter.execute_plan(plan, self.images / "out")

    def test_changed_source_blocks_export(self):
        plan = self.plan()
        Image.new("RGB", (30, 30), (255, 0, 0)).save(self.images / "img_00.png")
        with self.assertRaises(DatasetSplitError):
            self.splitter.execute_plan(plan, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_yolo_detection_and_segmentation(self):
        for fmt, line in (("yolo_detection", "0 0.5 0.5 0.2 0.2"),
                          ("yolo_segmentation", "0 0.1 0.1 0.5 0.1 0.5 0.5")):
            labels = self.root / fmt
            labels.mkdir()
            for image in self.images.iterdir():
                (labels / (image.stem + ".txt")).write_text(line + "\n")
            plan = self.plan(annotation_folder=labels, annotation_format=fmt)
            self.assertEqual(len(plan.items), 10)
            self.assertTrue(all(x.object_count == 1 for x in plan.items))
            manifest = self.splitter.execute_plan(plan, self.root / ("out_" + fmt))
            rows = json.loads(manifest.read_text())["items"]
            self.assertTrue(all("/labels/" in x["annotation"] for x in rows))

    def test_review_changed_blocks_export(self):
        plan = self.plan()
        ReviewRecordService(self.images).save_records({
            "img_00.png": {"review_status": "REJECTED"}})
        with self.assertRaises(DatasetSplitError):
            self.splitter.execute_plan(plan, self.root / "out")

    def test_config_changed_blocks_export(self):
        config = self.root / "labels.json"
        config.write_text("{}")
        plan = self.plan(labels_path=config)
        config.write_text('{"changed": true}')
        with self.assertRaises(DatasetSplitError):
            self.splitter.execute_plan(plan, self.root / "out")

    def test_same_folder(self):
        for path in self.ann.iterdir():
            shutil.copy2(path, self.images / path.name)
        plan = self.plan(annotation_folder=self.images)
        self.assertEqual(len(plan.items), 10)

    def test_invalid_ratio(self):
        with self.assertRaises(DatasetSplitError):
            self.plan(ratios={"train": 70, "val": 30, "test": 10})

    def test_group_template_not_overwritten(self):
        path = self.root / "groups.csv"
        self.splitter.write_group_template(self.images, path)
        with self.assertRaises(FileExistsError):
            self.splitter.write_group_template(self.images, path)


if __name__ == "__main__":
    unittest.main()
