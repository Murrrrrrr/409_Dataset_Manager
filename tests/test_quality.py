import json
import tempfile
import unittest

from pathlib import Path

from PIL import Image, ImageDraw

from zftail.services.quality_checker import (
    CheckStatus,
    QualityChecker,
)


PASS = CheckStatus.PASS
WARN = CheckStatus.WARNING
FAIL = CheckStatus.FAIL

RBC = "red_blood_cell"

BOX = "2 0.5 0.5 0.4 0.2\n"

POINTS = [
    [10, 10],
    [50, 10],
    [50, 50],
    [10, 50]
]

OUT = [
    [10, 10],
    [120, 10],
    [50, 50]
]


class TestQualityChecker(unittest.TestCase):

    def setUp(self):

        tmp = tempfile.TemporaryDirectory()

        self.addCleanup(tmp.cleanup)

        self.root = Path(tmp.name)

        self.img = self.root / "ZF001.jpg"
        self.ann = self.img.with_suffix(".json")
        self.cfg = self.root / "labels.json"

        im = Image.new(
            "RGB",
            (100, 100),
            "white"
        )

        draw = ImageDraw.Draw(im)

        for x in range(0, 100, 20):

            for y in range(0, 100, 20):

                if (x // 20 + y // 20) % 2 == 0:

                    draw.rectangle(
                        [x, y, x + 9, y + 9],
                        fill="black"
                    )

        im.save(self.img)

        names = [
            "vessel",
            "tissue_region",
            RBC,
            "white_blood_cell",
            "platelet"
        ]

        aliases = [
            [],
            [],
            ["rbc"],
            ["wbc"],
            ["plt"]
        ]

        classes = [
            dict(
                category_key=k,
                yolo_id=i,
                coco_id=i + 1,
                labelme_labels=[
                    k,
                    *aliases[i]
                ]
            )
            for i, k in enumerate(names)
        ]

        self.cfg.write_text(
            json.dumps({
                "classes": classes
            }),
            encoding="utf-8"
        )

        self.q = QualityChecker(
            min_brightness=0,
            max_brightness=255,
            min_contrast=0,
            min_sharpness=0
        )

    def labelme(
        self,
        points=POINTS,
        label=RBC,
        kind="polygon",
        name="ZF001.jpg"
    ):

        shapes = [] if points is None else [
            dict(
                label=label,
                points=points,
                shape_type=kind
            )
        ]

        data = dict(
            version="5.5.0",
            flags={},
            shapes=shapes,
            imagePath=name,
            imageHeight=100,
            imageWidth=100
        )

        self.ann.write_text(
            json.dumps(data),
            encoding="utf-8"
        )

        return self.q.check(
            self.img,
            self.ann,
            self.cfg
        )

    def yolo(
        self,
        text,
        kind=None,
        name="ZF001.txt"
    ):

        path = self.root / name

        path.write_text(
            text,
            encoding="utf-8"
        )

        return self.q.check(
            self.img,
            path,
            self.cfg,
            annotation_type=kind
        )

    def issue(
        self,
        report,
        code,
        status=FAIL
    ):

        self.assertEqual(
            report.overall_status,
            status
        )

        self.assertIn(
            (code, status),
            [
                (x.issue_type, x.status)
                for x in report.polygon_issues
            ]
        )

    def test_valid_image_and_annotation(self):

        r = self.labelme()

        self.assertEqual(
            r.overall_status,
            PASS
        )

        self.assertEqual(
            (
                r.image_width,
                r.image_height,
                r.fail_count
            ),
            (100, 100, 0)
        )

    def test_missing_image(self):

        self.assertEqual(
            self.q.check(
                self.root / "missing.jpg"
            ).overall_status,
            FAIL
        )

    def test_invalid_image(self):

        self.img.write_bytes(
            b"not an image"
        )

        self.assertEqual(
            self.q.check(
                self.img
            ).overall_status,
            FAIL
        )

    def test_missing_annotation(self):

        self.assertEqual(
            self.q.check(
                self.img
            ).overall_status,
            WARN
        )

    def test_invalid_json(self):

        self.ann.write_text(
            "{invalid json}",
            encoding="utf-8"
        )

        self.assertEqual(
            self.q.check(
                self.img,
                self.ann
            ).overall_status,
            FAIL
        )

    def test_image_name_mismatch(self):

        self.assertEqual(
            self.labelme(
                name="ZF002.jpg"
            ).overall_status,
            FAIL
        )

    def test_polygon_out_of_bounds(self):

        self.assertEqual(
            self.labelme(
                OUT
            ).overall_status,
            FAIL
        )

    def test_unknown_class(self):

        self.assertEqual(
            self.labelme(
                label="unknown_cell"
            ).overall_status,
            FAIL
        )

    def test_polygon_visualization_data(self):

        r = self.labelme()

        self.assertEqual(
            len(r.polygon_shapes),
            1
        )

        s = r.polygon_shapes[0]

        self.assertEqual(
            (
                s.shape_index,
                s.label,
                s.status
            ),
            (1, RBC, PASS)
        )

        self.assertEqual(
            r.polygon_issues,
            []
        )

    def test_out_of_bounds_polygon_has_structured_issue(self):

        r = self.labelme(OUT)

        self.issue(
            r,
            "out_of_bounds"
        )

        self.assertEqual(
            len(r.polygon_issues),
            1
        )

        x = r.polygon_issues[0]

        self.assertEqual(
            (
                x.shape_index,
                x.label,
                x.points[1]
            ),
            (
                1,
                RBC,
                (120.0, 10.0)
            )
        )

    def test_duplicate_vertices_are_warning(self):

        self.issue(
            self.labelme(
                POINTS[:3] + [POINTS[0]]
            ),
            "duplicate_vertices",
            WARN
        )

    def test_polygon_with_less_than_three_points(self):

        r = self.labelme(
            POINTS[:2]
        )

        self.issue(
            r,
            "insufficient_points"
        )

        self.assertEqual(
            r.polygon_shapes[0].status,
            FAIL
        )

    def test_zero_area_polygon(self):

        self.issue(
            self.labelme([
                [10, 10],
                [30, 30],
                [50, 50]
            ]),
            "zero_area"
        )

    def test_non_polygon_shape_is_warning(self):

        r = self.labelme(
            [
                [10, 10],
                [50, 50]
            ],
            kind="line"
        )

        self.issue(
            r,
            "non_polygon_shape",
            WARN
        )

        self.assertEqual(
            r.polygon_shapes[0].shape_type,
            "line"
        )

    def test_valid_yolo_detection(self):

        r = self.yolo(BOX)

        self.assertEqual(
            r.overall_status,
            PASS
        )

        self.assertEqual(
            (
                r.annotation_format,
                r.annotation_type
            ),
            (
                "yolo_txt",
                "detection"
            )
        )

        self.assertEqual(
            r.annotation_count,
            1
        )

        s = r.polygon_shapes[0]

        self.assertEqual(
            (
                s.label,
                s.shape_type
            ),
            (
                RBC,
                "rectangle"
            )
        )

    def test_valid_yolo_segmentation(self):

        r = self.yolo(
            "2 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n",
            "segmentation"
        )

        self.assertEqual(
            r.overall_status,
            PASS
        )

        self.assertEqual(
            (
                r.annotation_type,
                r.annotation_count
            ),
            (
                "segmentation",
                1
            )
        )

        self.assertEqual(
            r.polygon_shapes[0].points,
            list(map(tuple, POINTS))
        )

    def test_yolo_detection_bbox_out_of_bounds(self):

        self.issue(
            self.yolo(
                "2 0.05 0.5 0.2 0.2\n",
                "detection"
            ),
            "bbox_out_of_bounds"
        )

    def test_yolo_segmentation_duplicate_points_are_warning(self):

        text = (
            "2 0.1 0.1 0.5 0.1 "
            "0.5 0.5 0.1 0.1\n"
        )

        self.issue(
            self.yolo(
                text,
                "segmentation"
            ),
            "duplicate_polygon_points",
            WARN
        )

    def test_yolo_unknown_class_id(self):

        self.issue(
            self.yolo(
                "9 0.5 0.5 0.4 0.2\n",
                "detection"
            ),
            "unmapped_class_id"
        )

    def test_yolo_annotation_type_mismatch(self):

        r = self.yolo(
            BOX,
            "segmentation"
        )

        self.assertEqual(
            r.overall_status,
            FAIL
        )

        self.assertIn(
            ("txt_parse", FAIL),
            [
                (x.name, x.status)
                for x in r.checks
            ]
        )

    def test_empty_yolo_txt_with_explicit_type(self):

        r = self.yolo(
            "",
            "detection"
        )

        self.assertEqual(
            (
                r.overall_status,
                r.annotation_count
            ),
            (PASS, 0)
        )

        self.assertEqual(
            r.polygon_shapes,
            []
        )

    def test_yolo_txt_image_name_mismatch(self):

        self.assertEqual(
            self.yolo(
                BOX,
                "detection",
                "ZF002.txt"
            ).overall_status,
            FAIL
        )

    def test_yolo_segmentation_zero_area(self):

        text = (
            "2 0.1 0.1 0.3 0.3 "
            "0.5 0.5\n"
        )

        self.issue(
            self.yolo(
                text,
                "segmentation"
            ),
            "zero_area_polygon"
        )

    def test_legacy_cell(self):

        self.assertEqual(
            self.labelme(
                label="cell"
            ).overall_status,
            FAIL
        )

    def test_aliases(self):

        for label in (
            "rbc",
            "wbc",
            "plt"
        ):

            with self.subTest(label=label):

                self.assertEqual(
                    self.labelme(
                        label=label
                    ).overall_status,
                    PASS
                )

    def test_empty_labelme(self):

        r = self.labelme(None)

        self.assertEqual(
            (
                r.overall_status,
                r.annotation_count
            ),
            (PASS, 0)
        )


if __name__ == "__main__":

    unittest.main()