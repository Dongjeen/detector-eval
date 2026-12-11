import contextlib
import io
import json

import numpy as np
import pytest

from deteval.boxes import iou_matrix, ltwh_norm_to_xyxy
from deteval.data import CLASSES, available_models, load_annotations, load_run
from deteval.metrics import GT, Det, ap, ap_50_95, match, pr_curve

# ---------- boxes ----------


def test_iou_by_hand():
    a = np.array([0, 0, 10, 10])
    assert iou_matrix(a, a)[0, 0] == 1.0
    assert iou_matrix(a, [20, 20, 30, 30])[0, 0] == 0.0
    # overlap 5x10 = 50, union 100 + 100 - 50 = 150
    assert iou_matrix(a, [5, 0, 15, 10])[0, 0] == pytest.approx(1 / 3)
    # a box inside another: 25 / 100
    assert iou_matrix(a, [0, 0, 5, 5])[0, 0] == pytest.approx(0.25)


def test_iou_matrix_shape_and_symmetry():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, (5, 2))
    a = np.hstack([xy, xy + rng.uniform(1, 50, (5, 2))])
    assert iou_matrix(a, a[:3]).shape == (5, 3)
    np.testing.assert_allclose(iou_matrix(a, a), iou_matrix(a, a).T)


def test_custom_vision_box_conversion():
    # left 0.25, top 0.5, width 0.5, height 0.25 on an 800 x 600 image
    np.testing.assert_allclose(ltwh_norm_to_xyxy([0.25, 0.5, 0.5, 0.25], 800, 600), [200, 300, 600, 450])


# ---------- AP ----------


def _gt(image, box):
    return GT(image, np.array(box, dtype=float), "x")


def _det(image, box, score):
    return Det(image, np.array(box, dtype=float), score, "x")


def test_perfect_detector_scores_one():
    gts = [_gt(f"i{k}", [0, 0, 10, 10]) for k in range(5)]
    dets = [_det(f"i{k}", [0, 0, 10, 10], 0.9) for k in range(5)]
    assert ap(dets, gts) == 1.0 and ap_50_95(dets, gts) == 1.0


def test_duplicate_detection_is_a_false_positive():
    gts = [_gt("i", [0, 0, 10, 10])]
    dets = [_det("i", [0, 0, 10, 10], 0.9), _det("i", [0, 0, 10, 10], 0.8)]
    tp, _ = match(dets, gts, 0.5)
    assert tp.tolist() == [True, False]


def test_iou_threshold_decides_true_positive():
    gts = [_gt("i", [0, 0, 10, 10])]
    loose = [_det("i", [5, 0, 15, 10], 0.9)]  # IoU 1/3
    assert ap(loose, gts, 0.3) == 1.0
    assert ap(loose, gts, 0.5) == 0.0


def test_ap_by_hand():
    # 2 objects; detections by score: right, wrong, right -> precision 1, 1/2, 2/3 at recall 0.5, 0.5, 1
    gts = [_gt("a", [0, 0, 10, 10]), _gt("b", [0, 0, 10, 10])]
    dets = [_det("a", [0, 0, 10, 10], 0.9), _det("c", [0, 0, 10, 10], 0.8), _det("b", [0, 0, 10, 10], 0.7)]
    curve = pr_curve(dets, gts)
    np.testing.assert_allclose(curve.precision, [1, 0.5, 2 / 3])
    np.testing.assert_allclose(curve.recall, [0.5, 0.5, 1])
    # 101-point interpolation: recall 0..0.5 (51 points) -> 1.0, recall 0.51..1 (50 points) -> 2/3
    assert ap(dets, gts) == pytest.approx((51 * 1 + 50 * 2 / 3) / 101)


def test_matches_pycocotools():
    """Independent check against the official COCO evaluation code on random data."""
    COCO = pytest.importorskip("pycocotools.coco").COCO
    COCOeval = pytest.importorskip("pycocotools.cocoeval").COCOeval
    rng = np.random.default_rng(1)

    def box():
        x, y = rng.uniform(0, 600, 2)
        w, h = rng.uniform(20, 200, 2)
        return np.array([x, y, x + w, y + h])

    def xywh(b):
        return [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]

    for _ in range(5):
        gts, dets = [], []
        images = [f"im{i}" for i in range(15)]
        for im in images:
            for _ in range(rng.integers(0, 3)):
                g = box()
                gts.append(_gt(im, g))
                for _ in range(rng.integers(0, 3)):  # detections near the object
                    b = g + rng.normal(0, 15, 4)
                    b = np.array([min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])])
                    dets.append(_det(im, b, float(rng.uniform())))
            for _ in range(rng.integers(0, 3)):  # unrelated detections
                dets.append(_det(im, box(), float(rng.uniform())))

        ids = {im: i + 1 for i, im in enumerate(images)}
        coco_gt = {
            "images": [{"id": i, "width": 816, "height": 612} for i in ids.values()],
            "categories": [{"id": 1, "name": "x"}],
            "annotations": [
                {
                    "id": k + 1,
                    "image_id": ids[g.image],
                    "category_id": 1,
                    "bbox": xywh(g.box),
                    "area": xywh(g.box)[2] * xywh(g.box)[3],
                    "iscrowd": 0,
                }
                for k, g in enumerate(gts)
            ],
        }
        coco_dets = [{"image_id": ids[x.image], "category_id": 1, "bbox": xywh(x.box), "score": x.score} for x in dets]
        with contextlib.redirect_stdout(io.StringIO()):
            c = COCO()
            c.dataset = coco_gt
            c.createIndex()
            e = COCOeval(c, c.loadRes(coco_dets), "bbox")
            e.params.areaRng = [[0, 1e10]] * 4  # no small/medium/large split
            e.evaluate()
            e.accumulate()
            e.summarize()
        assert ap(dets, gts, 0.5) == pytest.approx(e.stats[1], abs=1e-9)
        assert ap_50_95(dets, gts) == pytest.approx(e.stats[0], abs=1e-9)


# ---------- data and pipeline ----------


def test_annotations():
    ann, gts = load_annotations()
    assert len(ann["images"]) == 40
    assert {c: sum(g.label == c for g in gts) for c in CLASSES} == {"fork": 20, "scissors": 20}
    for g in gts:
        x1, y1, x2, y2 = g.box
        assert 0 <= x1 < x2 <= 817 and 0 <= y1 < y2 <= 613


def test_pipeline_on_a_fake_run(tmp_path):
    """A fake model that finds every object exactly, plus one confident wrong box per image."""
    from deteval.experiments import evaluate_model

    _, gts = load_annotations()
    images = {}
    for g in gts:
        cls = 42 if g.label == "fork" else 76
        images[g.image] = {"ms_inference": 10.0, "boxes": [[*g.box.tolist(), 0.9, cls], [0, 0, 50, 50, 0.95, cls]]}
    payload = {
        "model": "fake",
        "ultralytics": "-",
        "settings": {},
        "machine": {},
        "names": {"42": "fork", "76": "scissors"},
        "images": images,
    }
    (tmp_path / "fake.json").write_text(json.dumps(payload))
    res = evaluate_model(load_run("fake", tmp_path), gts)
    # the wrong boxes are more confident, so precision starts low and AP is below 1
    assert 0.4 < res["per_class"]["fork"]["ap50"] < 1.0
    assert res["per_class"]["fork"]["at_conf_0.25"]["recall"] == 1.0
    assert res["top_guess"]["scissors"] == {"scissors": 20}


@pytest.mark.skipif(not available_models(), reason="no saved detections")
@pytest.mark.parametrize("model", available_models() or ["none"])
def test_saved_detections_are_complete(model):
    run = load_run(model)
    _, gts = load_annotations()
    assert set(run.ms_inference) == {g.image for g in gts}
    assert all(0 < d.score <= 1 and d.box[2] > d.box[0] and d.box[3] > d.box[1] for d in run.dets)


@pytest.mark.skipif(not available_models(), reason="no saved detections")
def test_committed_results_are_reproducible():
    """figures/results.json must be exactly what the code computes from the committed detections."""
    from pathlib import Path

    from deteval.experiments import evaluate_model

    saved = json.loads((Path(__file__).resolve().parents[1] / "figures" / "results.json").read_text())
    _, gts = load_annotations()
    for model in available_models():
        fresh = evaluate_model(load_run(model), gts)
        for key in ("map50", "map50_95", "top_guess"):
            assert fresh[key] == saved["models"][model][key], (model, key)
