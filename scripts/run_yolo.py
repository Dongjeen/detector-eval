"""Run pretrained YOLO models on the 40 images and save every detection (run once, locally).

    pip install ultralytics
    python scripts/run_yolo.py

Writes data/detections/<model>.json. The evaluation only reads those files, so the results can be
reproduced (and CI can run) without ultralytics, PyTorch or the model weights. The weights are
downloaded by ultralytics and are not part of this repository.

Settings follow the COCO evaluation convention: a very low confidence threshold (0.001) and up
to 100 boxes per image, so the precision-recall curve can be drawn over every confidence level.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["yolo26n", "yolo26s", "yolo26m", "yolo11n"]


def main() -> None:
    import ultralytics
    from ultralytics import YOLO

    annotations = json.loads((ROOT / "data" / "annotations.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "data" / "detections"
    out_dir.mkdir(exist_ok=True)

    for name in MODELS:
        model = YOLO(f"{name}.pt")
        first = ROOT / "data" / next(iter(annotations["images"].values()))["file"]
        for _ in range(3):  # warm-up runs, not timed
            model.predict(first, conf=0.001, imgsz=640, max_det=100, device="cpu", verbose=False)

        images = {}
        for image_id, meta in annotations["images"].items():
            start = time.perf_counter()
            result = model.predict(
                ROOT / "data" / meta["file"], conf=0.001, imgsz=640, max_det=100, device="cpu", verbose=False
            )[0]
            elapsed_ms = (time.perf_counter() - start) * 1000
            b = result.boxes
            images[image_id] = {
                "ms_total": round(elapsed_ms, 2),
                "ms_inference": round(result.speed["inference"], 2),
                "boxes": [
                    [*(round(float(v), 2) for v in xyxy), round(float(score), 5), int(cls)]
                    for xyxy, score, cls in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())
                ],
            }
        payload = {
            "model": name,
            "ultralytics": ultralytics.__version__,
            "settings": {"imgsz": 640, "conf": 0.001, "max_det": 100, "device": "cpu"},
            "machine": {"cpu": platform.processor(), "system": platform.platform()},
            "box_format": "[x1, y1, x2, y2, score, class_id] in pixels",
            "names": {str(k): v for k, v in model.names.items()},
            "images": images,
        }
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        mean_ms = sum(v["ms_inference"] for v in images.values()) / len(images)
        print(f"{name}: {sum(len(v['boxes']) for v in images.values())} boxes, {mean_ms:.1f} ms/image -> {path}")


if __name__ == "__main__":
    main()
