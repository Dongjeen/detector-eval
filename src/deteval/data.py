"""Load the labelled images and the saved YOLO detections."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .boxes import ltwh_norm_to_xyxy
from .metrics import GT, Det

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CLASSES = ("fork", "scissors")  # both are among the 80 COCO classes YOLO is trained on


@dataclass
class Run:
    model: str
    names: dict[int, str]
    dets: list[Det]  # every detection, every class
    ms_inference: dict[str, float]
    meta: dict

    def of(self, label: str) -> list[Det]:
        return [d for d in self.dets if d.label == label]


def load_annotations(path: Path = DATA / "annotations.json") -> tuple[dict, list[GT]]:
    ann = json.loads(path.read_text(encoding="utf-8"))
    gts = []
    for image_id, meta in ann["images"].items():
        for obj in meta["objects"]:
            gts.append(GT(image_id, ltwh_norm_to_xyxy(obj["box_ltwh"], meta["width"], meta["height"]), obj["class"]))
    return ann, gts


def available_models(folder: Path = DATA / "detections") -> list[str]:
    return sorted(p.stem for p in folder.glob("*.json")) if folder.exists() else []


def load_run(model: str, folder: Path = DATA / "detections") -> Run:
    raw = json.loads((folder / f"{model}.json").read_text(encoding="utf-8"))
    names = {int(k): v for k, v in raw["names"].items()}
    dets = [
        Det(image_id, np.array(b[:4], dtype=float), float(b[4]), names[int(b[5])])
        for image_id, img in raw["images"].items()
        for b in img["boxes"]
    ]
    ms = {image_id: img["ms_inference"] for image_id, img in raw["images"].items()}
    meta = {k: raw[k] for k in ("ultralytics", "settings", "machine")}
    return Run(raw["model"], names, dets, ms, meta)
