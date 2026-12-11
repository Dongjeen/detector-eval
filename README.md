# detector-eval: does a pretrained YOLO already find forks and scissors?

![CI](https://github.com/Dongjeen/detector-eval/actions/workflows/ci.yml/badge.svg)

In the Microsoft AI School vision course we **trained a custom detector** for forks and scissors with Azure Custom Vision, from 40 labelled photos. But "fork" and "scissors" are already two of the 80 COCO classes that YOLO models are trained on. So: **how well does an off-the-shelf YOLO do on the same 40 photos, with no training at all?**

This repo measures it. The detection metrics (IoU, matching, COCO Average Precision) are **written from scratch in NumPy** and checked against the official `pycocotools` implementation.

[한국어 README](README.ko.md)

## Results

| Model | fork AP50 | scissors AP50 | mAP50:95 | CPU time per image |
|---|---|---|---|---|
| YOLO26n (newest, nano) | **0.44** | 1.00 | 0.56 | 35 ms |
| **YOLO26s** (small) | **1.00** | **1.00** | **0.74** | 73 ms |
| YOLO26m (medium) | 0.94 | 1.00 | 0.73 | 194 ms |
| YOLO11n (previous generation, nano) | 0.94 | 1.00 | 0.74 | 37 ms |

*AP50: a box counts as correct if it overlaps the label by at least half (IoU ≥ 0.5); 1.0 is perfect. mAP50:95 averages over stricter IoU thresholds up to 0.95, so it also rewards tight boxes. Times are the median on one Windows laptop CPU (AMD), image size 640.*

![AP by model](figures/01_ap_by_model.png)

1. **No training needed for these two objects.** YOLO26s finds all 40 objects at the default confidence threshold (0.25). Its only extra box is a real pair of scissors at the edge of `scissors_1` that the dataset did not label (see below).
2. **The newest nano model has a blind spot: it calls forks toothbrushes.** YOLO26n's top guess for 15 of the 20 forks is the wrong class: *toothbrush* 9 times, *airplane* 6 times. At the default threshold it finds only 6 forks. The previous-generation YOLO11n, at the same speed, finds 19.
3. **Bigger is not better here.** YOLO26m is 2.7× slower than YOLO26s and slightly worse. It labels 4 forks as *scissors* with confidence above 0.25, one at 0.68.
4. **Scissors are easy for every model.** All four score AP50 = 1.00.

![Speed vs accuracy](figures/02_speed_vs_accuracy.png)

![YOLO26n's names for forks](figures/03_misnamed_forks.png)

## The 0.74 ceiling comes from the labels, not the models

No model gets past mAP50:95 ≈ 0.74. The gallery shows why: **the hand-drawn labels (green) are consistently a little larger than the objects**, and the detections (red) sit inside them.

![Lowest-overlap objects](figures/04_lowest_overlap.png)

- For the median object, **100%** of YOLO26s's box lies inside the label, and the label is **10% larger** in area for forks (8% for scissors).
- The models agree with **each other** far more than with the labels. The median IoU between YOLO26s and YOLO11n boxes is **0.98**. Between YOLO26s and the label it is **0.905**.
- Forks suffer more because many are thin and horizontal. The same few pixels of margin are a bigger share of a thin box, and IoU drops to 0.59 on `fork_16` and `fork_20`.

Two images also contain **a second, unlabelled pair of scissors** cut off at the left edge (`scissors_1`, `scissors_10`). A detector that finds them is scored as wrong. On a test set this small, label quality decides the top of the leaderboard.

## How it works

**IoU** ([`boxes.py`](src/deteval/boxes.py)): overlap area / union area, computed for every pair of boxes at once with NumPy broadcasting. Custom Vision labels are normalised `[left, top, width, height]` and are converted to pixel corners first.

**Average Precision** ([`metrics.py`](src/deteval/metrics.py)), the COCO way:
1. Sort all detections of a class by confidence, across all images.
2. Walk down the list. A detection is a true positive if it overlaps a still-unmatched label of that class with IoU ≥ threshold. Each label can be matched once, so a duplicate box is a false positive.
3. Track precision and recall after each detection. Make precision non-increasing from the right, sample it at 101 recall levels and average.

**Verified against pycocotools.** On random synthetic boxes, my AP50 and AP50:95 equal `COCOeval`'s to within 10⁻⁹ ([`test_deteval.py`](tests/test_deteval.py)). There are also hand-worked examples: a duplicate box is a false positive, and an IoU threshold of 0.3 vs 0.5 changes the verdict on the same box.

**Running the models once, evaluating forever.** [`scripts/run_yolo.py`](scripts/run_yolo.py) runs each model with COCO evaluation settings (confidence ≥ 0.001, up to 100 boxes) and saves every box to `data/detections/*.json`. Everything else reads those files, so the evaluation and CI need no PyTorch, GPU or model weights. A test also checks that `figures/results.json` is exactly what the code computes from them.

## Run it

```bash
git clone https://github.com/Dongjeen/detector-eval.git
cd detector-eval
pip install -e ".[dev]"
pytest -q                          # 15 tests: IoU, AP by hand, AP vs pycocotools, reproducibility
python -m deteval.experiments      # rebuilds every figure and figures/results.json
```

Re-run the detectors (downloads the YOLO weights, ~70 MB in total):

```bash
pip install -e ".[detect]"
python scripts/run_yolo.py
```

## Limits

- **40 easy photos.** Each has one object on a plain background. The results say pretrained YOLO is enough *for these two COCO classes in this setting*. Objects outside COCO, cluttered scenes or unusual angles are where custom training earns its cost.
- **No direct comparison with the Custom Vision model.** In class it was trained on these same 40 images, so scoring it on them would measure memorisation, not accuracy.
- **Timing is one CPU** (Windows 11, AMD), batch size 1, model inference only.

## Data and licences

- Images: Microsoft [Azure-Samples/cognitive-services-sample-data-files](https://github.com/Azure-Samples/cognitive-services-sample-data-files) (MIT). Boxes: the [Custom Vision object detection quickstart](https://learn.microsoft.com/azure/ai-services/custom-vision-service/quickstarts/object-detection). Details in [`data/NOTICE.md`](data/NOTICE.md).
- Models: [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 and YOLO11 (AGPL-3.0). The weights are downloaded at run time and are not included here; this repo contains only their output boxes.

## Project layout

```
src/deteval/
  boxes.py        box formats and vectorised IoU
  metrics.py      matching, precision-recall, COCO AP
  data.py         labels and saved detections
  experiments.py  every figure and number in this README
scripts/run_yolo.py   runs the models once and saves their boxes
data/             40 images, labels, saved detections
```

## Tools

Python · NumPy · Matplotlib · Ultralytics YOLO (detection run only) · pycocotools (tests) · pytest · GitHub Actions
