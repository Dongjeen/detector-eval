"""Every figure and number in the README, from the saved detections (no model, no GPU).

python -m deteval.experiments
"""

from __future__ import annotations

import json
from collections import Counter

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from .boxes import iou_matrix  # noqa: E402
from .data import CLASSES, DATA, ROOT, available_models, load_annotations, load_run  # noqa: E402
from .metrics import ap, ap_50_95, match  # noqa: E402

FIG = ROOT / "figures"
DEFAULT_CONF = 0.25  # ultralytics' default confidence threshold
MODEL_COLORS = {"yolo26n": "#93c5fd", "yolo26s": "#3b82f6", "yolo26m": "#1e3a8a", "yolo11n": "#f59e0b"}
GREEN, RED = "#16a34a", "#dc2626"


def _style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


def operating_point(dets, gts, conf):
    """Precision, recall and counts when only detections with score >= conf are kept (IoU 0.5)."""
    kept = [d for d in dets if d.score >= conf]
    tp, _ = match(kept, gts, 0.5)
    n_tp = int(tp.sum())
    return {
        "precision": round(n_tp / max(len(kept), 1), 3),
        "recall": round(n_tp / len(gts), 3),
        "tp": n_tp,
        "fp": len(kept) - n_tp,
        "missed": len(gts) - n_tp,
    }


def top_guess(run, g):
    """The most confident detection of ANY class overlapping this ground-truth box (IoU >= 0.5)."""
    cands = [d for d in run.dets if d.image == g.image]
    if not cands:
        return None
    ious = iou_matrix(g.box, np.stack([d.box for d in cands]))[0]
    hits = [(d, i) for d, i in zip(cands, ious) if i >= 0.5]
    if not hits:
        return None
    d, i = max(hits, key=lambda h: h[0].score)
    return {"label": d.label, "score": round(d.score, 3), "iou": round(float(i), 3)}


def evaluate_model(run, gts):
    per_class = {}
    for c in CLASSES:
        g = [x for x in gts if x.label == c]
        d = run.of(c)
        best_f1 = max(
            (
                operating_point(d, g, t) | {"conf": round(t, 3)}
                for t in np.unique([x.score for x in d] + [DEFAULT_CONF])
            ),
            key=lambda o: 2 * o["precision"] * o["recall"] / max(o["precision"] + o["recall"], 1e-9),
        )
        per_class[c] = {
            "ap50": round(ap(d, g, 0.5), 3),
            "ap50_95": round(ap_50_95(d, g), 3),
            f"at_conf_{DEFAULT_CONF}": operating_point(d, g, DEFAULT_CONF),
            "best_f1": best_f1,
            "median_iou_of_matches": round(float(np.median(match(d, g, 0.5)[1] or [0])), 3),
        }
    ms = np.array(list(run.ms_inference.values()))
    return {
        "map50": round(float(np.mean([per_class[c]["ap50"] for c in CLASSES])), 3),
        "map50_95": round(float(np.mean([per_class[c]["ap50_95"] for c in CLASSES])), 3),
        "median_ms_inference": round(float(np.median(ms)), 1),
        "per_class": per_class,
        "top_guess": {
            c: dict(Counter((top_guess(run, g) or {"label": "nothing"})["label"] for g in gts if g.label == c))
            for c in CLASSES
        },
    }


def fig_scores(results, path):
    models = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(CLASSES))
    w = 0.8 / len(models)
    for ax, key, title in zip(
        axes, ["ap50", "ap50_95"], ["AP50 (box overlaps by half)", "AP50:95 (tight boxes rewarded)"]
    ):
        for j, m in enumerate(models):
            vals = [results[m]["per_class"][c][key] for c in CLASSES]
            bars = ax.bar(
                x + (j - (len(models) - 1) / 2) * w,
                vals,
                w * 0.92,
                color=MODEL_COLORS.get(m, "#6b7280"),
                label=f"{m} ({results[m]['median_ms_inference']:.0f} ms)",
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        ax.set_xticks(x, CLASSES)
        ax.set_ylim(0, 1.1)
        ax.set_title(title, loc="left", fontsize=11)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=9,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.93),
        ncol=len(labels),
        title="model (median CPU time per image)",
        title_fontsize=8,
        alignment="left",
    )
    fig.suptitle("Pretrained YOLO on 40 labelled photos, no extra training", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_speed(results, path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, r in results.items():
        x, y = r["median_ms_inference"], r["map50_95"]
        ax.scatter(x, y, s=120, color=MODEL_COLORS.get(m, "#6b7280"), zorder=3, edgecolor="white", linewidth=1.5)
        ax.annotate(f"{m}\nmAP50 {r['map50']:.2f}", (x, y), textcoords="offset points", xytext=(10, -4), fontsize=9)
    ax.set_xscale("log")
    ticks = [20, 50, 100, 200, 400]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(20, 400)
    ax.set_ylim(0, 1)
    ax.set_xlabel("median CPU time per image, ms (log scale)")
    ax.set_ylabel("mAP50:95 (forks and scissors)")
    ax.set_title(
        "Bigger is not better here: yolo26s is the best, and the newest nano model is the worst",
        loc="left",
        fontsize=10,
    )
    _style(ax, grid="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _show(ax, image, gt_box, det=None, title=""):
    ax.imshow(Image.open(DATA / "images" / f"{image}.jpg"))
    if gt_box is not None:
        x1, y1, x2, y2 = gt_box
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=GREEN, linewidth=2.5))
    if det is not None:
        b = det.box
        ax.add_patch(
            plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, color=RED, linewidth=2, linestyle="--")
        )
    ax.set_title(title, fontsize=8.5)
    ax.axis("off")


def fig_misnamed(run, gts, path, n=8):
    """Objects whose most confident overlapping detection has the wrong class name."""
    rows = []
    for g in gts:
        guess = top_guess(run, g)
        if guess and guess["label"] != g.label:
            cands = [
                d for d in run.dets if d.image == g.image and d.label == guess["label"] and d.score == guess["score"]
            ]
            d = max((d for d in run.dets if d.image == g.image and d.label == guess["label"]), key=lambda d: d.score)
            rows.append((g, d, cands))
    if not rows:
        return 0
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
    for ax, (g, d, _) in zip(axes.ravel(), rows[:n]):
        _show(ax, g.image, g.box, d, f"{g.image}: called '{d.label}' ({d.score:.2f})")
    for ax in axes.ravel()[len(rows[:n]) :]:
        ax.axis("off")
    fig.suptitle(
        f"{run.model}: {len(rows)} of 20 forks get a wrong name as the top guess (red dashed)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return len(rows)


def fig_gallery(run, gts, path, n=8):
    """Ground-truth objects with the lowest best-IoU for this model: green = label, red = best guess."""
    rows = []
    for g in gts:
        guess = None
        cands = [d for d in run.dets if d.image == g.image and d.score >= DEFAULT_CONF]
        if cands:
            ious = iou_matrix(g.box, np.stack([d.box for d in cands]))[0]
            k = int(np.argmax(ious))
            guess = (cands[k], float(ious[k]))
        rows.append((guess[1] if guess else 0.0, g, guess))
    rows.sort(key=lambda r: r[0])
    cols = 4
    fig, axes = plt.subplots(2, cols, figsize=(12, 5.2))
    for ax, (iou, g, guess) in zip(axes.ravel(), rows[:n]):
        ax.imshow(Image.open(DATA / "images" / f"{g.image}.jpg"))
        x1, y1, x2, y2 = g.box
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=GREEN, linewidth=2.5))
        if guess:
            d = guess[0]
            ax.add_patch(
                plt.Rectangle(
                    (d.box[0], d.box[1]),
                    d.box[2] - d.box[0],
                    d.box[3] - d.box[1],
                    fill=False,
                    color=RED,
                    linewidth=2,
                    linestyle="--",
                )
            )
            label = f"{d.label} {d.score:.2f}, IoU {iou:.2f}"
        else:
            label = f"nothing above {DEFAULT_CONF}"
        ax.set_title(f"{g.image}: {label}", fontsize=8.5)
        ax.axis("off")
    fig.suptitle(
        f"{run.model}: the {n} objects it overlaps least. Green = hand label, red dashed = detection: "
        "the labels are drawn with a margin",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def unmatched_confident(run, gts, conf=DEFAULT_CONF):
    """Detections of fork/scissors above conf that match no label (IoU < 0.5): the false positives."""
    out = []
    for c in CLASSES:
        g = [x for x in gts if x.label == c]
        kept = sorted((d for d in run.of(c) if d.score >= conf), key=lambda d: -d.score)
        tp, _ = match(kept, g, 0.5)
        out += [
            {"image": d.image, "label": d.label, "score": round(d.score, 3), "box": [round(v) for v in d.box]}
            for d, ok in zip(kept, tp)
            if not ok
        ]
    return out


def model_agreement(runs, gts, a, b):
    """Median IoU of two models' top boxes with each other, and of model a with the label."""

    def top(run, g):
        c = run.of(g.label)
        c = [d for d in c if d.image == g.image]
        return max(c, key=lambda d: d.score) if c else None

    between, with_label = [], []
    for g in gts:
        da, db = top(runs[a], g), top(runs[b], g)
        if da is None or db is None:
            continue
        between.append(iou_matrix(da.box, db.box)[0, 0])
        with_label.append(iou_matrix(da.box, g.box)[0, 0])
    return {
        "models": [a, b],
        "n": len(between),
        "median_iou_between_models": round(float(np.median(between)), 3),
        f"median_iou_{a}_vs_label": round(float(np.median(with_label)), 3),
    }


def label_margin(run, gts):
    """How the hand labels compare with the model's most confident same-class box."""
    from .boxes import area

    inside, ratio = {c: [] for c in CLASSES}, {c: [] for c in CLASSES}
    for g in gts:
        cands = [d for d in run.of(g.label) if d.image == g.image]
        if not cands:
            continue
        d = max(cands, key=lambda d: d.score)
        x1, y1 = max(d.box[0], g.box[0]), max(d.box[1], g.box[1])
        x2, y2 = min(d.box[2], g.box[2]), min(d.box[3], g.box[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        inside[g.label].append(inter / area(d.box)[0])
        ratio[g.label].append(area(g.box)[0] / area(d.box)[0])
    return {
        c: {
            "median_share_of_detection_inside_label": round(float(np.median(inside[c])), 3),
            "median_label_area_over_detection_area": round(float(np.median(ratio[c])), 3),
        }
        for c in CLASSES
    }


def main():
    FIG.mkdir(exist_ok=True)
    _, gts = load_annotations()
    models = available_models()
    if not models:
        raise SystemExit("no detections in data/detections: run  python scripts/run_yolo.py  first")
    order = [m for m in MODEL_COLORS if m in models] + [m for m in models if m not in MODEL_COLORS]
    runs = {m: load_run(m) for m in order}
    results = {m: evaluate_model(run, gts) for m, run in runs.items()}
    fig_scores(results, FIG / "01_ap_by_model.png")
    fig_speed(results, FIG / "02_speed_vs_accuracy.png")
    smallest = order[0]
    best = max(order, key=lambda m: (results[m]["map50_95"], -results[m]["median_ms_inference"]))
    n_misnamed = fig_misnamed(runs[smallest], [g for g in gts if g.label == "fork"], FIG / "03_misnamed_forks.png")
    fig_gallery(runs[best], gts, FIG / "04_lowest_overlap.png")
    out = {
        "n_images": len({g.image for g in gts}),
        "n_objects": {c: sum(g.label == c for g in gts) for c in CLASSES},
        "models": results,
        "best_model": best,
        "label_margin_vs_best_model": label_margin(runs[best], gts),
        "misnamed_forks_by_smallest_model": {"model": smallest, "count": n_misnamed},
        "unmatched_confident": {m: unmatched_confident(runs[m], gts) for m in order},
        "agreement": model_agreement(runs, gts, best, [m for m in order if m != best][-1]) if len(order) > 1 else None,
        "ultralytics": runs[smallest].meta["ultralytics"],
        "machine": runs[smallest].meta["machine"],
    }
    (FIG / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for m, r in results.items():
        pc = r["per_class"]
        print(
            f"{m:8s} mAP50 {r['map50']:.3f}  mAP50:95 {r['map50_95']:.3f}  {r['median_ms_inference']:.0f} ms  "
            f"fork AP50 {pc['fork']['ap50']:.2f}  scissors AP50 {pc['scissors']['ap50']:.2f}  guesses {r['top_guess']}"
        )


if __name__ == "__main__":
    main()
