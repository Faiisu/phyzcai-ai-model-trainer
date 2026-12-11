"""Evaluate a collar detector (ONNX or .nam) on the frozen GT set or on a split's val part.

  .venv-vision/bin/python vision/tools/scripts/eval.py --model <onnx|nam> [--kind auto|rtmdet|yolo] \
      [--preprocess letterbox|stretch] --set gt|val [--split split_v1] --name <name> [--gpu 0] \
      [--viz 3] [--out DIR] [--conf 0.001] [--cuda-opt KEY=VALUE ...] [--gpu-pre off|resize_cpu|full]
  .venv-vision/bin/python vision/tools/scripts/eval.py --summarize      # -> runs/baselines/baselines.md

--set gt  = FROZEN GT set (report only). --set val = the `val` part of splits/<split>.json
(collar_labelled_data), the set to use for model selection.
Writes vision/runs/baselines/<name>/ (or --out DIR): metrics.json, predictions.json,
errors/{fn,fp}/*.jpg + errors/index.csv, and (with --viz K) viz/*.jpg with GT green + preds>=0.4 red.
Exits non-zero on missing/unreadable images, image size mismatch, or zero predictions.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vision/
from collar import paths, data                                 # noqa: E402  (paths loads vision/.env)
from collar import infer, metrics                              # noqa: E402

import cv2                                                     # noqa: E402
import numpy as np                                             # noqa: E402

OUT_ROOT = paths.RUNS / "baselines"
EXPECTED = {"gt": (200, 156), ("val", "split_v1"): (120, 82)}
GREEN, RED = (0, 200, 0), (0, 0, 255)


def die(msg: str):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def load_set(name: str, split: str = "split_v1"):
    if name == "gt":
        samples = data.load(paths.GT)
        gts = coco_boxes(paths.GT, samples)
        key = "gt"
    elif name == "val":
        samples = data.eval_set("val", split)              # val part of splits/<split>.json
        if not samples:
            die(f"split {split} has an empty val set")
        gts = coco_boxes(paths.LABELLED, samples)
        key = ("val", split)
    else:
        die(f"unknown --set {name} (use gt or val)")
    n_img, n_box = len(samples), sum(int((g[:, 4] == paths.COLLAR).sum()) for g in gts)
    if key in EXPECTED and (n_img, n_box) != EXPECTED[key]:
        die(f"{name} set has {n_img} images / {n_box} collar boxes, expected {EXPECTED[key]}")
    return samples, gts


def coco_boxes(dataset_dir: Path, samples) -> list[np.ndarray]:
    """GT boxes [M,5] (x1,y1,x2,y2,cls px) per sample, taken from annotations_coco.json.

    data.load() Sample.boxes are only trusted if they agree with the COCO file: as of
    2026-12-02 data._box_px reads `bbox_norm` as YOLO cx,cy,w,h, but in these datasets
    bbox_norm is normalized x1,y1,x2,y2 (it equals bbox_px / (W,H) and the COCO bbox exactly),
    so Sample.boxes are wrong. The COCO file is the authority here.
    """
    coco = json.loads((dataset_dir / "annotations_coco.json").read_text())
    cat = {c["id"]: paths.CLASSES.index(c["name"]) for c in coco["categories"]}
    id_by_name = {im["file_name"]: im["id"] for im in coco["images"]}
    per = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        per.setdefault(a["image_id"], []).append([x, y, x + w, y + h, cat[a["category_id"]]])
    out, bad = [], 0
    for s in samples:
        if s.image.name not in id_by_name:
            die(f"{s.image.name} not in {dataset_dir}/annotations_coco.json")
        g = np.array(sorted(per.get(id_by_name[s.image.name], [])), np.float64).reshape(-1, 5)
        mine = np.array(sorted(s.boxes), np.float64).reshape(-1, 5)
        if mine.shape != g.shape or (len(g) and np.abs(mine - g).max() > 1.0):
            bad += 1
        out.append(g)
    if bad:
        print(f"WARNING: data.load() boxes disagree with annotations_coco.json on {bad}/{len(samples)} "
              "images; using the COCO boxes (see coco_boxes docstring)", file=sys.stderr)
    return out


def read_image(s: data.Sample) -> np.ndarray:
    if not s.image.exists():
        die(f"missing image {s.image}")
    img = cv2.imread(str(s.image), cv2.IMREAD_COLOR)
    if img is None:
        die(f"unreadable image {s.image}")
    if img.shape[:2] != (s.height, s.width):
        die(f"{s.sample_id}: image is {img.shape[1]}x{img.shape[0]}, annotation says {s.width}x{s.height}")
    return img


def run_model(backend, samples):
    preds, times = [], []
    warm = read_image(samples[0])
    for _ in range(3):
        backend.predict(warm)
    for s in samples:
        img = read_image(s)
        t0 = time.perf_counter()
        b, sc, lb = backend.predict(img)
        times.append((time.perf_counter() - t0) * 1000)
        if b.ndim != 2 or b.shape[1] != 4 or len(b) != len(sc) or len(b) != len(lb):
            die(f"backend returned inconsistent shapes {b.shape} {sc.shape} {lb.shape}")
        preds.append({"boxes": b.astype(np.float64), "scores": sc.astype(np.float64), "labels": lb.astype(np.int64)})
    return preds, times


# ---------------------------------------------------------------- drawing

def _crop(img, box, others_gt, others_pred, color, label):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side_w, side_h = max(3 * (x2 - x1), 128), max(3 * (y2 - y1), 128)
    X1, Y1 = int(max(0, cx - side_w / 2)), int(max(0, cy - side_h / 2))
    X2, Y2 = int(min(w, cx + side_w / 2)), int(min(h, cy + side_h / 2))
    vis = img.copy()
    for g in others_gt:
        cv2.rectangle(vis, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), GREEN, 1)
    for p in others_pred:
        cv2.rectangle(vis, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), RED, 1)
    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    c = vis[Y1:Y2, X1:X2]
    scale = max(1.0, 256 / max(1, min(c.shape[:2])))
    if scale > 1:
        c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.putText(c, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    cv2.putText(c, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return c


def write_errors(out: Path, samples, gts, preds, cap: int = 100, thr: float = metrics.DEPLOY_THR):
    fn_rows, fp_rows = [], []
    for i, s in enumerate(samples):
        g, b, sc = metrics._cls(gts[i], preds[i], metrics.COLLAR, thr)
        pg, piou, gp = metrics.greedy_match(g, b, sc)
        allc = preds[i]["labels"] == metrics.COLLAR
        ab, asc = preds[i]["boxes"][allc], preds[i]["scores"][allc]
        iou_all = metrics.iou_matrix(g, ab)
        iou_thr_preds = metrics.iou_matrix(b, g)
        for j in np.where(gp < 0)[0]:
            ok = iou_all[j] >= metrics.IOU_MATCH if len(ab) else np.zeros(0, bool)
            best_score = float(asc[ok].max()) if ok.any() else 0.0     # best sub-threshold overlapping pred
            best_iou = float(iou_all[j].max()) if len(ab) else 0.0
            w = g[j][2] - g[j][0]
            fn_rows.append(dict(type="FN", i=i, box=g[j], score=best_score, iou=best_iou, width=float(w)))
        for k in np.where(pg < 0)[0]:
            best_iou = float(iou_thr_preds[k].max()) if len(g) else 0.0
            fp_rows.append(dict(type="FP", i=i, box=b[k], score=float(sc[k]), iou=best_iou,
                                width=float(b[k][2] - b[k][0])))
    fp_rows.sort(key=lambda r: -r["score"])
    ed = out / "errors"
    for sub in ("fn", "fp"):
        (ed / sub).mkdir(parents=True, exist_ok=True)
        for f in (ed / sub).glob("*.jpg"):
            f.unlink()
    cache = {}
    with open(ed / "index.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["type", "file", "source", "sample_id", "x1", "y1", "x2", "y2", "width",
                     "score", "iou", "note"])
        for rows, sub in ((fn_rows, "fn"), (fp_rows, "fp")):
            for n, r in enumerate(rows):
                s = samples[r["i"]]
                fname = ""
                if n < cap:
                    fname = f"{sub}/{n:03d}_{s.source}_{s.sample_id[:60]}_s{r['score']:.2f}_iou{r['iou']:.2f}.jpg"
                    if r["i"] not in cache:
                        cache = {r["i"]: read_image(s)}
                    g, b, _ = metrics._cls(gts[r["i"]], preds[r["i"]], metrics.COLLAR, thr)
                    color = GREEN if r["type"] == "FN" else RED
                    lab = f"{r['type']} s={r['score']:.2f} iou={r['iou']:.2f} w={r['width']:.0f}"
                    cv2.imwrite(str(ed / fname), _crop(cache[r["i"]], r["box"], g, b, color, lab))
                note = ("FN score=best pred (any score) with IoU>=0.5; iou=best IoU vs any pred"
                        if r["type"] == "FN" else "iou=best IoU vs GT")
                wr.writerow([r["type"], fname, s.source, s.sample_id, *[f"{v:.1f}" for v in r["box"]],
                             f"{r['width']:.1f}", f"{r['score']:.4f}", f"{r['iou']:.3f}", note])
    return len(fn_rows), len(fp_rows)


def write_viz(out: Path, samples, gts, preds, k: int, thr: float = metrics.DEPLOY_THR):
    vd = out / "viz"
    vd.mkdir(parents=True, exist_ok=True)
    picks = [i for i, g in enumerate(gts) if len(g)]
    picks = [picks[int(j)] for j in np.linspace(0, len(picks) - 1, k)] if picks else []
    for i in picks:
        s = samples[i]
        img = read_image(s)
        for g in gts[i]:
            cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), GREEN, 3)
        p = preds[i]
        for box, sc, lb in zip(p["boxes"], p["scores"], p["labels"]):
            if sc < thr:
                continue
            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), RED, 2)
            cv2.putText(img, f"{int(lb)}:{sc:.2f}", (int(box[0]), max(12, int(box[1]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
        cv2.imwrite(str(vd / f"{s.source}_{s.sample_id[:60]}.jpg"), img)


# ---------------------------------------------------------------- summary

def _f(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def summarize(root: Path = OUT_ROOT):
    runs = []
    for mj in sorted(root.glob("*/metrics.json")):
        runs.append(json.loads(mj.read_text()))
    if not runs:
        die(f"no metrics.json under {root}")
    wb = [n for n, *_ in metrics.WIDTH_BUCKETS]
    L = ["# Collar detector baselines on the frozen GT set", "",
         f"GT: `vision/dataset/collar_ground_truth`, {runs[0]['n_images']} images, "
         f"{runs[0]['n_gt_collar']} Manager_Collar boxes, {runs[0]['n_gt_sleeve']} sleeve boxes. "
         "Matching: greedy one-to-one by score, IoU>=0.5, class 0 only. mAP = pycocotools on all "
         "class-0 predictions. Deploy threshold 0.4. ms/img = preprocess+ONNX+postprocess, batch 1, image "
         "decode excluded, onnxruntime providers: "
         + "; ".join(sorted({f"{r['name']}={r['providers'][0]}" for r in runs})) + ". "
         "(onnxruntime-gpu 1.18.0 CUDA-12 build; CUDAExecutionProvider = GPU time, CPUExecutionProvider "
         "= runs made on CPU, either before the GPU setup or with --gpu -1. For latency/VRAM comparisons "
         "use vision/tools/scripts/benchmark.py.)", "",
         "Regenerate: `.venv-vision/bin/python vision/tools/scripts/eval.py --summarize`", "",
         "| run | model | input | preprocess | mAP50 | mAP50-95 | P/R/F1 @0.3 | P/R/F1 @0.4 | P/R/F1 @0.5 | "
         "FP/img @0.4 | " + " | ".join(f"R@0.4 w{b}" for b in wb) + " | ms/img |",
         "|" + "---|" * (11 + len(wb))]
    for r in runs:
        t = r["thresholds"]
        prf = lambda k: f"{t[k]['precision']:.3f} / {t[k]['recall']:.3f} / {t[k]['f1']:.3f}"  # noqa: E731
        rb = r["recall_by_size@0.4"]
        cells = [f"{_f(rb['width ' + b]['recall'], 2)} ({rb['width ' + b]['tp']}/{rb['width ' + b]['count']})"
                 for b in wb]
        L.append(f"| {r['name']} | `{r['model_short']}` | {r['input_size'][1]}x{r['input_size'][0]} | "
                 f"{r['preprocess']} | {_f(r['coco']['mAP50'])} | {_f(r['coco']['mAP50_95'])} | {prf('0.3')} | "
                 f"{prf('0.4')} | {prf('0.5')} | {t['0.4']['fp_per_image']:.3f} | " + " | ".join(cells) +
                 f" | {r['ms_per_img']:.1f} |")
    L += ["", "TP/FP/FN at 0.4:", ""]
    for r in runs:
        t = r["thresholds"]["0.4"]
        rb = r["recall_by_size@0.4"]
        area = ", ".join(f"{a} {_f(rb['area ' + a]['recall'], 2)} ({rb['area ' + a]['tp']}/{rb['area ' + a]['count']})"
                         for a in ("small", "medium", "large"))
        L.append(f"- {r['name']}: TP {t['tp']} / FP {t['fp']} / FN {t['fn']}, sleeve FP/img {t['sleeve_fp_per_image']:.3f}; "
                 f"R@0.4 by COCO area: {area}")
    srcs = sorted({s for r in runs for s in r["per_source"]})
    L += ["", "## Per-source recall @0.4 (TP/GT) and AP50", "",
          "| run | " + " | ".join(f"{s} (imgs/GT)" for s in srcs) + " |", "|" + "---|" * (1 + len(srcs))]
    hdr = runs[0]["per_source"]
    L.append("| *counts* | " + " | ".join(f"{hdr[s]['n_images']}/{hdr[s]['n_gt_collar']}" if s in hdr else "-"
                                         for s in srcs) + " |")
    for r in runs:
        cells = []
        for s in srcs:
            p = r["per_source"].get(s)
            if not p:
                cells.append("-"); continue
            cells.append(f"R {p['recall']:.2f} ({p['tp']}/{p['n_gt_collar']}), P {p['precision']:.2f}, "
                         f"FP/img {p['fp_per_image']:.2f}, AP50 {_f(p['AP50'], 2)}")
        L.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    (root / "baselines.md").write_text("\n".join(L) + "\n")
    print(f"wrote {root / 'baselines.md'}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--kind", default="auto", choices=["auto", "rtmdet", "yolo"])
    ap.add_argument("--preprocess", choices=["letterbox", "stretch"])
    ap.add_argument("--set", default="gt", choices=["gt", "val"],
                    help="gt = FROZEN GT set (report only); val = val part of --split (model selection)")
    ap.add_argument("--split", default="split_v1", help="split for --set val")
    ap.add_argument("--out", help="output dir (default vision/runs/baselines/<name>)")
    ap.add_argument("--name")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--viz", type=int, default=0, help="render K GT images with GT+preds into viz/")
    ap.add_argument("--max-crops", type=int, default=100)
    ap.add_argument("--summarize", action="store_true", help="only rebuild runs/baselines/baselines.md")
    infer.add_deploy_args(ap)
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    if not a.model or not a.name:
        ap.error("--model and --name are required")

    samples, gts = load_set(a.set, a.split)
    try:
        backend = infer.make_backend(Path(a.model), a.kind, a.preprocess, a.name, a.gpu, **infer.deploy_kwargs(a))
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        die(str(e))
    desc = backend.describe()
    if not any(p == "CUDAExecutionProvider" for p in desc["providers"]):
        print("WARNING: running on CPU (no CUDAExecutionProvider)", file=sys.stderr)
    print(f"[{a.name}] {desc['kind']} {desc['input_size']} {desc['preprocess']} on {len(samples)} images")

    preds, times = run_model(backend, samples)
    n_pred = sum(len(p["scores"]) for p in preds)
    if n_pred == 0:
        die("model produced zero predictions on the whole set (wrong preprocessing or model?)")

    res = metrics.evaluate(gts, preds, [s.source for s in samples])
    out = Path(a.out).expanduser().resolve() if a.out else OUT_ROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    n_fn, n_fp = write_errors(out, samples, gts, preds, cap=a.max_crops)
    if a.viz:
        write_viz(out, samples, gts, preds, a.viz)

    model_path = Path(a.model).expanduser().resolve()
    meta = {"name": a.name, "set": a.set, **({"split": a.split} if a.set == "val" else {}), "model_arg": str(model_path),
            "model_short": model_path.parent.name + "/" + model_path.name, **desc,
            "ms_per_img": float(np.mean(times)), "ms_per_img_median": float(np.median(times)),
            "n_predictions": n_pred, "n_fn_at_0.4": n_fn, "n_fp_at_0.4": n_fp,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "metrics.json").write_text(json.dumps(meta | res, indent=2))
    pj = [{"sample_id": s.sample_id, "source": s.source, "image": str(s.image),
           "boxes": np.round(p["boxes"], 2).tolist(), "scores": np.round(p["scores"], 5).tolist(),
           "labels": p["labels"].tolist()} for s, p in zip(samples, preds)]
    (out / "predictions.json").write_text(json.dumps(pj))

    c, t = res["coco"], res["thresholds"]["0.4"]
    print(f"[{a.name}] mAP50 {_f(c['mAP50'])} mAP50-95 {_f(c['mAP50_95'])} | @0.4 P {t['precision']:.3f} "
          f"R {t['recall']:.3f} F1 {t['f1']:.3f} TP {t['tp']} FP {t['fp']} FN {t['fn']} | "
          f"{meta['ms_per_img']:.1f} ms/img -> {out}")


if __name__ == "__main__":
    main()
