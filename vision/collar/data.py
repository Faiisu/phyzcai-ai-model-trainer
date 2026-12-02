"""Dataset loading, leak-aware train/val split, and COCO export for mmdet.

Source of truth for boxes is annotations.jsonl -> collar_boxes (bbox_px, else bbox_norm
as normalized x1,y1,x2,y2). has_collar_bbox is missing on some rows, so it is never used.
Every load cross-checks every box against annotations_coco.json (within 1.5 px).

Timestamps (Sample.ts) are naive Asia/Bangkok local time: the row's ts_bkk field when
present (newer camera captures), else parsed from the image filename. Both formats
agree on the newer captures (filename and ts_bkk are the same local clock).
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import paths


@dataclass
class Sample:
    sample_id: str
    image: Path
    width: int
    height: int
    source: str
    camera: str
    ts: datetime | None
    boxes: list = field(default_factory=list)  # [x1, y1, x2, y2, cls] in pixels


# 20261017_000409398_...  -> YYYYMMDD_HHMMSSmmm (milliseconds)
# 20261123T181327_844249_cam1_f000313 -> YYYYMMDDTHHMMSS_ffffff (microseconds)
_TS_MS = re.compile(r"(\d{8})_(\d{6})(\d{3})(?!\d)")
_TS_US = re.compile(r"(\d{8})T(\d{6})_(\d{6})(?!\d)")


def _parse_ts(name: str) -> datetime | None:
    """Naive local timestamp from a filename, or None if no known pattern matches."""
    for rx, scale in ((_TS_US, 1), (_TS_MS, 1000)):
        m = rx.search(name)
        if not m:
            continue
        try:
            t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            continue
        return t.replace(microsecond=int(m.group(3)) * scale)
    return None


def _row_ts(r: dict, name: str) -> datetime | None:
    """Prefer ts_bkk (ISO, +07:00) when present, as naive local time; else the filename."""
    if r.get("ts_bkk"):
        try:
            return datetime.fromisoformat(r["ts_bkk"]).replace(tzinfo=None)
        except ValueError:
            pass
    return _parse_ts(name)


def _short_source(s: str) -> str:
    return s.rsplit("/", 1)[-1] if s else "unknown"


def _box_px(b: dict, w: int, h: int) -> list:
    """collar_boxes entry -> [x1, y1, x2, y2, cls] in pixels, clipped to the image.

    bbox_px is pixel x1,y1,x2,y2; bbox_norm is NORMALIZED x1,y1,x2,y2 (not YOLO cx,cy,w,h:
    bbox_norm * (W,H,W,H) == bbox_px == the COCO bbox for every row). load() cross-checks
    every box against annotations_coco.json, so a wrong interpretation fails loudly.
    """
    if b.get("bbox_px") is not None:
        x1, y1, x2, y2 = (float(v) for v in b["bbox_px"])
    elif b.get("bbox_norm") is not None:
        nx1, ny1, nx2, ny2 = b["bbox_norm"]
        x1, y1, x2, y2 = nx1 * w, ny1 * h, nx2 * w, ny2 * h
    else:
        raise ValueError(f"box without coordinates: {b}")
    x1, x2 = min(max(0.0, x1), w), min(max(0.0, x2), w)
    y1, y2 = min(max(0.0, y1), h), min(max(0.0, y2), h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"degenerate box after clipping: {b} (image {w}x{h})")
    return [x1, y1, x2, y2, int(b.get("class_id", 0))]


_BOX_TOL_PX = 1.5


def _check_against_coco(dataset_dir: Path, samples: list[Sample]) -> None:
    """Raise unless every image's boxes match annotations_coco.json within _BOX_TOL_PX.

    COCO bbox is x,y,w,h; images map by file_name (basename); category_id 1 -> class 0,
    2 -> class 1. Boxes are matched one-to-one per image (greedy, same class, smallest
    max-coordinate difference).
    """
    coco = json.loads((dataset_dir / "annotations_coco.json").read_text())
    n_coco, n_ours = len(coco["annotations"]), sum(len(s.boxes) for s in samples)
    if len(coco["images"]) != len(samples) or n_coco != n_ours:
        raise RuntimeError(f"{dataset_dir}: jsonl has {len(samples)} imgs/{n_ours} boxes, "
                           f"coco has {len(coco['images'])} imgs/{n_coco} boxes")
    id2name = {im["id"]: Path(im["file_name"]).name for im in coco["images"]}
    if len(set(id2name.values())) != len(id2name):
        raise RuntimeError(f"{dataset_dir}: duplicate file_name in annotations_coco.json")
    coco_boxes = defaultdict(list)
    for a in coco["annotations"]:
        x, y, bw, bh = a["bbox"]
        coco_boxes[id2name[a["image_id"]]].append([x, y, x + bw, y + bh, a["category_id"] - 1])
    seen = set()
    for s in samples:
        name = s.image.name
        if name in seen:
            raise RuntimeError(f"{dataset_dir}: duplicate image in jsonl: {name}")
        seen.add(name)
        ref = list(coco_boxes.get(name, []))
        if len(ref) != len(s.boxes):
            raise RuntimeError(f"{dataset_dir}: {name}: {len(s.boxes)} boxes in jsonl, "
                               f"{len(ref)} in coco")
        for b in s.boxes:
            cands = [(max(abs(p - q) for p, q in zip(b[:4], r[:4])), k)
                     for k, r in enumerate(ref) if r[4] == b[4]]
            if not cands:
                raise RuntimeError(f"{dataset_dir}: {name}: no coco box of class {b[4]} for {b}")
            d, k = min(cands)
            if d > _BOX_TOL_PX:
                raise RuntimeError(f"{dataset_dir}: {name}: box {[round(v, 1) for v in b[:4]]} "
                                   f"differs from coco {ref[k][:4]} by {d:.1f} px")
            ref.pop(k)
    missing = set(id2name.values()) - seen
    if missing:
        raise RuntimeError(f"{dataset_dir}: {len(missing)} coco images not in jsonl, "
                           f"e.g. {next(iter(missing))}")


def load(dataset_dir: Path) -> list[Sample]:
    out = []
    with open(dataset_dir / "annotations.jsonl") as f:
        for line in f:
            r = json.loads(line)
            w, h = int(r["width"]), int(r["height"])
            img = dataset_dir / r["image"]
            boxes = [_box_px(b, w, h) for b in r.get("collar_boxes", [])]
            boxes += [_box_px(b, w, h) for b in r.get("sleeve_boxes", [])]
            out.append(Sample(
                sample_id=r["sample_id"], image=img, width=w, height=h,
                source=_short_source(r.get("source_dataset", "")),
                camera=str(r.get("camera") or ""), ts=_row_ts(r, img.name), boxes=boxes))
    # cross-check every box against the COCO file so a schema surprise fails loudly
    _check_against_coco(dataset_dir, out)
    missing = [s.image for s in out if not s.image.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} images missing, e.g. {missing[0]}")
    return out


# ---------------------------------------------------------------- split

def legacy_views(samples: list[Sample], iters: int = 10) -> dict[str, str]:
    """Assign each camera-less (collar_01..05) sample to one of two physical views.

    collar_01..05 are consecutive time chunks of a recording that interleaves TWO cameras
    (~5 s apart, sub-second ts phase ~.9 vs ~.4). Neighbouring frames of the same view
    differ by mean-abs-diff ~5 (0-255 grey, 96x54 thumbnail); across views by ~79. The
    phase drifts for a few frames, so views are assigned by appearance: 2-means on grey
    thumbnails, initialised from the phase. Returns sample_id -> 'legacyA' | 'legacyB'
    (A = phase ~.9 cluster). Deterministic. Pass labelled + GT together to compare them.
    """
    import numpy as np
    from PIL import Image
    ss = sorted((s for s in samples if not s.camera), key=lambda s: s.sample_id)
    if not ss:
        return {}
    X = np.stack([np.asarray(Image.open(s.image).convert("L").resize((96, 54), Image.BILINEAR),
                             dtype=np.float32).ravel() for s in ss])
    f = np.array([s.ts.microsecond / 1e6 for s in ss])
    lab = ((f >= 0.15) & (f < 0.6)).astype(int)          # 0 = A (~.9), 1 = B (~.4)
    for _ in range(iters):
        m = np.stack([X[lab == k].mean(0) for k in (0, 1)])
        d = np.abs(X[:, None, :] - m[None]).mean(2)
        new = d.argmin(1)
        if (new == lab).all():
            break
        lab = new
    d_own, d_other = d[np.arange(len(ss)), lab], d[np.arange(len(ss)), 1 - lab]
    if not (d_other > 2 * d_own).all():
        raise RuntimeError("legacy view clustering is ambiguous for some frames")
    return {s.sample_id: "legacyA" if k == 0 else "legacyB" for s, k in zip(ss, lab)}


def timeline_of(s: Sample, views: dict[str, str]) -> str:
    """Physical camera timeline: the camera field (cam1/cam2) or the legacy view."""
    return s.camera or views[s.sample_id]


def _scenes(ss: list[Sample], scene_gap_s: float) -> list[list[Sample]]:
    """Cut a time-sorted list into scenes at gaps > scene_gap_s."""
    out, cur = [], []
    for s in ss:
        if cur and (s.ts - cur[-1].ts).total_seconds() > scene_gap_s:
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return out


def _chunks(seq: list, block: int) -> list[list]:
    """Split seq into ceil(len/block) near-equal consecutive chunks (each <= block)."""
    k = -(-len(seq) // block)
    q, r = divmod(len(seq), k)
    out, i = [], 0
    for j in range(k):
        n = q + (1 if j < r else 0)
        out.append(seq[i:i + n])
        i += n
    return out


def _n_collar(ss) -> int:
    return sum(1 for s in ss for b in s.boxes if b[4] == paths.COLLAR)


def _buffer_drops(ss: list[Sample], val_ids: set, buffer_s: float) -> set:
    """Ids of non-val frames within buffer_s seconds of a val frame (ss time-sorted)."""
    vts = [s.ts for s in ss if s.sample_id in val_ids]
    drop = set()
    if not vts:
        return drop
    j = 0
    for s in ss:
        if s.sample_id in val_ids:
            continue
        while j + 1 < len(vts) and vts[j + 1] <= s.ts:
            j += 1
        near = min(abs((v - s.ts).total_seconds()) for v in vts[max(0, j - 1): j + 2])
        if near <= buffer_s:
            drop.add(s.sample_id)
    return drop


def make_split(samples: list[Sample], val_frac: float = 0.15, block: int = 12,
               scene_gap_s: float = 30.0, buffer_s: float = 15.0, seed: int = 0,
               trials: int = 4000, drop_weight: float = 0.5) -> dict:
    """Leak-aware val split by time blocks, balanced per source.

    1. Frames are grouped per camera timeline (timeline_of / legacy_views), sorted by ts and cut into
       scenes at gaps > scene_gap_s. A scene part belonging to one source is a block if it
       has <= `block` frames, else it is cut into near-equal consecutive blocks <= `block`.
    2. Per source, `trials` seeded random block subsets are drawn (shuffle, then greedily
       add blocks that keep the val image count <= target); the subset minimising
       |imgs-target|/target + |collar-target_c|/target_c + drop_weight*drops/n is kept.
       Small blocks + exact-target search fix the overshoot of plain greedy whole blocks
       (old draft: 176/806 = 22% val); the drop term favours whole scenes, which need no
       buffer at all.
    3. Train frames within buffer_s seconds of any val frame on the same camera timeline
       (across collar_0N source boundaries too) are dropped.
    Deterministic for a given (samples, params).
    """
    rng = random.Random(seed)
    views = legacy_views(samples)
    tl = defaultdict(list)
    for s in samples:
        if s.ts is None:
            raise ValueError(f"sample without timestamp: {s.sample_id}")
        tl[timeline_of(s, views)].append(s)
    blocks_by_src = defaultdict(list)
    for key in sorted(tl):
        tl[key].sort(key=lambda s: (s.ts, s.sample_id))
        for sc in _scenes(tl[key], scene_gap_s):
            parts = defaultdict(list)
            for s in sc:
                parts[s.source].append(s)
            for src in sorted(parts):
                blocks_by_src[src] += _chunks(parts[src], block)

    val_ids = set()
    for src in sorted(blocks_by_src):
        blocks = blocks_by_src[src]
        ss = sorted((s for b in blocks for s in b), key=lambda s: (s.ts, s.sample_id))
        n, nc = len(ss), _n_collar(ss)
        t_img, t_col = max(1, round(val_frac * n)), max(1, val_frac * nc)
        sizes = [len(b) for b in blocks]
        cols = [_n_collar(b) for b in blocks]
        best = None
        for _ in range(trials):
            order = list(range(len(blocks)))
            rng.shuffle(order)
            chosen, k = [], 0
            for i in order:
                if k + sizes[i] <= t_img:
                    chosen.append(i)
                    k += sizes[i]
            ids = {s.sample_id for i in chosen for s in blocks[i]}
            c = sum(cols[i] for i in chosen)
            drops = len(_buffer_drops(ss, ids, buffer_s))
            score = (abs(k - t_img) / t_img + abs(c - t_col) / t_col
                     + drop_weight * drops / n)
            key = (round(score, 9), sorted(chosen))
            if best is None or key < best[0]:
                best = (key, ids)
        val_ids |= best[1]

    dropped = set()
    for key in sorted(tl):
        dropped |= _buffer_drops(tl[key], val_ids, buffer_s)
    all_ids = {s.sample_id for s in samples}
    train = all_ids - val_ids - dropped
    return {
        "params": dict(val_frac=val_frac, block=block, scene_gap_s=scene_gap_s,
                       buffer_s=buffer_s, seed=seed, trials=trials, drop_weight=drop_weight,
                       timeline="camera field; collar_01..05 = two interleaved views split by legacy_views()"),
        "train": sorted(train),
        "val": sorted(val_ids),
        "dropped": sorted(dropped),
    }


def _close(a: Sample, b: Sample, gap: float) -> bool:
    return bool(a.ts and b.ts and abs((b.ts - a.ts).total_seconds()) <= gap)


def split_summary(samples: list[Sample], split: dict) -> dict:
    by_id = {s.sample_id: s for s in samples}
    out = {}
    for part in ("train", "val", "dropped"):
        ss = [by_id[i] for i in split[part]]
        src = defaultdict(lambda: [0, 0])
        for s in ss:
            src[s.source][0] += 1
            src[s.source][1] += sum(1 for b in s.boxes if b[4] == paths.COLLAR)
        out[part] = {"images": len(ss),
                     "collar_boxes": sum(v[1] for v in src.values()),
                     "by_source": {k: {"images": v[0], "collar_boxes": v[1]} for k, v in sorted(src.items())}}
    tot = defaultdict(lambda: [0, 0])
    for s in samples:
        tot[s.source][0] += 1
        tot[s.source][1] += sum(1 for b in s.boxes if b[4] == paths.COLLAR)
    out["val_frac"] = {"images": round(out["val"]["images"] / len(samples), 4),
                       "by_source": {k: round(out["val"]["by_source"].get(k, {"images": 0})["images"] / v[0], 4)
                                     for k, v in sorted(tot.items())}}
    return out


def load_split(name: str = "split_v1") -> dict:
    return json.loads((paths.SPLITS / f"{name}.json").read_text())


# ---------------------------------------------------------------- COCO export

def to_coco(samples: list[Sample]) -> dict:
    images, anns = [], []
    for i, s in enumerate(samples, 1):
        images.append({"id": i, "file_name": str(s.image), "width": s.width, "height": s.height,
                       "source": s.source, "sample_id": s.sample_id})
        for b in s.boxes:
            x1, y1, x2, y2, c = b
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c + 1,
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                         "iscrowd": 0})
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(paths.CLASSES)]
    return {"images": images, "annotations": anns, "categories": cats}


def write_coco_files(split_name: str = "split_v1") -> dict[str, Path]:
    """Writes train/val/gt COCO jsons with absolute image paths. Idempotent."""
    paths.DERIVED.mkdir(parents=True, exist_ok=True)
    lab = load(paths.LABELLED)
    split = load_split(split_name)
    by_id = {s.sample_id: s for s in lab}
    sets = {"train": [by_id[i] for i in split["train"]],
            "val": [by_id[i] for i in split["val"]],
            "gt": load(paths.GT)}
    out = {}
    for k, ss in sets.items():
        p = paths.DERIVED / f"{split_name}_{k}.json" if k != "gt" else paths.DERIVED / "gt.json"
        p.write_text(json.dumps(to_coco(ss)))
        out[k] = p
    return out


def eval_set(name: str, split_name: str = "split_v1") -> list[Sample]:
    if name == "gt":
        return load(paths.GT)
    lab = load(paths.LABELLED)
    ids = set(load_split(split_name)[name])
    return [s for s in lab if s.sample_id in ids]
