"""Dataset loading, leak-aware train/val split, and COCO export for mmdet.

Source of truth for boxes is annotations.jsonl -> collar_boxes (pixel coords derived
from bbox_norm). has_collar_bbox is missing on some rows, so it is never used.
Every load is cross-checked against annotations_coco.json box counts.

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
    """collar_boxes entries carry bbox_norm (YOLO cx,cy,w,h) and maybe pixel fields."""
    if "bbox_xyxy" in b:
        x1, y1, x2, y2 = b["bbox_xyxy"]
    elif "bbox_norm" in b:
        cx, cy, bw, bh = b["bbox_norm"]
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
    else:
        raise ValueError(f"box without coordinates: {b}")
    return [max(0.0, x1), max(0.0, y1), min(w, x2), min(h, y2), int(b.get("class_id", 0))]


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
    # cross-check against the COCO file so a schema surprise fails loudly
    coco = json.loads((dataset_dir / "annotations_coco.json").read_text())
    n_coco = len(coco["annotations"])
    n_ours = sum(len(s.boxes) for s in out)
    if len(coco["images"]) != len(out) or n_coco != n_ours:
        raise RuntimeError(f"{dataset_dir}: jsonl has {len(out)} imgs/{n_ours} boxes, "
                           f"coco has {len(coco['images'])} imgs/{n_coco} boxes")
    missing = [s.image for s in out if not s.image.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} images missing, e.g. {missing[0]}")
    return out


# ---------------------------------------------------------------- split

def make_split(samples: list[Sample], val_frac: float = 0.15, block: int = 20,
               scene_gap_s: float = 30.0, seed: int = 0) -> dict:
    """Split by time blocks inside each (source, camera) stream.

    Frames are sorted by timestamp, cut into scenes at gaps > scene_gap_s, scenes are
    cut into blocks of <= `block` consecutive frames, and whole blocks go to val until
    each stream reaches val_frac. Near-duplicate neighbouring frames therefore stay on
    the same side, except at block edges, which are dropped from train (1 frame each).
    """
    rng = random.Random(seed)
    streams = defaultdict(list)
    for s in samples:
        streams[(s.source, s.camera)].append(s)
    train, val, dropped = [], [], []
    for key in sorted(streams):
        ss = sorted(streams[key], key=lambda s: (s.ts or datetime.min, s.sample_id))
        blocks, cur = [], []
        for s in ss:
            if cur and (len(cur) >= block or (s.ts and cur[-1].ts and
                        (s.ts - cur[-1].ts).total_seconds() > scene_gap_s)):
                blocks.append(cur)
                cur = []
            cur.append(s)
        if cur:
            blocks.append(cur)
        target = max(1, round(val_frac * len(ss)))
        order = list(range(len(blocks)))
        rng.shuffle(order)
        chosen, n = set(), 0
        for i in order:
            if n >= target:
                break
            chosen.add(i)
            n += len(blocks[i])
        for i, b in enumerate(blocks):
            if i in chosen:
                val += b
            else:
                # drop the train frame adjacent to a val block (same scene) to limit leakage
                left = i - 1 in chosen and _close(blocks[i - 1][-1], b[0], scene_gap_s)
                right = i + 1 in chosen and _close(b[-1], blocks[i + 1][0], scene_gap_s)
                keep = b[1 if left else 0: len(b) - (1 if right else 0)]
                dropped += [x for x in b if x not in keep]
                train += keep
    return {
        "params": dict(val_frac=val_frac, block=block, scene_gap_s=scene_gap_s, seed=seed),
        "train": sorted(s.sample_id for s in train),
        "val": sorted(s.sample_id for s in val),
        "dropped_edge_frames": sorted(s.sample_id for s in dropped),
    }


def _close(a: Sample, b: Sample, gap: float) -> bool:
    return bool(a.ts and b.ts and abs((b.ts - a.ts).total_seconds()) <= gap)


def split_summary(samples: list[Sample], split: dict) -> dict:
    by_id = {s.sample_id: s for s in samples}
    out = {}
    for part in ("train", "val"):
        ss = [by_id[i] for i in split[part]]
        src = defaultdict(lambda: [0, 0])
        for s in ss:
            src[s.source][0] += 1
            src[s.source][1] += sum(1 for b in s.boxes if b[4] == paths.COLLAR)
        out[part] = {"images": len(ss),
                     "collar_boxes": sum(v[1] for v in src.values()),
                     "by_source": {k: {"images": v[0], "collar_boxes": v[1]} for k, v in sorted(src.items())}}
    out["dropped_edge_frames"] = len(split["dropped_edge_frames"])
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
