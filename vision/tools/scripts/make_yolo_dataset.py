"""Build an Ultralytics-YOLO dataset from a tracked split (default split_v1).

Output: vision/runs/_derived/yolo_<split>/
  images/{train,val,gt}/*.jpg   symlinks to the original images (original filenames)
  labels/{train,val,gt}/*.txt   `cls cx cy w h` normalized, 6 decimals, from Sample.boxes
  data.yaml                     path/train/val/test(=gt)/names
  manifest.json                 counts per split and source, md5 of the split json
The output dir is deleted and rebuilt on every run. GT (`test`) is the FROZEN test set:
use it for final evaluation only, never for training or model selection.

Also compares the generated labels against each dataset's own labels/*.txt and verifies
counts, 1-px round trip, split disjointness and that no GT filename is in train/val.

Usage: .venv-vision/bin/python vision/tools/scripts/make_yolo_dataset.py [--split split_v1] [--check N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vision/
from collar import paths, data                                 # paths loads vision/.env


def yolo_line(b, w: int, h: int) -> str:
    x1, y1, x2, y2, c = b
    return (f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")


def parse_yolo(text: str, w: int, h: int) -> list:
    """YOLO txt -> [[x1, y1, x2, y2, cls], ...] in pixels."""
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        c, cx, cy, bw, bh = line.split()[:5]
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, int(float(c))])
    return out


def boxes_match(a: list, b: list, tol: float) -> bool:
    """One-to-one greedy match by class and max-coordinate difference <= tol."""
    if len(a) != len(b):
        return False
    rest = list(b)
    for x in a:
        cands = [(max(abs(p - q) for p, q in zip(x[:4], r[:4])), k)
                 for k, r in enumerate(rest) if r[4] == x[4]]
        if not cands or min(cands)[0] > tol:
            return False
        rest.pop(min(cands)[1])
    return True


def build(split_name: str, out: Path) -> dict:
    split_file = paths.SPLITS / f"{split_name}.json"
    split = data.load_split(split_name)
    lab = data.load(paths.LABELLED)
    by_id = {s.sample_id: s for s in lab}
    sets = {"train": [by_id[i] for i in split["train"]],
            "val": [by_id[i] for i in split["val"]],
            "gt": data.load(paths.GT)}

    if out.exists():
        assert out.parent == paths.DERIVED and out.name.startswith("yolo_"), out
        shutil.rmtree(out)

    manifest = {"split": split_name,
                "split_file": str(split_file.relative_to(paths.ROOT)),
                "split_md5": hashlib.md5(split_file.read_bytes()).hexdigest(),
                "classes": list(paths.CLASSES),
                "note": "test = FROZEN GT set: final evaluation only",
                "splits": {}}
    mismatch = defaultdict(list)
    for part, ss in sets.items():
        (out / "images" / part).mkdir(parents=True)
        (out / "labels" / part).mkdir(parents=True)
        src_stats = defaultdict(lambda: {"images": 0, "boxes": 0, "collar_boxes": 0, "empty": 0})
        for s in ss:
            link = out / "images" / part / s.image.name
            if link.exists() or link.is_symlink():
                raise RuntimeError(f"duplicate filename in {part}: {s.image.name}")
            os.symlink(s.image.resolve(), link)
            lines = [yolo_line(b, s.width, s.height) for b in s.boxes]
            (out / "labels" / part / f"{s.image.stem}.txt").write_text(
                "".join(l + "\n" for l in lines))
            st = src_stats[s.source]
            st["images"] += 1
            st["boxes"] += len(s.boxes)
            st["collar_boxes"] += sum(1 for b in s.boxes if b[4] == paths.COLLAR)
            st["empty"] += not s.boxes
            # compare against the dataset's own YOLO label file
            orig = s.image.parent.parent / "labels" / f"{s.image.stem}.txt"
            if not orig.exists():
                mismatch[part].append((s.image.name, "missing original label"))
            elif not boxes_match(s.boxes, parse_yolo(orig.read_text(), s.width, s.height), 1.0):
                mismatch[part].append((s.image.name, "differs"))
        tot = {k: sum(v[k] for v in src_stats.values())
               for k in ("images", "boxes", "collar_boxes", "empty")}
        manifest["splits"][part] = {**tot, "by_source": dict(sorted(src_stats.items()))}
    manifest["mismatch_vs_original_labels"] = {p: {"count": len(v), "examples": v[:5]}
                                               for p, v in ((p, mismatch[p]) for p in sets)}
    manifest["mismatch_vs_original_labels_total"] = sum(len(v) for v in mismatch.values())

    names = "\n".join(f'  {i}: "{n}"' for i, n in enumerate(paths.CLASSES))
    (out / "data.yaml").write_text(
        f"# generated by vision/tools/scripts/make_yolo_dataset.py from splits/{split_name}.json\n"
        f"# test = FROZEN GT set (collar_ground_truth): final evaluation only\n"
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/gt\n"
        f"names:\n{names}\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"sets": sets, "manifest": manifest}


def verify(out: Path, sets: dict) -> dict:
    res = {}
    names = {}
    for part, ss in sets.items():
        imgs = sorted((out / "images" / part).iterdir())
        lbls = sorted((out / "labels" / part).iterdir())
        assert all(p.is_symlink() and p.resolve().exists() for p in imgs), part
        assert {p.stem for p in imgs} == {p.stem for p in lbls}, part
        n_box, worst = 0, 0.0
        for s in ss:
            got = parse_yolo((out / "labels" / part / f"{s.image.stem}.txt").read_text(),
                             s.width, s.height)
            assert len(got) == len(s.boxes), s.image.name
            assert boxes_match(s.boxes, got, 1.0), s.image.name
            for g, b in zip(got, s.boxes):
                worst = max(worst, max(abs(p - q) for p, q in zip(g[:4], b[:4])))
            n_box += len(got)
        names[part] = {p.name for p in imgs}
        res[part] = {"images": len(imgs), "labels": len(lbls), "boxes": n_box,
                     "max_roundtrip_err_px": round(worst, 4)}
    parts = list(names)
    overlaps = {f"{a}&{b}": len(names[a] & names[b])
                for i, a in enumerate(parts) for b in parts[i + 1:]}
    res["overlaps_by_filename"] = overlaps
    assert not any(overlaps.values()), overlaps
    return res


def render_check(out: Path, sets: dict, n: int) -> list[Path]:
    from PIL import Image, ImageDraw
    d = out / "_check"
    d.mkdir(exist_ok=True)
    picks = [s for s in sets["train"] if s.boxes][:: max(1, len([s for s in sets["train"] if s.boxes]) // max(n, 1))][:n]
    written = []
    for s in picks:
        img_path = out / "images" / "train" / s.image.name
        im = Image.open(img_path).convert("RGB")
        dr = ImageDraw.Draw(im)
        for x1, y1, x2, y2, c in parse_yolo(
                (out / "labels" / "train" / f"{s.image.stem}.txt").read_text(), s.width, s.height):
            dr.rectangle([x1, y1, x2, y2], outline=(255, 0, 0) if c == 0 else (0, 0, 255), width=4)
        p = d / f"{s.image.stem}.jpg"
        im.save(p, quality=85)
        written.append(p)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_v1")
    ap.add_argument("--check", type=int, default=2, help="train images to render into _check/")
    a = ap.parse_args()
    out = paths.DERIVED / f"yolo_{a.split}"
    r = build(a.split, out)
    v = verify(out, r["sets"])
    m = r["manifest"]
    print(json.dumps({"verify": v,
                      "mismatch_vs_original_labels": m["mismatch_vs_original_labels"],
                      "split_md5": m["split_md5"]}, indent=2))
    for p in render_check(out, r["sets"], a.check):
        print("check image:", p)
    print("wrote", out)


if __name__ == "__main__":
    main()
