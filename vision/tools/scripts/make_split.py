"""Build the leak-aware train/val split of collar_labelled_data, verify it, export COCO.

Writes:
  vision/dataset/splits/<name>.json           params, train / val / dropped sample_ids
  vision/dataset/splits/<name>_summary.json   counts per part and source + verification stats
  vision/runs/_derived/<name>_train.json, <name>_val.json, gt.json   (COCO, abs paths)

Deterministic: rerunning gives byte-identical json. Refuses to overwrite an existing
split whose content differs (README rule 5: make a new version instead) unless --force.

  .venv-vision/bin/python vision/tools/scripts/make_split.py [--name split_v1] [--force]
"""
import argparse
import hashlib
import json
import statistics
import sys
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vision/
from collar import paths, data                                 # noqa: E402


def _dump(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=False) + "\n"


def _nearest_gaps(query, ref, views) -> list[float]:
    """For each query sample, seconds to the nearest ref sample on the same timeline."""
    by_tl = defaultdict(list)
    for s in ref:
        by_tl[data.timeline_of(s, views)].append(s.ts)
    for v in by_tl.values():
        v.sort()
    out = []
    for q in query:
        ts = by_tl.get(data.timeline_of(q, views), [])
        if not ts:
            out.append(float("inf"))
            continue
        i = bisect_left(ts, q.ts)
        out.append(min(abs((ts[j] - q.ts).total_seconds()) for j in (i - 1, i) if 0 <= j < len(ts)))
    return out


def _gap_stats(g: list[float], thresholds=(2, 5, 10, 15, 30)) -> dict:
    return {"n": len(g), "min_s": round(min(g), 3), "median_s": round(statistics.median(g), 3),
            **{f"n_within_{t}s": sum(x <= t for x in g) for t in thresholds}}


def verify(lab, gt, split, coco_paths) -> dict:
    by_id = {s.sample_id: s for s in lab}
    tr, va, dr = (set(split[k]) for k in ("train", "val", "dropped"))
    gt_ids = {s.sample_id for s in gt}
    assert not (tr & va), "train/val overlap"
    assert not (tr & dr) and not (va & dr), "dropped overlaps train/val"
    assert tr | va | dr == set(by_id), "split does not cover the labelled set"
    md5 = lambda s: hashlib.md5(s.image.read_bytes()).hexdigest()   # noqa: E731
    lab_md5 = {s.sample_id: md5(s) for s in lab}
    gt_md5 = {md5(s) for s in gt}
    res = {
        "train_val_overlap": len(tr & va),
        "gt_overlap_by_id": {"train": len(tr & gt_ids), "val": len(va & gt_ids)},
        "gt_overlap_by_md5": {"train": len({lab_md5[i] for i in tr} & gt_md5),
                              "val": len({lab_md5[i] for i in va} & gt_md5)},
        "train_val_overlap_by_md5": len({lab_md5[i] for i in tr} & {lab_md5[i] for i in va}),
        "collar_boxes": {k: data._n_collar([by_id[i] for i in split[k]])
                         for k in ("train", "val", "dropped")},
    }
    res["collar_boxes"]["total"] = sum(res["collar_boxes"].values())
    assert res["collar_boxes"]["total"] == data._n_collar(lab)
    assert res["train_val_overlap_by_md5"] == 0 and not any(res["gt_overlap_by_id"].values())
    assert not any(res["gt_overlap_by_md5"].values())

    views = data.legacy_views(lab + gt)          # fit jointly so GT gets the same view labels
    assert all(views[i] == v for i, v in data.legacy_views(lab).items()), "view labels unstable"
    res["timelines"] = {k: sum(1 for s in lab if data.timeline_of(s, views) == k)
                        for k in sorted({data.timeline_of(s, views) for s in lab})}
    train_s = [by_id[i] for i in split["train"]]
    val_s = [by_id[i] for i in split["val"]]
    res["val_to_nearest_train_same_timeline"] = _gap_stats(_nearest_gaps(val_s, train_s, views))
    g = _nearest_gaps(gt, lab, views)
    res["gt_to_nearest_labelled_same_timeline"] = _gap_stats(g)
    res["gt_to_nearest_train_same_timeline"] = _gap_stats(_nearest_gaps(gt, train_s, views))
    gs = defaultdict(list)
    for s, x in zip(gt, g):
        gs[s.source].append(x)
    res["gt_to_nearest_labelled_by_source"] = {k: _gap_stats(v) for k, v in sorted(gs.items())}

    from pycocotools.coco import COCO
    import contextlib, io   # noqa: E401
    cc = {}
    for k, p in coco_paths.items():
        with contextlib.redirect_stdout(io.StringIO()):
            c = COCO(str(p))
        cc[k] = {"images": len(c.getImgIds()), "annotations": len(c.getAnnIds()),
                 "collar": len(c.getAnnIds(catIds=[1])),
                 "categories": {x["id"]: x["name"] for x in c.loadCats(c.getCatIds())},
                 "all_files_exist": all(Path(im["file_name"]).is_absolute() and Path(im["file_name"]).exists()
                                        for im in c.dataset["images"])}
    assert cc["train"]["images"] == len(tr) and cc["val"]["images"] == len(va)
    assert cc["gt"]["images"] == len(gt) and cc["gt"]["collar"] == data._n_collar(gt)
    assert cc["train"]["collar"] == res["collar_boxes"]["train"]
    assert cc["val"]["collar"] == res["collar_boxes"]["val"]
    res["coco"] = cc
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="split_v1")
    ap.add_argument("--force", action="store_true", help="overwrite a differing existing split")
    a = ap.parse_args()

    lab = data.load(paths.LABELLED)
    gt = data.load(paths.GT)
    split = data.make_split(lab)
    paths.SPLITS.mkdir(parents=True, exist_ok=True)
    sp = paths.SPLITS / f"{a.name}.json"
    txt = _dump(split)
    if sp.exists() and sp.read_text() != txt and not a.force:
        sys.exit(f"{sp} exists with different content; use a new --name or --force")
    sp.write_text(txt)

    coco_paths = data.write_coco_files(a.name)
    summary = data.split_summary(lab, split)
    summary["verification"] = verify(lab, gt, split, coco_paths)
    (paths.SPLITS / f"{a.name}_summary.json").write_text(_dump(summary))

    print(f"wrote {sp}, {paths.SPLITS / (a.name + '_summary.json')}")
    for k, p in coco_paths.items():
        print(f"wrote {p}")
    print(_dump(summary))


if __name__ == "__main__":
    main()
