"""RTMDet (MMDetection 3.3, Apache-2.0) training + ONNX export for the collar loop.

License (THE LICENSE RULE in vision/AGENT_INSTRUCTIONS.md): MMDetection / mmcv / mmengine are Apache-2.0
and the COCO checkpoints are released by OpenMMLab with MMDetection under the same license. No mmcv op
with a non-Apache license (mmcv LICENSES.md: upfirdn2d, fused_leaky_relu, bias_act, filtered_lrelu,
conv2d_gradfix) is used by RTMDet, and none ends up in the exported ONNX (plain ONNX ops only).

The exported ONNX is a drop-in replacement for the Ultralytics one, so eval.py / benchmark.py /
collar.infer.YoloOnnx / the deploy recipe work unchanged:
  input  `images`  float32 [1,3,H,W], RGB, 0..1, letterboxed (pad 114)
  output `output0` float32 [1,4+nc,N]: cx, cy, w, h (input px), then sigmoid class scores
The RTMDet normalisation ((x*255 - mean) / std on BGR) and the box decoding (point + distances) are
inside the graph; NMS stays on the CPU (collar.infer).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import time
from pathlib import Path

from . import paths

MMDET_CONFIGS = {   # model key -> (base config in the mmdet package, COCO checkpoint file in cache/weights)
    "rtmdet_tiny": ("rtmdet/rtmdet_tiny_8xb32-300e_coco.py",
                    "rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth"),
    "rtmdet_s": ("rtmdet/rtmdet_s_8xb32-300e_coco.py",
                 "rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth"),
}
WEIGHT_URL = "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/{stem}/{file}"
LICENSES = {"license_code": "Apache-2.0 (mmdetection 3.3.0, mmcv 2.1.0, mmengine 0.10.7)",
            "license_weights": "Apache-2.0 (OpenMMLab RTMDet COCO checkpoints, released with MMDetection)"}
MEAN_BGR = [103.53, 116.28, 123.675]
STD_BGR = [57.375, 57.12, 58.395]


def weights_path(model: str) -> Path:
    return paths.ROOT / "cache" / "weights" / MMDET_CONFIGS[model][1]


def weights_url(model: str) -> str:
    f = MMDET_CONFIGS[model][1]
    return WEIGHT_URL.format(stem=f.rsplit("_", 2)[0], file=f)


def _base_config(model: str) -> Path:
    import mmdet
    return Path(mmdet.__file__).parent / ".mim" / "configs" / MMDET_CONFIGS[model][0]


def _bn(cfg):
    """SyncBN -> BN everywhere (single-GPU training)."""
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if k == "norm_cfg" and isinstance(v, dict) and v.get("type") == "SyncBN":
                v["type"] = "BN"
            else:
                _bn(v)
    elif isinstance(cfg, list):
        for v in cfg:
            _bn(v)


def build_config(rt: dict):
    """mmengine Config for one run, from the base RTMDet config + the run's whitelisted values."""
    from mmengine.config import Config
    c, f = rt["config"], rt["fixed"]
    run_dir = Path(rt["run_dir"])
    coco = rt["coco"]
    s = int(c["imgsz"])
    E = int(c["epochs"])
    st2 = int(c["stage2_epochs"])
    lo, hi = c["resize_ratio"]
    cfg = Config.fromfile(str(_base_config(c["model"])))
    classes = tuple(paths.CLASSES)
    cfg.default_scope = "mmdet"
    cfg.model.backbone.init_cfg = None                     # everything comes from load_from (COCO detector)
    cfg.model.bbox_head.num_classes = len(classes)
    _bn(cfg.model)
    cfg.load_from = str(weights_path(c["model"]))
    cfg.work_dir = str(run_dir / "train")
    cfg.randomness = dict(seed=int(f["seed"]), deterministic=False)

    train_pipe = [
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="CachedMosaic", img_scale=(s, s), pad_val=114.0, max_cached_images=20, random_pop=False),
        dict(type="RandomResize", scale=(2 * s, 2 * s), ratio_range=(lo, hi), keep_ratio=True),
        dict(type="RandomCrop", crop_size=(s, s)),
        dict(type="YOLOXHSVRandomAug"),
        dict(type="RandomFlip", prob=0.5),
        dict(type="Pad", size=(s, s), pad_val=dict(img=(114, 114, 114))),
        dict(type="CachedMixUp", img_scale=(s, s), ratio_range=(1.0, 1.0), max_cached_images=10,
             random_pop=False, pad_val=(114, 114, 114), prob=float(c["mixup"])),
        dict(type="PackDetInputs"),
    ]
    if float(c["mixup"]) == 0.0:
        train_pipe = [p for p in train_pipe if p["type"] != "CachedMixUp"]
    stage2_pipe = [
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="RandomResize", scale=(s, s), ratio_range=(lo, hi), keep_ratio=True),
        dict(type="RandomCrop", crop_size=(s, s)),
        dict(type="YOLOXHSVRandomAug"),
        dict(type="RandomFlip", prob=0.5),
        dict(type="Pad", size=(s, s), pad_val=dict(img=(114, 114, 114))),
        dict(type="PackDetInputs"),
    ]
    test_pipe = [
        dict(type="LoadImageFromFile"),
        dict(type="Resize", scale=(s, s), keep_ratio=True),
        dict(type="Pad", size=(s, s), pad_val=dict(img=(114, 114, 114))),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor")),
    ]

    def ds(ann, pipe, test):
        return dict(type="CocoDataset", data_root="", ann_file=str(ann), data_prefix=dict(img=""),
                    metainfo=dict(classes=classes), test_mode=test, pipeline=pipe,
                    filter_cfg=None if test else dict(filter_empty_gt=False, min_size=0))

    nw = int(f["workers"])
    cfg.train_dataloader = dict(batch_size=int(c["batch"]), num_workers=nw, persistent_workers=nw > 0,
                                pin_memory=True, sampler=dict(type="DefaultSampler", shuffle=True),
                                batch_sampler=None, dataset=ds(coco["train"], train_pipe, False))
    cfg.val_dataloader = dict(batch_size=8, num_workers=min(nw, 4), persistent_workers=nw > 0, drop_last=False,
                              sampler=dict(type="DefaultSampler", shuffle=False),
                              dataset=ds(coco["val"], test_pipe, True))
    cfg.test_dataloader = cfg.val_dataloader
    cfg.val_evaluator = dict(type="CocoMetric", ann_file=str(coco["val"]), metric="bbox", format_only=False)
    cfg.test_evaluator = cfg.val_evaluator

    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=E, val_interval=1,
                         dynamic_intervals=[(max(E - st2, 1), 1)])
    lr = float(c["lr0"])
    cfg.optim_wrapper = dict(type="AmpOptimWrapper", loss_scale="dynamic",
                             optimizer=dict(type="AdamW", lr=lr, weight_decay=0.05),
                             paramwise_cfg=dict(norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True))
    warm = 300
    cfg.param_scheduler = [
        dict(type="LinearLR", start_factor=1e-3, by_epoch=False, begin=0, end=warm),
        dict(type="CosineAnnealingLR", eta_min=lr * 0.05, begin=E // 2, end=E, T_max=E - E // 2,
             by_epoch=True, convert_to_iter_based=True),
    ]
    cfg.default_hooks = dict(
        timer=dict(type="IterTimerHook"),
        logger=dict(type="LoggerHook", interval=50),
        param_scheduler=dict(type="ParamSchedulerHook"),
        checkpoint=dict(type="CheckpointHook", interval=E + 1, save_last=False, save_best="coco/bbox_mAP",
                        rule="greater", max_keep_ckpts=1),
        sampler_seed=dict(type="DistSamplerSeedHook"),
        visualization=dict(type="DetVisualizationHook"),
    )
    cfg.custom_hooks = [
        dict(type="EMAHook", ema_type="ExpMomentumEMA", momentum=0.0002, update_buffers=True, priority=49),
        dict(type="PipelineSwitchHook", switch_epoch=max(E - st2, 1), switch_pipeline=stage2_pipe),
        # no EarlyStoppingHook: mmengine 0.10.7's stopped rtm_01 at epoch 36 while val mAP was still rising
        # ("no improvement in 30 records, best 0.461" with 0.523 at epoch 35). Full schedule; best.pth = best val mAP.
    ]
    if st2 == 0:
        cfg.custom_hooks = [h for h in cfg.custom_hooks if h["type"] != "PipelineSwitchHook"]
    cfg.log_processor = dict(type="LogProcessor", window_size=50, by_epoch=True)
    cfg.visualizer = dict(type="DetLocalVisualizer", vis_backends=[dict(type="LocalVisBackend")], name="visualizer")
    cfg.env_cfg = dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
                       dist_cfg=dict(backend="nccl"))
    cfg.auto_scale_lr = dict(enable=False, base_batch_size=256)
    for k in ("tta_model", "tta_pipeline", "train_pipeline", "train_pipeline_stage2", "test_pipeline"):
        cfg.pop(k, None)
    return cfg


# ---------------------------------------------------------------- per-epoch logging (MLflow + epochs.csv)

def make_epoch_hook(run_dir: Path, run_id: str | None, epoch_log_file: str):
    from mmengine.hooks import Hook

    class CollarEpochLogger(Hook):
        """After each val: epoch_* metrics to the driver's MLflow run + train/epochs.csv. Never raises."""
        priority = "VERY_LOW"

        def __init__(self):
            self.state = {"run_id": run_id, "epochs_logged": 0, "epochs_failed": 0, "values_logged": 0,
                          "values_failed": 0, "last_epoch": None,
                          "last_error": "" if run_id else "no MLflow run id: per-epoch logging disabled"}
            self.client = None
            if run_id:
                try:
                    from mlflow.tracking import MlflowClient
                    self.client = MlflowClient(os.environ.get("MLFLOW_TRACKING_URI"))
                except Exception as e:                           # noqa: BLE001
                    self.state["last_error"] = f"MlflowClient: {type(e).__name__}: {e}"
            self.csv = run_dir / "train" / "epochs.csv"
            self._save()

        def _save(self):
            try:
                (run_dir / epoch_log_file).write_text(json.dumps(self.state, indent=2))
            except Exception:                                    # noqa: BLE001
                pass

        def after_val_epoch(self, runner, metrics=None):
            step = int(runner.epoch)                             # epochs completed (1..N)
            vals = {}
            try:
                hub = runner.message_hub
                for k in ("loss", "loss_cls", "loss_bbox"):
                    h = hub.log_scalars.get(f"train/{k}")
                    if h is not None:
                        vals[f"epoch_train_{k}"] = float(h.mean(50))
                lr = hub.log_scalars.get("train/lr")
                if lr is not None:
                    vals["epoch_lr"] = float(lr.current())
                for k, v in (metrics or {}).items():
                    if k.startswith("coco/bbox_mAP") and isinstance(v, (int, float)) and v >= 0:
                        vals["epoch_val_" + k.split("/")[1].replace("bbox_", "")] = float(v)
                new = not self.csv.exists()
                with open(self.csv, "a", newline="") as fh:
                    w = csv.writer(fh)
                    keys = sorted(vals)
                    if new:
                        w.writerow(["epoch"] + keys)
                    w.writerow([step] + [vals[k] for k in keys])
            except Exception as e:                               # noqa: BLE001
                self.state["last_error"] = f"epoch {step} collect: {type(e).__name__}: {e}"
            try:
                from mlflow.entities import Metric
                if self.client is None:
                    raise RuntimeError(self.state["last_error"] or "no MLflow client")
                ts = int(time.time() * 1000)
                self.client.log_batch(run_id, metrics=[Metric(k, v, ts, step) for k, v in vals.items()])
                self.state["epochs_logged"] += 1
                self.state["values_logged"] += len(vals)
            except Exception as e:                               # noqa: BLE001  never break training
                self.state["epochs_failed"] += 1
                self.state["values_failed"] += len(vals)
                self.state["last_error"] = f"epoch {step}: {type(e).__name__}: {str(e)[:300]}"
            self.state["last_epoch"] = step
            self._save()

    return CollarEpochLogger()


def read_epochs_csv(p: Path) -> dict:
    if not p.exists():
        return {}
    rows = list(csv.DictReader(open(p)))
    if not rows:
        return {}
    fl = lambda r, k: float(r[k]) if r.get(k, "") not in ("", None) else None   # noqa: E731
    best = max(rows, key=lambda r: fl(r, "epoch_val_mAP") or -1)
    return {"epochs_done": len(rows), "best_epoch": int(best["epoch"]),
            "mm_val_mAP50": fl(best, "epoch_val_mAP_50"), "mm_val_mAP50_95": fl(best, "epoch_val_mAP"),
            "final_train_loss": fl(rows[-1], "epoch_train_loss")}


def train(rt: dict, run_id: str | None, epoch_log_file: str):
    from mmengine.runner import Runner
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    run_dir = Path(rt["run_dir"])
    cfg = build_config(rt)
    (run_dir / "train").mkdir(parents=True, exist_ok=True)
    cfg.dump(str(run_dir / "train" / "config.py"))
    print("mmdet train:", json.dumps(rt["config"]), "->", run_dir / "train" / "config.py", flush=True)
    # mmengine's env report imports torch.utils.cpp_extension -> pkg_resources, which setuptools 84 removed
    # (no installs allowed): log a minimal env instead.
    import mmengine.runner.runner as _rr
    import torch
    _rr.collect_env = lambda: {"torch": torch.__version__, "cuda": torch.version.cuda,
                               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    runner = Runner.from_cfg(cfg)
    runner.register_hook(make_epoch_hook(run_dir, run_id, epoch_log_file))
    runner.train()
    best = sorted((run_dir / "train").glob("best_coco_bbox_mAP_epoch_*.pth"))
    if not best:
        raise SystemExit("no best checkpoint written")
    wd = run_dir / "train" / "weights"
    wd.mkdir(exist_ok=True)
    shutil.copy2(best[-1], wd / "best.pth")
    print("best checkpoint:", best[-1].name, flush=True)


# ---------------------------------------------------------------- ONNX export

def export_onnx(cfg_path: Path, ckpt: Path, out: Path, hw: tuple[int, int], opset: int = 12,
                fuse_pre: bool = False) -> dict:
    """RTMDet checkpoint -> YOLO-format ONNX (see module docstring). ``fuse_pre``: input `images_u8`
    uint8 [1,H,W,3] BGR letterboxed, normalisation in the graph (same contract as export_deploy.py)."""
    import onnx
    import torch
    from mmengine.config import Config
    from mmengine.runner import load_checkpoint
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(cfg_path))
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(ckpt), map_location="cpu")    # state_dict = EMA weights (EMAHook swaps them)
    model.eval()
    H, W = hw
    head = model.bbox_head
    sizes =[(int(h), int(w)) for h, w in [((H + s[0] - 1) // s[0], (W + s[0] - 1) // s[0])
                                           for s in head.prior_generator.strides]]
    priors = torch.cat(head.prior_generator.grid_priors(sizes, device="cpu"))[:, :2]   # [N,2] x,y (offset 0)

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model
            self.register_buffer("mean", torch.tensor(MEAN_BGR).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD_BGR).view(1, 3, 1, 1))
            self.register_buffer("pri", priors.view(1, -1, 2))

        def forward(self, x):
            if fuse_pre:                                     # uint8 NHWC BGR
                x = x.permute(0, 3, 1, 2).float()
            else:                                            # float RGB 0..1 (YOLO contract)
                x = x[:, [2, 1, 0]] * 255.0
            x = (x - self.mean) / self.std
            cls, reg = self.m.bbox_head(self.m.extract_feat(x))
            nc = cls[0].shape[1]
            c = torch.cat([t.permute(0, 2, 3, 1).reshape(1, -1, nc) for t in cls], 1).sigmoid()
            d = torch.cat([t.permute(0, 2, 3, 1).reshape(1, -1, 4) for t in reg], 1)
            x1y1 = self.pri - d[..., :2]
            x2y2 = self.pri + d[..., 2:]
            box = torch.cat([(x1y1 + x2y2) / 2, x2y2 - x1y1], -1)
            return torch.cat([box, c], -1).permute(0, 2, 1)   # [1, 4+nc, N]

    w = Wrap().eval()
    dummy = (torch.zeros(1, H, W, 3, dtype=torch.uint8) if fuse_pre else torch.zeros(1, 3, H, W))
    in_name = "images_u8" if fuse_pre else "images"
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(w, dummy, str(out), opset_version=opset, input_names=[in_name],
                          output_names=["output0"], do_constant_folding=True)
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    oshape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    info = {"onnx": str(out), "weights": str(ckpt), "input": in_name,
            "shape": [1, 3, H, W], "dtype": "FLOAT", "outputs": [["output0", oshape]], "opset": opset,
            "size_mb": round(out.stat().st_size / 2**20, 2), "simplified": False, "nms_in_graph": False,
            "fused_pre": fuse_pre, "backend": "mmdet-rtmdet", **LICENSES}
    if fuse_pre:
        info["fused_input"] = {"name": in_name, "dtype": "UINT8", "layout": "NHWC BGR, letterboxed",
                               "shape": [1, H, W, 3]}
    return info
