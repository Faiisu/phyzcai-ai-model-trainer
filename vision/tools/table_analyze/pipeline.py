"""End-to-end backend dining table analysis pipeline and CLI (PHYZRA-15)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Allow running directly as a script from any working directory
_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from table_analyze.detector import RFDETROnnxDetector
from table_analyze.schema import CameraROIConfig, SCHEMA_VERSION, load_roi_config
from table_analyze.state_machine import FSMConfig, TableStateMachine
from table_analyze.tracker import PersonTracker, TrackerConfig
from table_analyze.video import iter_video_frames, probe_video

DEFAULT_MODEL = (
    Path(__file__).resolve().parents[2]
    / "model"
    / "subway-cctv-person-detector"
    / "onnx"
    / "rfdetr-small.onnx"
)


def run_analysis(
    video_source: str | Path,
    roi_config: CameraROIConfig,
    detector: RFDETROnnxDetector,
    tracker_cfg: TrackerConfig | None = None,
    fsm_cfg: FSMConfig | None = None,
    dirty_check_interval_s: float = 0.5,
    process_stride: int = 1,
) -> dict[str, Any]:
    """Run dining table analysis over a video or frame directory and return Contract 2 JSON dict."""
    meta = probe_video(video_source)
    tracker_cfg = tracker_cfg or TrackerConfig()
    fsm_cfg = fsm_cfg or FSMConfig()

    tracker = PersonTracker(roi_config.tables, config=tracker_cfg)
    fsms = {t.table_id: TableStateMachine(t.table_id, config=fsm_cfg) for t in roi_config.tables}
    last_dirty_check_t: dict[str, float] = {t.table_id: -1e9 for t in roi_config.tables}
    cached_tableware: dict[str, list[dict[str, Any]]] = {t.table_id: [] for t in roi_config.tables}

    frames_out: list[dict[str, Any]] = []
    t_wall_start = time.perf_counter()
    processed_count = 0

    for frame_idx, t_s, frame_img in iter_video_frames(video_source):
        if process_stride > 1 and (frame_idx % process_stride) != 0:
            continue
        processed_count += 1

        # 1. Detect persons inside active dining zone
        person_dets = detector.detect_persons(frame_img, active_zone=roi_config.active_zone)
        tracked = tracker.update([(d.bbox, d.score) for d in person_dets], t_s=t_s)

        # Aggregate seated people per table
        seated_counts: dict[str, int] = {t.table_id: 0 for t in roi_config.tables}
        for p in tracked:
            if p.seated and p.table_id is not None:
                seated_counts[p.table_id] += 1

        # 2. Check tabletop crops for tableware (always on first frame, then every dirty_check_interval_s)
        tables_frame: dict[str, Any] = {}
        for table in roi_config.tables:
            tid = table.table_id
            should_check = (t_s - last_dirty_check_t[tid] >= dirty_check_interval_s) or (processed_count == 1)
            if should_check:
                tw_dets = detector.detect_tableware(frame_img, table)
                cached_tableware[tid] = [
                    {
                        "class_name": d.class_name,
                        "score": round(d.score, 3),
                        "bbox": [round(v, 4) for v in d.bbox],
                    }
                    for d in tw_dets
                ]
                last_dirty_check_t[tid] = t_s

            tw_list = cached_tableware[tid]
            snap = fsms[tid].update(
                t_s=t_s,
                frame_idx=frame_idx,
                seated_people_count=seated_counts[tid],
                tableware_count=len(tw_list),
            )
            tables_frame[tid] = {
                "state": snap.state.value,
                "occupied": snap.occupied,
                "dirty": snap.dirty,
                "people_count": snap.people_count,
                "tableware_count": snap.tableware_count,
                "tableware_items": tw_list,
                "turnovers": snap.turnovers,
            }

        frames_out.append(
            {
                "frame_idx": frame_idx,
                "t_s": round(t_s, 3),
                "persons": [
                    {
                        "track_id": p.track_id,
                        "bbox": [round(v, 4) for v in p.bbox],
                        "score": round(p.score, 3),
                        "table_id": p.table_id,
                        "dwell_s": round(p.dwell_s, 2),
                        "speed_norm_per_s": round(p.speed_norm_per_s, 4),
                        "seated": p.seated,
                    }
                    for p in tracked
                ],
                "tables": tables_frame,
            }
        )

    wall_s = time.perf_counter() - t_wall_start
    all_events = sorted(
        (evt for fsm in fsms.values() for evt in fsm.events),
        key=lambda e: (e["frame_idx"], e["table_id"]),
    )
    table_summaries = {tid: fsm.summary() for tid, fsm in fsms.items()}
    total_turnovers = sum(fsm.turnovers for fsm in fsms.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "camera_id": roi_config.camera_id,
        "video": {
            "path": meta.path,
            "width": meta.width,
            "height": meta.height,
            "fps": round(meta.fps, 3),
            "frames": meta.frames,
            "processed_frames": processed_count,
            "process_stride": process_stride,
        },
        "runtime": {
            "model_path": str(detector.model_path),
            "providers": detector.active_providers,
            "wall_seconds": round(wall_s, 2),
            "effective_fps": round(processed_count / wall_s, 2) if wall_s > 0 else 0.0,
            "onnx_inference": detector.latency_summary(),
        },
        "config": {
            "person_thr": detector.person_thr,
            "tableware_thr": detector.tableware_thr,
            "dirty_check_interval_s": dirty_check_interval_s,
            "tracker": asdict(tracker_cfg),
            "fsm": asdict(fsm_cfg),
        },
        "summary": {
            "total_turnovers": total_turnovers,
            "tables": table_summaries,
        },
        "events": all_events,
        "frames": frames_out,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run dining table analysis backend pipeline.")
    ap.add_argument("--video", required=True, help="Path to input video file or extracted frame directory")
    ap.add_argument("--config", required=True, help="Path to camera ROI config JSON (tables.json)")
    ap.add_argument("--out", required=True, help="Path to write output results.json")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to RF-DETR Small ONNX model")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--person-thr", type=float, default=0.42)
    ap.add_argument("--tableware-thr", type=float, default=0.30)
    ap.add_argument("--dirty-interval", type=float, default=0.5, help="Seconds between tabletop tableware checks")
    ap.add_argument("--stride", type=int, default=1, help="Process every Nth frame")
    args = ap.parse_args(argv)

    roi_cfg = load_roi_config(args.config)
    det = RFDETROnnxDetector(
        model_path=args.model,
        device=args.device,
        person_thr=args.person_thr,
        tableware_thr=args.tableware_thr,
    )
    results = run_analysis(
        video_source=args.video,
        roi_config=roi_cfg,
        detector=det,
        dirty_check_interval_s=args.dirty_interval,
        process_stride=args.stride,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"Analyzed {results['video']['processed_frames']} frames in {results['runtime']['wall_seconds']}s "
        f"({results['runtime']['effective_fps']} fps, ORT median {results['runtime']['onnx_inference']['median_ms']} ms) -> {out_path}"
    )
    for tid, s in results["summary"]["tables"].items():
        print(
            f"  {tid}: final={s['final_state']} avg_people={s['avg_people_count_when_occupied']} "
            f"peak={s['peak_people_count']} turnovers={s['turnovers']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
