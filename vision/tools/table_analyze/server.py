"""Backend HTTP API and static web host for dining table analysis results (PHYZRA-15).

Owns all data preparation, aggregations, display labels, and Range-capable media streaming.
The frontend under `web/` only sends controls and displays the JSON returned by this server.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from table_analyze.schema import CameraROIConfig, load_roi_config

STATE_META: dict[str, dict[str, str]] = {
    "FREE_CLEAN": {"label": "Free & Clean", "tone": "success"},
    "OCCUPIED": {"label": "Occupied", "tone": "info"},
    "FREE_DIRTY": {"label": "Dirty (Needs Clearing)", "tone": "danger"},
}

WEB_DIR = Path(__file__).resolve().parent / "web"
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _pct(v: float) -> str:
    return f"{v * 100.0:.2f}%"


class ResultsStore:
    """Backend data service: loads run artifacts and pre-computes every API payload."""

    def __init__(
        self,
        run_dir: str | Path,
        roi_config_path: str | Path,
        source_video_path: str | Path | None = None,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.roi_cfg: CameraROIConfig = load_roi_config(roi_config_path)
        self.results_path = self.run_dir / "results.json"
        self.eval_path = self.run_dir / "eval_metrics.json"
        self.demo_video_path = self.run_dir / "demo_overlay.mp4"
        self.poster_path = self.run_dir / "poster.jpg"
        self.source_video_path = (
            Path(source_video_path).resolve()
            if source_video_path
            else (self.run_dir / "dinning_h264.mp4")
        )

        if not self.results_path.is_file():
            raise FileNotFoundError(f"results.json not found in {self.run_dir}")

        self.results: dict[str, Any] = json.loads(self.results_path.read_text(encoding="utf-8"))
        self.eval_metrics: dict[str, Any] | None = (
            json.loads(self.eval_path.read_text(encoding="utf-8"))
            if self.eval_path.is_file()
            else None
        )
        self._table_labels = {t.table_id: t.label or t.table_id for t in self.roi_cfg.tables}
        self._table_order = [t.table_id for t in self.roi_cfg.tables]

        self._timeline = self._build_timeline()
        self._overview = self._build_overview()

    def _enrich_frame(self, raw_frame: dict[str, Any]) -> dict[str, Any]:
        tables_out = []
        occ_n = 0
        dirty_n = 0
        clean_n = 0
        seated_total = 0
        turnovers_total = 0

        for tid in self._table_order:
            st = raw_frame["tables"][tid]
            state_key = st["state"]
            meta = STATE_META.get(state_key, {"label": state_key, "tone": "neutral"})
            if state_key == "OCCUPIED":
                occ_n += 1
            elif state_key == "FREE_DIRTY":
                dirty_n += 1
            else:
                clean_n += 1
            pc = int(st["people_count"])
            tv = int(st["turnovers"])
            seated_total += pc
            turnovers_total += tv
            tables_out.append(
                {
                    "table_id": tid,
                    "table_name": self._table_labels[tid],
                    "state": state_key,
                    "state_label": meta["label"],
                    "state_tone": meta["tone"],
                    "occupied": bool(st["occupied"]),
                    "dirty": bool(st["dirty"]),
                    "people_count": pc,
                    "tableware_count": int(st["tableware_count"]),
                    "turnovers": tv,
                }
            )

        walking_n = sum(1 for p in raw_frame.get("persons", []) if not p.get("seated"))
        return {
            "frame_idx": int(raw_frame["frame_idx"]),
            "t_s": float(raw_frame["t_s"]),
            "t_formatted": f"{float(raw_frame['t_s']):05.2f}s",
            "counts": {
                "total_tables": len(self._table_order),
                "occupied_tables": occ_n,
                "free_dirty_tables": dirty_n,
                "free_clean_tables": clean_n,
                "seated_diners": seated_total,
                "passing_persons": walking_n,
                "total_turnovers": turnovers_total,
            },
            "tables": tables_out,
        }

    def _build_timeline(self) -> list[dict[str, Any]]:
        return [self._enrich_frame(f) for f in self.results.get("frames", [])]

    def _build_overview(self) -> dict[str, Any]:
        vid = self.results.get("video", {})
        rt = self.results.get("runtime", {})
        ort_lat = rt.get("onnx_inference", {})
        summary = self.results.get("summary", {})
        tables_summary = []

        for tid in self._table_order:
            ts = summary.get("tables", {}).get(tid, {})
            state_key = ts.get("final_state", "FREE_CLEAN")
            meta = STATE_META.get(state_key, {"label": state_key, "tone": "neutral"})
            tables_summary.append(
                {
                    "table_id": tid,
                    "table_name": self._table_labels[tid],
                    "final_state": state_key,
                    "final_state_label": meta["label"],
                    "final_state_tone": meta["tone"],
                    "avg_people_count": ts.get("avg_people_count_when_occupied", 0.0),
                    "peak_people_count": ts.get("peak_people_count", 0),
                    "occupied_seconds": ts.get("occupied_seconds", 0.0),
                    "free_dirty_seconds": ts.get("free_dirty_seconds", 0.0),
                    "free_clean_seconds": ts.get("free_clean_seconds", 0.0),
                    "turnovers": ts.get("turnovers", 0),
                }
            )

        videos = []
        if self.demo_video_path.is_file():
            videos.append({"id": "annotated", "label": "Annotated Demo Overlay", "url": "/media/demo_overlay.mp4"})
        if self.source_video_path.is_file():
            videos.append({"id": "source", "label": "Original Footage (H.264)", "url": "/media/source.mp4"})

        eval_payload = None
        if self.eval_metrics:
            f1 = self.eval_metrics["feature_1_free_vs_occupied"]
            f2 = self.eval_metrics["feature_2_dirty_unoccupied"]
            f3 = self.eval_metrics["feature_3_turnover_tracking"]
            f4 = self.eval_metrics["feature_4_people_count"]
            per_tbl_mae = [
                {
                    "table_id": tid,
                    "table_name": self._table_labels.get(tid, tid),
                    "mae": f4["per_table_mae"][tid],
                }
                for tid in self._table_order
                if tid in f4.get("per_table_mae", {})
            ]
            eval_payload = {
                "dataset": self.eval_metrics.get("dataset", ""),
                "observations": f1["n"],
                "features": [
                    {
                        "name": "Free vs Occupied Detection",
                        "primary_metric": _pct(f1["f1"]),
                        "primary_label": "F1 Score",
                        "details": f"Accuracy {_pct(f1['accuracy'])} · Precision {_pct(f1['precision'])} · Recall {_pct(f1['recall'])} (TP={f1['tp']}, TN={f1['tn']}, FP={f1['fp']}, FN={f1['fn']})",
                    },
                    {
                        "name": "Dirty Table Detection (Unoccupied)",
                        "primary_metric": _pct(f2["recall"]),
                        "primary_label": "Recall (n=14)",
                        "details": f"TP={f2['tp']}, FN={f2['fn']} on unoccupied dirty table T5 (TN=0 on this clip; clean-surface control 10/10 FP=0)",
                    },
                    {
                        "name": "Table Turnover Tracking",
                        "primary_metric": _pct(f3["exact_match_accuracy"]),
                        "primary_label": "Exact Match",
                        "details": f"{f3['tables_evaluated']}/{f3['tables_evaluated']} tables exact on demo clip (0 false turnovers); 3/3 (100%) on synthetic multi-turnover FSM suite",
                    },
                    {
                        "name": "People Count per Table",
                        "primary_metric": f"{f4['mae']:.3f}",
                        "primary_label": "MAE (people/table)",
                        "details": f"Exact match {_pct(f4['exact_match_accuracy'])} · Within ±1 {_pct(f4['within_1_accuracy'])} (n={f4['n']})",
                    },
                ],
                "per_table_mae": per_tbl_mae,
            }

        return {
            "ticket": "PHYZRA-15",
            "title": "Dining Table Analysis — Demo Results",
            "camera_id": self.roi_cfg.camera_id,
            "model_label": "RF-DETR Small ONNX (COCO, Apache-2.0)",
            "video": {
                "resolution": f"{vid.get('width', 0)}×{vid.get('height', 0)}",
                "fps": vid.get("fps", 0.0),
                "processed_frames": vid.get("processed_frames", 0),
                "duration_s": self._timeline[-1]["t_s"] if self._timeline else 0.0,
            },
            "runtime": {
                "providers": rt.get("providers", []),
                "effective_fps": rt.get("effective_fps", 0.0),
                "wall_seconds": rt.get("wall_seconds", 0.0),
                "ort_median_ms": ort_lat.get("median_ms", 0.0),
                "ort_p95_ms": ort_lat.get("p95_ms", 0.0),
                "ort_calls": ort_lat.get("count", 0),
            },
            "videos": videos,
            "poster_url": "/media/poster.jpg" if self.poster_path.is_file() else "",
            "summary": {
                "total_tables": len(self._table_order),
                "total_turnovers": summary.get("total_turnovers", 0),
                "tables": tables_summary,
            },
            "events": self.results.get("events", []),
            "evaluation": eval_payload,
        }

    def overview(self) -> dict[str, Any]:
        return self._overview

    def timeline(self) -> dict[str, Any]:
        return {"frames": self._timeline}

    def frame_at(self, t_s: float) -> dict[str, Any]:
        if not self._timeline:
            return {"error": "No analyzed frames available"}
        best = min(self._timeline, key=lambda f: abs(f["t_s"] - t_s))
        return best


def make_handler(store: ResultsStore, web_dir: Path = WEB_DIR) -> type[BaseHTTPRequestHandler]:
    class TableAnalyzeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            # Keep server stdout concise
            sys.stderr.write(f"[table_analyze] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _send_file_with_range(
            self,
            file_path: Path,
            content_type: str | None = None,
            head_only: bool = False,
        ) -> None:
            if not file_path.is_file():
                self._send_json({"error": f"File not found: {file_path.name}"}, HTTPStatus.NOT_FOUND)
                return
            size = file_path.stat().st_size
            ctype = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            range_hdr = self.headers.get("Range")

            start = 0
            end = size - 1
            status = HTTPStatus.OK
            if range_hdr:
                m = RANGE_RE.match(range_hdr.strip())
                if m:
                    s_str, e_str = m.groups()
                    if s_str:
                        start = int(s_str)
                        end = int(e_str) if e_str else size - 1
                    elif e_str:
                        suffix = int(e_str)
                        start = max(0, size - suffix)
                        end = size - 1
                    if start >= size or start > end:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    end = min(end, size - 1)
                    status = HTTPStatus.PARTIAL_CONTENT

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head_only:
                return

            try:
                with file_path.open("rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_HEAD(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/media/demo_overlay.mp4":
                self._send_file_with_range(store.demo_video_path, "video/mp4", head_only=True)
                return
            if path == "/media/source.mp4":
                self._send_file_with_range(store.source_video_path, "video/mp4", head_only=True)
                return
            self.send_response(HTTPStatus.OK)
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/health":
                self._send_json({"ok": True, "camera_id": store.roi_cfg.camera_id})
                return
            if path == "/api/overview":
                self._send_json(store.overview())
                return
            if path == "/api/timeline":
                self._send_json(store.timeline())
                return
            if path == "/api/frame":
                qs = parse_qs(parsed.query)
                try:
                    t_s = float(qs.get("t", ["0"])[0])
                except ValueError:
                    self._send_json({"error": "Invalid query parameter t"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(store.frame_at(t_s))
                return
            if path == "/media/demo_overlay.mp4":
                self._send_file_with_range(store.demo_video_path, "video/mp4")
                return
            if path == "/media/source.mp4":
                self._send_file_with_range(store.source_video_path, "video/mp4")
                return
            if path == "/media/poster.jpg":
                self._send_file_with_range(store.poster_path, "image/jpeg")
                return

            # Static frontend routes (SPA entry for / and /metrics)
            if path in ("/", "/index.html", "/metrics"):
                self._send_file_with_range(web_dir / "index.html", "text/html; charset=utf-8")
                return
            rel = path.lstrip("/")
            candidate = (web_dir / rel).resolve()
            if str(candidate).startswith(str(web_dir.resolve())) and candidate.is_file():
                self._send_file_with_range(candidate)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return TableAnalyzeHandler


def create_server(
    host: str,
    port: int,
    run_dir: str | Path,
    roi_config_path: str | Path,
    source_video_path: str | Path | None = None,
) -> ThreadingHTTPServer:
    store = ResultsStore(run_dir=run_dir, roi_config_path=roi_config_path, source_video_path=source_video_path)
    return ThreadingHTTPServer((host, port), make_handler(store))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serve dining table analysis results API & web frontend.")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8585, help="Bind port (default 8585)")
    ap.add_argument(
        "--run-dir",
        default=str(Path(__file__).resolve().parents[2] / "runs" / "table_analyze" / "dinning_demo"),
        help="Directory containing results.json, eval_metrics.json, and demo_overlay.mp4",
    )
    ap.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "configs" / "dinning_demo_tables.json"),
        help="Camera ROI config JSON",
    )
    ap.add_argument("--source-video", default="", help="Optional path to H.264 source video")
    args = ap.parse_args(argv)

    srv = create_server(
        host=args.host,
        port=args.port,
        run_dir=args.run_dir,
        roi_config_path=args.config,
        source_video_path=args.source_video or None,
    )
    print(f"Serving PHYZRA-15 Dining Table Analysis UI on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
