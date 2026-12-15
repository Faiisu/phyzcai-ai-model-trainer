"""Unit and synthetic turnover tests for dining table analysis (PHYZRA-15)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[2]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from table_analyze.eval_table import evaluate_results
from table_analyze.geometry import assign_person_to_table, bbox_iou, point_in_polygon
from table_analyze.schema import TableROI, load_roi_config
from table_analyze.state_machine import FSMConfig, TableState, TableStateMachine
from table_analyze.tracker import PersonTracker, TrackerConfig


class TestSchemaAndGeometry(unittest.TestCase):
    def test_load_demo_roi_config(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "dinning_demo_tables.json"
        cfg = load_roi_config(cfg_path)
        self.assertEqual(cfg.camera_id, "dinning_demo")
        self.assertEqual(len(cfg.tables), 7)
        self.assertEqual([t.table_id for t in cfg.tables], ["T1", "T2", "T3", "T4", "T5", "T6", "T7"])

    def test_point_in_polygon_and_exclusive_assignment(self) -> None:
        t1 = TableROI(
            table_id="T1",
            tabletop_polygon=((0.10, 0.10), (0.30, 0.10), (0.30, 0.30), (0.10, 0.30)),
            seating_polygon=((0.05, 0.05), (0.40, 0.05), (0.40, 0.35), (0.05, 0.35)),
        )
        t2 = TableROI(
            table_id="T2",
            tabletop_polygon=((0.45, 0.10), (0.65, 0.10), (0.65, 0.30), (0.45, 0.30)),
            seating_polygon=((0.35, 0.05), (0.70, 0.05), (0.70, 0.35), (0.35, 0.35)),
        )
        self.assertTrue(point_in_polygon(0.20, 0.20, t1.tabletop_polygon))
        self.assertFalse(point_in_polygon(0.80, 0.80, t1.tabletop_polygon))

        # Anchor inside overlap [0.35..0.40] but closer to T2's tabletop centroid (0.55) vs T1 (0.20)
        # x=0.39 -> dist to T1=0.19, dist to T2=0.16 -> must assign exclusively to T2
        assigned = assign_person_to_table((0.36, 0.15, 0.42, 0.27), [t1, t2], anchor_y_ratio=0.45)
        self.assertEqual(assigned, "T2")

        # Anchor closer to T1 (x=0.36 -> dist T1=0.16, dist T2=0.19) -> T1
        assigned_t1 = assign_person_to_table((0.33, 0.15, 0.39, 0.27), [t1, t2], anchor_y_ratio=0.45)
        self.assertEqual(assigned_t1, "T1")

    def test_bbox_iou(self) -> None:
        self.assertAlmostEqual(bbox_iou((0, 0, 1, 1), (0, 0, 1, 1)), 1.0)
        self.assertAlmostEqual(bbox_iou((0, 0, 0.5, 0.5), (0.6, 0.6, 1.0, 1.0)), 0.0)


class TestTrackerWalkByRejection(unittest.TestCase):
    def test_passing_waitress_not_counted_as_seated(self) -> None:
        t5 = TableROI(
            table_id="T5",
            tabletop_polygon=((0.45, 0.45), (0.55, 0.45), (0.55, 0.55), (0.45, 0.55)),
            seating_polygon=((0.40, 0.40), (0.60, 0.40), (0.60, 0.60), (0.40, 0.60)),
        )
        tracker = PersonTracker(
            [t5],
            TrackerConfig(seated_dwell_s=1.5, max_seated_speed_norm_per_s=0.04, speed_window_s=0.5),
        )
        # Simulate a server walking briskly across T5 from t=2.0s to t=3.2s (speed ~ 0.12/s)
        seated_flags = []
        for i in range(13):
            t = 2.0 + i * 0.1
            cx = 0.42 + i * 0.015  # 0.15 norm units / s
            bbox = (cx - 0.03, 0.42, cx + 0.03, 0.58)
            persons = tracker.update([(bbox, 0.90)], t_s=t)
            seated_flags.extend(p.seated for p in persons)
        self.assertFalse(any(seated_flags), "Fast walk-by must never be marked seated")

    def test_stationary_diner_confirmed_seated(self) -> None:
        t5 = TableROI(
            table_id="T5",
            tabletop_polygon=((0.45, 0.45), (0.55, 0.45), (0.55, 0.55), (0.45, 0.55)),
            seating_polygon=((0.40, 0.40), (0.60, 0.40), (0.60, 0.60), (0.40, 0.60)),
        )
        tracker = PersonTracker(
            [t5],
            TrackerConfig(seated_dwell_s=1.0, max_seated_speed_norm_per_s=0.04),
        )
        # Diner sits down at t=2.0s and stays still until t=3.5s
        last_seated = False
        for i in range(16):
            t = 2.0 + i * 0.1
            bbox = (0.47, 0.43, 0.53, 0.57)
            persons = tracker.update([(bbox, 0.90)], t_s=t)
            if t < 2.95:
                self.assertFalse(persons[0].seated)
            last_seated = persons[0].seated
        self.assertTrue(last_seated)


class TestTableStateMachineAndTurnover(unittest.TestCase):
    def test_full_three_turnover_sequence_with_flicker(self) -> None:
        fsm = TableStateMachine(
            "T1",
            FSMConfig(occupy_confirm_s=1.0, vacate_confirm_s=2.0, clean_confirm_s=2.0, dirty_min_tableware=1),
        )

        # Synthetic 1 Hz timeline covering 3 complete turnovers + transient noise:
        # 0-3s: FREE_CLEAN (0 people, 0 items)
        # 4s: 1-frame person glitch -> must stay FREE_CLEAN
        # 5-15s: Party 1 (2 people, 4 items) -> OCCUPIED at t=6s
        # 10s: 1-frame dropout (0 people) -> hysteresis keeps OCCUPIED
        # 16-23s: Party 1 leaves (0 people, 4 items) -> FREE_DIRTY at t=18s
        # 24-28s: Staff clears table (0 people, 0 items) -> FREE_CLEAN at t=26s (Turnover #1!)
        # 29-36s: Party 2 (3 people, 5 items) -> OCCUPIED at t=30s
        # 37-42s: Party 2 leaves & already clean (0 people, 0 items) -> FREE_CLEAN at t=39s (Turnover #2!)
        # 43-50s: Party 3 (1 person, 2 items) -> OCCUPIED at t=44s
        # 51-56s: Party 3 leaves dirty -> FREE_DIRTY at t=53s
        # 57-62s: Staff clears -> FREE_CLEAN at t=59s (Turnover #3!)
        timeline = []
        for t in range(63):
            if t <= 3:
                obs = (0, 0)
            elif t == 4:
                obs = (1, 0)  # brief glitch
            elif t == 10:
                obs = (0, 4)  # brief detection dropout
            elif 5 <= t <= 15:
                obs = (2, 4)
            elif 16 <= t <= 23:
                obs = (0, 4)
            elif 24 <= t <= 28:
                obs = (0, 0)
            elif 29 <= t <= 36:
                obs = (3, 5)
            elif 37 <= t <= 42:
                obs = (0, 0)
            elif 43 <= t <= 50:
                obs = (1, 2)
            elif 51 <= t <= 56:
                obs = (0, 2)
            else:
                obs = (0, 0)
            snap = fsm.update(t_s=float(t), frame_idx=t, seated_people_count=obs[0], tableware_count=obs[1])
            timeline.append((t, snap))

        # Check key milestones
        self.assertEqual(timeline[4][1].state, TableState.FREE_CLEAN)
        self.assertEqual(timeline[6][1].state, TableState.OCCUPIED)
        self.assertEqual(timeline[10][1].state, TableState.OCCUPIED)
        self.assertEqual(timeline[18][1].state, TableState.FREE_DIRTY)
        self.assertEqual(timeline[26][1].state, TableState.FREE_CLEAN)
        self.assertEqual(timeline[26][1].turnovers, 1)
        self.assertEqual(timeline[39][1].turnovers, 2)
        self.assertEqual(timeline[59][1].turnovers, 3)
        self.assertEqual(fsm.turnovers, 3)

        # Verify evaluation harness scores 100% turnover accuracy on synthetic output
        results_stub = {
            "summary": {"tables": {"T1": fsm.summary()}},
            "frames": [
                {
                    "frame_idx": t,
                    "tables": {
                        "T1": {
                            "occupied": s.occupied,
                            "dirty": s.dirty,
                            "people_count": s.people_count,
                            "turnovers": s.turnovers,
                        }
                    },
                }
                for t, s in timeline
            ],
        }
        gt_stub = {
            "dataset_name": "synthetic_turnover_3x",
            "expected_turnovers": {"T1": 3},
            "keyframes": [
                {"frame_idx": 2, "tables": {"T1": {"occupied": False, "dirty": False, "people_count": 0}}},
                {"frame_idx": 12, "tables": {"T1": {"occupied": True, "dirty": True, "people_count": 2}}},
                {"frame_idx": 20, "tables": {"T1": {"occupied": False, "dirty": True, "people_count": 0}}},
                {"frame_idx": 27, "tables": {"T1": {"occupied": False, "dirty": False, "people_count": 0}}},
            ],
        }
        report = evaluate_results(results_stub, gt_stub)
        self.assertEqual(report["feature_1_free_vs_occupied"]["accuracy"], 1.0)
        self.assertEqual(report["feature_2_dirty_unoccupied"]["accuracy"], 1.0)
        self.assertEqual(report["feature_3_turnover_tracking"]["exact_match_accuracy"], 1.0)
        self.assertEqual(report["feature_4_people_count"]["mae"], 0.0)


class TestResultsServerAPI(unittest.TestCase):
    def test_api_endpoints_and_range_streaming(self) -> None:
        import json
        import tempfile
        import threading
        import urllib.request

        from table_analyze.server import create_server

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            cfg_path = Path(__file__).resolve().parents[1] / "configs" / "dinning_demo_tables.json"
            # Minimal valid results.json & dummy video bytes
            tables_stub = {
                f"T{i}": {
                    "state": "FREE_DIRTY" if i == 5 else "OCCUPIED",
                    "occupied": i != 5,
                    "dirty": True,
                    "people_count": 0 if i == 5 else 2,
                    "tableware_count": 3,
                    "turnovers": 0,
                }
                for i in range(1, 8)
            }
            summary_tables = {
                f"T{i}": {
                    "final_state": "FREE_DIRTY" if i == 5 else "OCCUPIED",
                    "turnovers": 0,
                    "peak_people_count": 0 if i == 5 else 2,
                    "avg_people_count_when_occupied": 0.0 if i == 5 else 2.0,
                    "occupied_seconds": 0.0 if i == 5 else 10.0,
                    "free_dirty_seconds": 10.0 if i == 5 else 0.0,
                    "free_clean_seconds": 0.0,
                }
                for i in range(1, 8)
            }
            (run_dir / "results.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "camera_id": "dinning_demo",
                        "video": {"width": 1920, "height": 1080, "fps": 24.0, "processed_frames": 2},
                        "runtime": {"providers": ["CUDAExecutionProvider"], "effective_fps": 17.0, "wall_seconds": 1.0, "onnx_inference": {"median_ms": 20.0, "p95_ms": 25.0, "count": 2}},
                        "summary": {"total_turnovers": 0, "tables": summary_tables},
                        "events": [],
                        "frames": [
                            {"frame_idx": 0, "t_s": 0.0, "persons": [], "tables": tables_stub},
                            {"frame_idx": 24, "t_s": 1.0, "persons": [], "tables": tables_stub},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "demo_overlay.mp4").write_bytes(b"0123456789ABCDEF")

            srv = create_server("127.0.0.1", 0, run_dir, cfg_path)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/health") as r:
                    self.assertEqual(r.status, 200)
                    self.assertTrue(json.loads(r.read())["ok"])

                with urllib.request.urlopen(f"{base}/api/overview") as r:
                    ov = json.loads(r.read())
                    self.assertEqual(ov["camera_id"], "dinning_demo")
                    self.assertEqual(len(ov["summary"]["tables"]), 7)

                with urllib.request.urlopen(f"{base}/api/frame?t=0.9") as r:
                    fr = json.loads(r.read())
                    self.assertEqual(fr["frame_idx"], 24)
                    self.assertEqual(fr["counts"]["occupied_tables"], 6)
                    self.assertEqual(fr["counts"]["free_dirty_tables"], 1)

                req = urllib.request.Request(f"{base}/media/demo_overlay.mp4", headers={"Range": "bytes=4-9"})
                with urllib.request.urlopen(req) as r:
                    self.assertEqual(r.status, 206)
                    self.assertEqual(r.read(), b"456789")
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
