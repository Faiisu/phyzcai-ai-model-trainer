"""Lightweight IoU multi-object tracker with dwell-time and walk-by filtering."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import assign_person_to_table, bbox_iou, person_anchor
from .schema import TableROI


@dataclass(frozen=True)
class TrackerConfig:
    iou_threshold: float = 0.30
    max_missed_frames: int = 12
    anchor_y_ratio: float = 0.45
    seated_dwell_s: float = 1.0
    max_seated_speed_norm_per_s: float = 0.045
    speed_window_s: float = 1.0


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    score: float
    last_seen_t: float
    missed_frames: int = 0
    current_table_id: str | None = None
    table_entered_t: float | None = None
    anchor_history: list[tuple[float, float, float]] = field(default_factory=list)
    speed_norm_per_s: float = 0.0

    def dwell_s(self, now_t: float) -> float:
        if self.current_table_id is None or self.table_entered_t is None:
            return 0.0
        return max(0.0, now_t - self.table_entered_t)


@dataclass(frozen=True)
class TrackedPerson:
    track_id: int
    bbox: tuple[float, float, float, float]
    score: float
    table_id: str | None
    dwell_s: float
    speed_norm_per_s: float
    seated: bool


class PersonTracker:
    """Assigns persistent track IDs and classifies seated patrons vs passing staff."""

    def __init__(self, tables: Sequence[TableROI], config: TrackerConfig | None = None):
        self.tables = tuple(tables)
        self.config = config or TrackerConfig()
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def _update_track_motion(self, track: Track, t_s: float, bbox: tuple[float, float, float, float]) -> None:
        ax, ay = person_anchor(bbox, y_ratio=self.config.anchor_y_ratio)
        track.anchor_history.append((t_s, ax, ay))
        cutoff = t_s - self.config.speed_window_s
        while len(track.anchor_history) > 2 and track.anchor_history[0][0] < cutoff:
            track.anchor_history.pop(0)
        if len(track.anchor_history) >= 2:
            t0, x0, y0 = track.anchor_history[0]
            dt = t_s - t0
            if dt > 1e-6:
                track.speed_norm_per_s = math.hypot(ax - x0, ay - y0) / dt
            else:
                track.speed_norm_per_s = 0.0
        else:
            track.speed_norm_per_s = 0.0

    def _update_track_table(self, track: Track, t_s: float, table_id: str | None) -> None:
        if table_id != track.current_table_id:
            track.current_table_id = table_id
            track.table_entered_t = t_s if table_id is not None else None
        elif table_id is not None and track.table_entered_t is None:
            track.table_entered_t = t_s

    def update(
        self,
        detections: Sequence[tuple[tuple[float, float, float, float], float]],
        t_s: float,
    ) -> list[TrackedPerson]:
        """Match person detections to active tracks and return current tracked persons.

        detections: sequence of ((x1, y1, x2, y2), score) in normalized [0, 1] coords.
        """
        active_ids = list(self._tracks.keys())
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if active_ids and detections:
            cost = np.ones((len(active_ids), len(detections)), dtype=np.float32)
            for ti, tid in enumerate(active_ids):
                tb = self._tracks[tid].bbox
                for di, (db, _) in enumerate(detections):
                    cost[ti, di] = 1.0 - bbox_iou(tb, db)
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if 1.0 - cost[r, c] >= self.config.iou_threshold:
                    tid = active_ids[r]
                    db, score = detections[c]
                    tr = self._tracks[tid]
                    tr.bbox = tuple(float(v) for v in db)
                    tr.score = float(score)
                    tr.last_seen_t = t_s
                    tr.missed_frames = 0
                    self._update_track_motion(tr, t_s, tr.bbox)
                    assigned = assign_person_to_table(tr.bbox, self.tables, self.config.anchor_y_ratio)
                    self._update_track_table(tr, t_s, assigned)
                    matched_tracks.add(tid)
                    matched_dets.add(c)

        # Age unmatched tracks
        expired: list[int] = []
        for tid in active_ids:
            if tid not in matched_tracks:
                tr = self._tracks[tid]
                tr.missed_frames += 1
                if tr.missed_frames > self.config.max_missed_frames:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        # Spawn tracks for unmatched detections
        for di, (db, score) in enumerate(detections):
            if di in matched_dets:
                continue
            bbox = tuple(float(v) for v in db)
            tr = Track(
                track_id=self._next_id,
                bbox=bbox,
                score=float(score),
                last_seen_t=t_s,
            )
            self._next_id += 1
            self._update_track_motion(tr, t_s, bbox)
            assigned = assign_person_to_table(bbox, self.tables, self.config.anchor_y_ratio)
            self._update_track_table(tr, t_s, assigned)
            self._tracks[tr.track_id] = tr

        # Build output for currently visible tracks (and briefly occluded tracks <= 3 frames)
        out: list[TrackedPerson] = []
        for tid in sorted(self._tracks.keys()):
            tr = self._tracks[tid]
            if tr.missed_frames > 0:
                continue
            dwell = tr.dwell_s(t_s)
            is_slow = tr.speed_norm_per_s <= self.config.max_seated_speed_norm_per_s
            seated = (
                tr.current_table_id is not None
                and is_slow
                and (dwell >= self.config.seated_dwell_s or t_s < self.config.seated_dwell_s)
            )
            out.append(
                TrackedPerson(
                    track_id=tr.track_id,
                    bbox=tr.bbox,
                    score=tr.score,
                    table_id=tr.current_table_id,
                    dwell_s=dwell,
                    speed_norm_per_s=tr.speed_norm_per_s,
                    seated=seated,
                )
            )
        return out
