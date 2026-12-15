"""Data schemas and JSON contract loaders for dining table analysis."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class TableROI:
    table_id: str
    tabletop_polygon: tuple[tuple[float, float], ...]
    seating_polygon: tuple[tuple[float, float], ...]
    label: str = ""

    def tabletop_bbox(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.tabletop_polygon]
        ys = [p[1] for p in self.tabletop_polygon]
        return (min(xs), min(ys), max(xs), max(ys))


@dataclass(frozen=True)
class CameraROIConfig:
    camera_id: str
    active_zone: tuple[float, float, float, float]
    tables: tuple[TableROI, ...]
    notes: str = ""


def _validate_polygon(pts: Sequence[Sequence[float]], name: str) -> tuple[tuple[float, float], ...]:
    if len(pts) < 3:
        raise ValueError(f"{name} must have at least 3 vertices")
    out: list[tuple[float, float]] = []
    for p in pts:
        if len(p) != 2:
            raise ValueError(f"{name} vertex must be [x, y], got {p!r}")
        x, y = float(p[0]), float(p[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"{name} vertex out of normalized [0, 1] bounds: {p!r}")
        out.append((x, y))
    return tuple(out)


def load_roi_config(path: str | Path) -> CameraROIConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    az = raw.get("active_zone", [0.0, 0.0, 1.0, 1.0])
    if len(az) != 4:
        raise ValueError(f"active_zone must be [x1, y1, x2, y2], got {az!r}")
    x1, y1, x2, y2 = (float(v) for v in az)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"Invalid active_zone bounds: {az!r}")

    tables: list[TableROI] = []
    seen_ids: set[str] = set()
    for item in raw.get("tables", []):
        tid = str(item["table_id"])
        if tid in seen_ids:
            raise ValueError(f"Duplicate table_id: {tid}")
        seen_ids.add(tid)
        tables.append(
            TableROI(
                table_id=tid,
                label=str(item.get("label", "")),
                tabletop_polygon=_validate_polygon(item["tabletop_polygon"], f"{tid}.tabletop_polygon"),
                seating_polygon=_validate_polygon(item["seating_polygon"], f"{tid}.seating_polygon"),
            )
        )
    if not tables:
        raise ValueError("Camera ROI config must define at least one table")
    return CameraROIConfig(
        camera_id=str(raw["camera_id"]),
        active_zone=(x1, y1, x2, y2),
        tables=tuple(tables),
        notes=str(raw.get("notes", "")),
    )
