"""2D geometry helpers and exclusive person-to-table assignment."""

from __future__ import annotations

import math
from typing import Sequence

from .schema import TableROI


def point_in_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test (inclusive of standard interior)."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def polygon_centroid(polygon: Sequence[tuple[float, float]]) -> tuple[float, float]:
    n = len(polygon)
    return (
        sum(p[0] for p in polygon) / n,
        sum(p[1] for p in polygon) / n,
    )


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def person_anchor(bbox: Sequence[float], y_ratio: float = 0.45) -> tuple[float, float]:
    """Return torso anchor point in normalized [0, 1] coordinates.

    For elevated oblique CCTV views, the upper-torso anchor aligns much better with
    a seated diner's table zone than bottom-center foot coordinates.
    """
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), y1 + y_ratio * (y2 - y1))


def assign_person_to_table(
    bbox: Sequence[float],
    tables: Sequence[TableROI],
    anchor_y_ratio: float = 0.45,
) -> str | None:
    """Assign a person bbox to at most one table whose seating polygon contains its anchor.

    When multiple seating polygons overlap, selects the table whose tabletop centroid
    is closest to the person's anchor.
    """
    ax, ay = person_anchor(bbox, y_ratio=anchor_y_ratio)
    best_tid: str | None = None
    best_dist = float("inf")
    for table in tables:
        if point_in_polygon(ax, ay, table.seating_polygon):
            cx, cy = polygon_centroid(table.tabletop_polygon)
            dist = math.hypot(ax - cx, ay - cy)
            if dist < best_dist:
                best_dist = dist
                best_tid = table.table_id
    return best_tid
