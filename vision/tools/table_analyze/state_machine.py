"""Per-table temporal finite state machine and turnover tracker."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class TableState(str, Enum):
    FREE_CLEAN = "FREE_CLEAN"
    OCCUPIED = "OCCUPIED"
    FREE_DIRTY = "FREE_DIRTY"


@dataclass(frozen=True)
class FSMConfig:
    occupy_confirm_s: float = 1.5
    vacate_confirm_s: float = 2.5
    clean_confirm_s: float = 2.0
    dirty_min_tableware: int = 1


@dataclass
class TableSnapshot:
    state: TableState
    occupied: bool
    dirty: bool
    people_count: int
    tableware_count: int
    turnovers: int


class TableStateMachine:
    """Tracks occupancy, cleanliness, and turnover cycles for a single dining table."""

    def __init__(self, table_id: str, config: FSMConfig | None = None):
        self.table_id = table_id
        self.config = config or FSMConfig()
        self.state: TableState | None = None
        self.turnovers: int = 0
        self.events: list[dict[str, Any]] = []

        self._last_t: float | None = None
        self._occupy_candidate_since: float | None = None
        self._vacate_candidate_since: float | None = None
        self._clean_candidate_since: float | None = None
        self._dirty_candidate_since: float | None = None

        self._current_seating_start: float | None = None
        self._current_seating_peak_people: int = 0
        self._current_dirty_since: float | None = None

        self.occupied_seconds: float = 0.0
        self.free_dirty_seconds: float = 0.0
        self.free_clean_seconds: float = 0.0
        self.peak_people_count: int = 0
        self._occupied_people_sum: float = 0.0
        self._occupied_samples: int = 0

    def _record_transition(
        self,
        t_s: float,
        frame_idx: int,
        new_state: TableState,
        extra: dict[str, Any] | None = None,
    ) -> None:
        old_state = self.state
        self.state = new_state
        if old_state is None or old_state == new_state:
            return
        evt: dict[str, Any] = {
            "t_s": round(t_s, 3),
            "frame_idx": frame_idx,
            "table_id": self.table_id,
            "event": "STATE_CHANGE",
            "from": old_state.value,
            "to": new_state.value,
        }
        if extra:
            evt.update(extra)
        self.events.append(evt)

    def update(
        self,
        t_s: float,
        frame_idx: int,
        seated_people_count: int,
        tableware_count: int,
    ) -> TableSnapshot:
        is_dirty_obs = tableware_count >= self.config.dirty_min_tableware

        # Bootstrap initial state from first observation
        if self.state is None:
            if seated_people_count > 0:
                self.state = TableState.OCCUPIED
                self._current_seating_start = t_s
                self._current_seating_peak_people = seated_people_count
            elif is_dirty_obs:
                self.state = TableState.FREE_DIRTY
                self._current_dirty_since = t_s
            else:
                self.state = TableState.FREE_CLEAN
            self._last_t = t_s
        else:
            dt = max(0.0, t_s - (self._last_t if self._last_t is not None else t_s))
            if self.state == TableState.OCCUPIED:
                self.occupied_seconds += dt
            elif self.state == TableState.FREE_DIRTY:
                self.free_dirty_seconds += dt
            else:
                self.free_clean_seconds += dt
            self._last_t = t_s

        # State transitions with temporal hysteresis
        if self.state == TableState.OCCUPIED:
            self._occupy_candidate_since = None
            if seated_people_count > 0:
                self._vacate_candidate_since = None
                self._current_seating_peak_people = max(
                    self._current_seating_peak_people, seated_people_count
                )
            else:
                if self._vacate_candidate_since is None:
                    self._vacate_candidate_since = t_s
                elif t_s - self._vacate_candidate_since >= self.config.vacate_confirm_s:
                    seating_dur = (
                        t_s - self._current_seating_start
                        if self._current_seating_start is not None
                        else 0.0
                    )
                    if is_dirty_obs:
                        self._current_dirty_since = t_s
                        self._record_transition(
                            t_s,
                            frame_idx,
                            TableState.FREE_DIRTY,
                            {
                                "occupancy_duration_s": round(seating_dur, 2),
                                "peak_people_count": self._current_seating_peak_people,
                            },
                        )
                    else:
                        # Table vacated and already clean -> completed turnover
                        self.turnovers += 1
                        self._record_transition(
                            t_s,
                            frame_idx,
                            TableState.FREE_CLEAN,
                            {
                                "turnover_completed": True,
                                "turnover_number": self.turnovers,
                                "occupancy_duration_s": round(seating_dur, 2),
                                "clearing_duration_s": 0.0,
                                "peak_people_count": self._current_seating_peak_people,
                            },
                        )
                        self._current_seating_start = None
                        self._current_seating_peak_people = 0
                    self._vacate_candidate_since = None

        elif self.state == TableState.FREE_DIRTY:
            self._vacate_candidate_since = None
            if seated_people_count > 0:
                self._clean_candidate_since = None
                if self._occupy_candidate_since is None:
                    self._occupy_candidate_since = t_s
                elif t_s - self._occupy_candidate_since >= self.config.occupy_confirm_s:
                    # New party sat before clearing; count previous seating if one occurred
                    if self._current_seating_start is not None:
                        self.turnovers += 1
                    self._current_seating_start = self._occupy_candidate_since
                    self._current_seating_peak_people = seated_people_count
                    self._current_dirty_since = None
                    self._occupy_candidate_since = None
                    self._record_transition(t_s, frame_idx, TableState.OCCUPIED)
            else:
                self._occupy_candidate_since = None
                if not is_dirty_obs:
                    if self._clean_candidate_since is None:
                        self._clean_candidate_since = t_s
                    elif t_s - self._clean_candidate_since >= self.config.clean_confirm_s:
                        clearing_dur = (
                            t_s - self._current_dirty_since
                            if self._current_dirty_since is not None
                            else 0.0
                        )
                        extra: dict[str, Any] = {"clearing_duration_s": round(clearing_dur, 2)}
                        if self._current_seating_start is not None:
                            self.turnovers += 1
                            extra["turnover_completed"] = True
                            extra["turnover_number"] = self.turnovers
                            extra["peak_people_count"] = self._current_seating_peak_people
                            self._current_seating_start = None
                            self._current_seating_peak_people = 0
                        self._current_dirty_since = None
                        self._clean_candidate_since = None
                        self._record_transition(t_s, frame_idx, TableState.FREE_CLEAN, extra)
                else:
                    self._clean_candidate_since = None

        else:  # FREE_CLEAN
            self._vacate_candidate_since = None
            self._clean_candidate_since = None
            if seated_people_count > 0:
                self._dirty_candidate_since = None
                if self._occupy_candidate_since is None:
                    self._occupy_candidate_since = t_s
                elif t_s - self._occupy_candidate_since >= self.config.occupy_confirm_s:
                    self._current_seating_start = self._occupy_candidate_since
                    self._current_seating_peak_people = seated_people_count
                    self._occupy_candidate_since = None
                    self._record_transition(t_s, frame_idx, TableState.OCCUPIED)
            else:
                self._occupy_candidate_since = None
                if is_dirty_obs:
                    if self._dirty_candidate_since is None:
                        self._dirty_candidate_since = t_s
                    elif t_s - self._dirty_candidate_since >= self.config.clean_confirm_s:
                        self._current_dirty_since = self._dirty_candidate_since
                        self._dirty_candidate_since = None
                        self._record_transition(t_s, frame_idx, TableState.FREE_DIRTY)
                else:
                    self._dirty_candidate_since = None

        # Track stats
        if self.state == TableState.OCCUPIED:
            self.peak_people_count = max(self.peak_people_count, seated_people_count)
            self._occupied_people_sum += seated_people_count
            self._occupied_samples += 1

        return TableSnapshot(
            state=self.state,
            occupied=(self.state == TableState.OCCUPIED),
            dirty=(self.state == TableState.FREE_DIRTY) or (self.state == TableState.OCCUPIED and is_dirty_obs),
            people_count=seated_people_count if self.state == TableState.OCCUPIED else 0,
            tableware_count=tableware_count,
            turnovers=self.turnovers,
        )

    def summary(self) -> dict[str, Any]:
        avg_people = (
            self._occupied_people_sum / self._occupied_samples
            if self._occupied_samples > 0
            else 0.0
        )
        return {
            "final_state": self.state.value if self.state else TableState.FREE_CLEAN.value,
            "turnovers": self.turnovers,
            "peak_people_count": self.peak_people_count,
            "avg_people_count_when_occupied": round(avg_people, 2),
            "occupied_seconds": round(self.occupied_seconds, 2),
            "free_dirty_seconds": round(self.free_dirty_seconds, 2),
            "free_clean_seconds": round(self.free_clean_seconds, 2),
        }
