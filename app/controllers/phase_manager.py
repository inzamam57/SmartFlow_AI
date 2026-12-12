"""Deterministic 8-phase traffic signal state machine with pedestrian and clearance safety."""

from __future__ import annotations

from dataclasses import dataclass

from app.controllers.safety_manager import SafetyManager
from app.utils.config import settings

# Exact 18-character SUMO signal state strings matching corridor.net.xml
PHASE_STATES: tuple[str, ...] = (
    "rrrgGGgrrrgGGgGrGr",  # 0: Main Arterial Green + Parallel Ped Walk
    "rrrgGGgrrrgGGgrrrr",  # 1: Main Arterial Green + Ped Clearance
    "rrryyyyrrryyyyrrrr",  # 2: Main Arterial Yellow
    "rrrrrrrrrrrrrrrrrr",  # 3: All-Red Clearance
    "gGgrrrrgGgrrrrrGrG",  # 4: Cross-Street Green + Parallel Ped Walk
    "gGgrrrrgGgrrrrrrrr",  # 5: Cross-Street Green + Ped Clearance
    "yyyrrrryyyrrrrrrrr",  # 6: Cross-Street Yellow
    "rrrrrrrrrrrrrrrrrr",  # 7: All-Red Clearance
)

PHASE_NAMES: tuple[str, ...] = (
    "MAIN_GREEN",
    "MAIN_PED_CLEAR",
    "MAIN_YELLOW",
    "ALL_RED_TO_CROSS",
    "CROSS_GREEN",
    "CROSS_PED_CLEAR",
    "CROSS_YELLOW",
    "ALL_RED_TO_MAIN",
)


@dataclass
class IntersectionPhaseState:
    """Live phase timer state for a single intersection."""

    signal_id: str
    phase_index: int = 0
    elapsed_in_phase_sec: float = 0.0
    target_green_sec: float = float(settings.fixed_main_green_sec)
    is_transitioning: bool = False

    @property
    def phase_name(self) -> str:
        return PHASE_NAMES[self.phase_index]

    @property
    def state_string(self) -> str:
        return PHASE_STATES[self.phase_index]

    @property
    def is_main_green(self) -> bool:
        return self.phase_index == 0

    @property
    def is_cross_green(self) -> bool:
        return self.phase_index == 4

    @property
    def is_clearance_phase(self) -> bool:
        return self.phase_index in (1, 2, 3, 5, 6, 7)

    @property
    def remaining_green_sec(self) -> float:
        if self.phase_index not in (0, 4):
            return 0.0
        return max(0.0, round(self.target_green_sec - self.elapsed_in_phase_sec, 1))


class PhaseManager:
    """Enforces safe 8-phase progression and clearance intervals for all 4 signals."""

    def __init__(self, safety_manager: SafetyManager | None = None) -> None:
        self.safety = safety_manager or SafetyManager()
        for state_str in PHASE_STATES:
            res = self.safety.validate_no_conflicting_greens(state_str)
            if not res.safe:
                raise ValueError(f"Unsafe phase configuration '{state_str}': {res.reason}")

        # Fixed non-bypassable clearance durations
        self.clearance_durations: dict[int, int] = {
            1: self.safety.ped_clearance_sec,
            2: self.safety.yellow_sec,
            3: self.safety.all_red_sec,
            5: self.safety.ped_clearance_sec,
            6: self.safety.yellow_sec,
            7: self.safety.all_red_sec,
        }
        self.transition_lead_time_sec: float = float(
            self.safety.ped_clearance_sec + self.safety.yellow_sec + self.safety.all_red_sec
        )

        self.states: dict[str, IntersectionPhaseState] = {
            f"J{i}": IntersectionPhaseState(signal_id=f"J{i}") for i in range(1, 5)
        }

    def request_phase_switch(self, signal_id: str) -> bool:
        """Initiate a safe transition from an active green phase into pedestrian/yellow clearance."""
        st = self.states[signal_id]
        if st.is_clearance_phase:
            return False

        check = self.safety.can_switch_from_green(st.elapsed_in_phase_sec)
        if not check.safe:
            return False

        # Advance 0 -> 1 (Main Ped Clear) or 4 -> 5 (Cross Ped Clear)
        st.phase_index = (st.phase_index + 1) % 8
        st.elapsed_in_phase_sec = 0.0
        st.is_transitioning = True
        return True

    def extend_green(self, signal_id: str, new_target_sec: float) -> float:
        """Adjust target green duration within [min_green, max_green] bounds."""
        st = self.states[signal_id]
        clamped = max(
            float(self.safety.min_green_sec),
            min(float(self.safety.max_green_sec), float(new_target_sec)),
        )
        st.target_green_sec = max(st.elapsed_in_phase_sec, clamped)
        return st.target_green_sec

    def step(self, signal_id: str, dt_sec: float = 1.0) -> tuple[int, bool]:
        """Advance timers by dt_sec and progress clearance phases automatically.

        Returns (current_phase_index, phase_changed).
        """
        st = self.states[signal_id]
        st.elapsed_in_phase_sec += dt_sec
        changed = False

        if st.is_clearance_phase:
            req_dur = self.clearance_durations[st.phase_index]
            if st.elapsed_in_phase_sec >= req_dur:
                st.phase_index = (st.phase_index + 1) % 8
                st.elapsed_in_phase_sec = 0.0
                changed = True
                if st.phase_index == 0:
                    st.target_green_sec = float(settings.fixed_main_green_sec)
                    st.is_transitioning = False
                elif st.phase_index == 4:
                    st.target_green_sec = float(settings.fixed_cross_green_sec)
                    st.is_transitioning = False
        else:
            # Hard max_green enforcement
            if self.safety.must_switch_from_green(st.elapsed_in_phase_sec):
                st.phase_index = (st.phase_index + 1) % 8
                st.elapsed_in_phase_sec = 0.0
                st.is_transitioning = True
                changed = True

        return st.phase_index, changed
