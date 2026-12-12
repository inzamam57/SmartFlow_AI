"""Traffic signal safety verification and spillback protection (Module 7)."""

from __future__ import annotations

from dataclasses import dataclass

from app.utils.config import settings

# Signal link groups in corridor.net.xml (18 indices per junction):
# 0..2: North approach, 3..6: Westbound arterial, 7..9: South approach,
# 10..13: Eastbound arterial, 14..17: Pedestrian crossings
ARTERIAL_LINK_INDICES: tuple[int, ...] = (3, 4, 5, 6, 10, 11, 12, 13)
CROSS_LINK_INDICES: tuple[int, ...] = (0, 1, 2, 7, 8, 9)
PED_LINK_INDICES: tuple[int, ...] = (14, 15, 16, 17)


@dataclass(frozen=True)
class SafetyCheckResult:
    """Result of validating a proposed signal state or transition."""

    safe: bool
    reason: str


class SafetyManager:
    """Enforces hard traffic engineering safety invariants across all intersections."""

    def __init__(
        self,
        min_green_sec: int = settings.min_green_sec,
        max_green_sec: int = settings.max_green_sec,
        yellow_sec: int = settings.yellow_sec,
        all_red_sec: int = settings.all_red_sec,
        ped_clearance_sec: int = 5,
        downstream_block_threshold: float = settings.downstream_capacity_block_threshold,
    ) -> None:
        self.min_green_sec = min_green_sec
        self.max_green_sec = max_green_sec
        self.yellow_sec = yellow_sec
        self.all_red_sec = all_red_sec
        self.ped_clearance_sec = ped_clearance_sec
        self.downstream_block_threshold = downstream_block_threshold

    @staticmethod
    def validate_no_conflicting_greens(state_str: str) -> SafetyCheckResult:
        """Verify that arterial, cross-street, and perpendicular pedestrian greens never conflict."""
        if len(state_str) != 18:
            return SafetyCheckResult(
                False, f"Expected 18-char signal state, got {len(state_str)}"
            )

        art_green = any(state_str[i] in ("G", "g") for i in ARTERIAL_LINK_INDICES)
        crs_green = any(state_str[i] in ("G", "g") for i in CROSS_LINK_INDICES)
        if art_green and crs_green:
            return SafetyCheckResult(
                False, "Conflicting arterial and cross-street movements both green."
            )

        # Crossings 14 & 16 are parallel to East-West (conflict with N-S vehicles);
        # Crossings 15 & 17 are parallel to North-South (conflict with E-W vehicles).
        ew_ped_green = state_str[14] in ("G", "g") or state_str[16] in ("G", "g")
        ns_ped_green = state_str[15] in ("G", "g") or state_str[17] in ("G", "g")
        if ew_ped_green and crs_green:
            return SafetyCheckResult(
                False, "E-W pedestrian crossing green conflicts with cross-street vehicles."
            )
        if ns_ped_green and art_green:
            return SafetyCheckResult(
                False, "N-S pedestrian crossing green conflicts with arterial vehicles."
            )

        return SafetyCheckResult(True, "No conflicting green movements.")

    def can_switch_from_green(self, elapsed_sec: float) -> SafetyCheckResult:
        """Ensure minimum green duration is satisfied before initiating yellow/clearance."""
        if elapsed_sec < self.min_green_sec:
            return SafetyCheckResult(
                False,
                f"Minimum green not reached ({elapsed_sec:.1f}s < {self.min_green_sec}s).",
            )
        return SafetyCheckResult(True, "Minimum green satisfied.")

    def must_switch_from_green(self, elapsed_sec: float) -> bool:
        """Return True when maximum green cap is reached."""
        return elapsed_sec >= self.max_green_sec

    def is_downstream_blocked(self, downstream_free_ratio: float) -> bool:
        """Return True if downstream link occupancy exceeds spillback block threshold."""
        occupied_ratio = 1.0 - max(0.0, min(1.0, downstream_free_ratio))
        return occupied_ratio >= self.downstream_block_threshold
