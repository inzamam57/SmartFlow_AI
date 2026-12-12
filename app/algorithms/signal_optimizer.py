"""Explainable adaptive Green-Wave signal optimization engine (Module 6)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.algorithms.arrival_prediction import PlatoonArrivalPrediction
from app.algorithms.som_model import TrafficPatternSOM
from app.algorithms.traffic_analysis import IntersectionMetrics, NetworkSnapshot
from app.controllers.phase_manager import IntersectionPhaseState, PhaseManager
from app.controllers.safety_manager import SafetyManager


@dataclass(frozen=True)
class SignalDecision:
    """Explainable decision record produced by the signal optimization engine."""

    sim_time_sec: float
    signal_id: str
    current_phase: str
    action: str  # HOLD_GREEN, EXTEND_GREEN_WAVE, PREOPEN_GREEN_WAVE, EARLY_YIELD, SPILLBACK_PROTECT, MAX_GREEN_SWITCH, CLEARANCE
    switch_requested: bool
    target_green_sec: float
    predicted_arrival_sec: float | None
    downstream_free_ratio: float
    som_regime: str
    reason: str


class SignalPolicy(ABC):
    """Abstract policy interface enabling future RL integration without changing controllers."""

    @abstractmethod
    def decide(
        self,
        signal_id: str,
        snapshot: NetworkSnapshot,
        phase_state: IntersectionPhaseState,
        platoons: list[PlatoonArrivalPrediction],
        som_regime: str,
        transition_lead_sec: float,
    ) -> SignalDecision:
        """Compute the next control action for a single intersection."""


class AdaptiveGreenWavePolicy(SignalPolicy):
    """Deterministic, explainable predictive Green-Wave optimization policy."""

    def __init__(self, safety_manager: SafetyManager | None = None) -> None:
        self.safety = safety_manager or SafetyManager()

    def decide(
        self,
        signal_id: str,
        snapshot: NetworkSnapshot,
        phase_state: IntersectionPhaseState,
        platoons: list[PlatoonArrivalPrediction],
        som_regime: str,
        transition_lead_sec: float,
    ) -> SignalDecision:
        metrics: IntersectionMetrics = snapshot.intersections[signal_id]
        art_platoons = [p for p in platoons if p.direction in ("arterial_eb", "arterial_wb")]
        crs_platoons = [p for p in platoons if p.direction == "cross_ns"]

        # Select earliest approaching arterial platoon & check downstream exit capacity
        lead_platoon = min(art_platoons, key=lambda p: p.first_vehicle_arrival_sec) if art_platoons else None
        nearest_eta = lead_platoon.first_vehicle_arrival_sec if lead_platoon else None

        # Effective downstream free ratio in direction of approaching arterial flow
        if lead_platoon is not None:
            ds_free = lead_platoon.downstream_free_ratio
        else:
            ds_free = min(metrics.downstream_eb_free_ratio, metrics.downstream_wb_free_ratio)

        downstream_blocked = self.safety.is_downstream_blocked(ds_free)

        # Never interrupt mandatory ped clearance / yellow / all-red phases
        if phase_state.is_clearance_phase:
            return SignalDecision(
                sim_time_sec=snapshot.sim_time_sec,
                signal_id=signal_id,
                current_phase=phase_state.phase_name,
                action="CLEARANCE",
                switch_requested=False,
                target_green_sec=phase_state.target_green_sec,
                predicted_arrival_sec=nearest_eta,
                downstream_free_ratio=ds_free,
                som_regime=som_regime,
                reason=f"Completing mandatory safety clearance ({phase_state.phase_name}).",
            )

        elapsed = phase_state.elapsed_in_phase_sec
        can_switch = self.safety.can_switch_from_green(elapsed).safe

        # ---- PHASE 0: MAIN ARTERIAL GREEN ----
        if phase_state.is_main_green:
            # 1. Anti-spillback protection: stop feeding a saturated downstream link
            if downstream_blocked and can_switch:
                return SignalDecision(
                    sim_time_sec=snapshot.sim_time_sec,
                    signal_id=signal_id,
                    current_phase=phase_state.phase_name,
                    action="SPILLBACK_PROTECT",
                    switch_requested=True,
                    target_green_sec=elapsed,
                    predicted_arrival_sec=nearest_eta,
                    downstream_free_ratio=ds_free,
                    som_regime=som_regime,
                    reason=(
                        f"Downstream capacity critical (free={ds_free:.0%}); "
                        "closing arterial green to prevent intersection spillback."
                    ),
                )

            # Compute adaptive green target from queue + incoming platoon tail
            queue_need = self.safety.min_green_sec + metrics.arterial_queue_veh * 1.8
            platoon_tail_need = 0.0
            if lead_platoon is not None and lead_platoon.first_vehicle_arrival_sec <= 16.0:
                platoon_tail_need = elapsed + min(18.0, lead_platoon.last_vehicle_arrival_sec + 2.0)

            target_green = max(float(self.safety.min_green_sec), queue_need, platoon_tail_need)
            # Reduce green cap slightly if cross street has heavy queue waiting
            cross_pressure_cap = float(self.safety.max_green_sec)
            if metrics.cross_queue_veh >= 5:
                cross_pressure_cap = max(float(self.safety.min_green_sec + 12), float(self.safety.max_green_sec - 12))
            target_green = min(cross_pressure_cap, target_green)

            # 2. Early yield if arterial is clear and cross-street vehicles are waiting
            imminent_arterial = lead_platoon is not None and lead_platoon.first_vehicle_arrival_sec <= 10.0
            if (
                can_switch
                and metrics.arterial_queue_veh == 0
                and metrics.arterial_vehicle_count == 0
                and not imminent_arterial
                and metrics.cross_vehicle_count >= 1
            ):
                return SignalDecision(
                    sim_time_sec=snapshot.sim_time_sec,
                    signal_id=signal_id,
                    current_phase=phase_state.phase_name,
                    action="EARLY_YIELD",
                    switch_requested=True,
                    target_green_sec=elapsed,
                    predicted_arrival_sec=nearest_eta,
                    downstream_free_ratio=ds_free,
                    som_regime=som_regime,
                    reason=(
                        f"Arterial clear with no platoon <10s; yielding to "
                        f"{metrics.cross_vehicle_count} cross-street vehicle(s)."
                    ),
                )

            # 3. Switch once adaptive green target is reached and cross demand exists
            if can_switch and elapsed >= target_green and (metrics.cross_vehicle_count > 0 or crs_platoons):
                return SignalDecision(
                    sim_time_sec=snapshot.sim_time_sec,
                    signal_id=signal_id,
                    current_phase=phase_state.phase_name,
                    action="MAX_GREEN_SWITCH",
                    switch_requested=True,
                    target_green_sec=target_green,
                    predicted_arrival_sec=nearest_eta,
                    downstream_free_ratio=ds_free,
                    som_regime=som_regime,
                    reason=(
                        f"Adaptive main green ({target_green:.0f}s, regime={som_regime}) completed; "
                        f"serving {metrics.cross_vehicle_count} cross vehicle(s)."
                    ),
                )

            # 4. Extend / hold green for incoming Green-Wave platoon
            if lead_platoon is not None and lead_platoon.first_vehicle_arrival_sec <= 15.0:
                return SignalDecision(
                    sim_time_sec=snapshot.sim_time_sec,
                    signal_id=signal_id,
                    current_phase=phase_state.phase_name,
                    action="EXTEND_GREEN_WAVE",
                    switch_requested=False,
                    target_green_sec=target_green,
                    predicted_arrival_sec=nearest_eta,
                    downstream_free_ratio=ds_free,
                    som_regime=som_regime,
                    reason=(
                        f"Holding arterial green ({target_green:.0f}s) for platoon of {lead_platoon.group_size} "
                        f"arriving in {lead_platoon.first_vehicle_arrival_sec:.1f}s–{lead_platoon.last_vehicle_arrival_sec:.1f}s."
                    ),
                )

            return SignalDecision(
                sim_time_sec=snapshot.sim_time_sec,
                signal_id=signal_id,
                current_phase=phase_state.phase_name,
                action="HOLD_GREEN",
                switch_requested=False,
                target_green_sec=target_green,
                predicted_arrival_sec=nearest_eta,
                downstream_free_ratio=ds_free,
                som_regime=som_regime,
                reason=f"Maintaining arterial green (regime={som_regime}, queue={metrics.arterial_queue_veh}).",
            )

        # ---- PHASE 4: CROSS-STREET GREEN ----
        cross_target = min(
            28.0,
            max(float(self.safety.min_green_sec), self.safety.min_green_sec + metrics.cross_queue_veh * 2.2),
        )

        # 1. Predictive Green-Wave Pre-Opening:
        # Trigger switch transition_lead_sec (10s) BEFORE arterial platoon arrives!
        if (
            can_switch
            and lead_platoon is not None
            and not downstream_blocked
            and lead_platoon.first_vehicle_arrival_sec <= (transition_lead_sec + 2.5)
            and (lead_platoon.group_size >= 2 or metrics.cross_queue_veh <= 2)
        ):
            return SignalDecision(
                sim_time_sec=snapshot.sim_time_sec,
                signal_id=signal_id,
                current_phase=phase_state.phase_name,
                action="PREOPEN_GREEN_WAVE",
                switch_requested=True,
                target_green_sec=elapsed,
                predicted_arrival_sec=nearest_eta,
                downstream_free_ratio=ds_free,
                som_regime=som_regime,
                reason=(
                    f"Pre-opening arterial green ({transition_lead_sec:.0f}s clearance lead) for "
                    f"platoon of {lead_platoon.group_size} arriving in {lead_platoon.first_vehicle_arrival_sec:.1f}s."
                ),
            )

        # 2. Yield back early if cross street is empty
        if can_switch and metrics.cross_vehicle_count == 0 and metrics.cross_queue_veh == 0:
            return SignalDecision(
                sim_time_sec=snapshot.sim_time_sec,
                signal_id=signal_id,
                current_phase=phase_state.phase_name,
                action="EARLY_YIELD",
                switch_requested=True,
                target_green_sec=elapsed,
                predicted_arrival_sec=nearest_eta,
                downstream_free_ratio=ds_free,
                som_regime=som_regime,
                reason="Cross street cleared; returning right-of-way to main arterial.",
            )

        # 3. Return to arterial once adaptive cross green completes
        if can_switch and elapsed >= cross_target:
            return SignalDecision(
                sim_time_sec=snapshot.sim_time_sec,
                signal_id=signal_id,
                current_phase=phase_state.phase_name,
                action="MAX_GREEN_SWITCH",
                switch_requested=True,
                target_green_sec=cross_target,
                predicted_arrival_sec=nearest_eta,
                downstream_free_ratio=ds_free,
                som_regime=som_regime,
                reason=f"Cross-street adaptive green ({cross_target:.0f}s) elapsed; switching to arterial.",
            )

        return SignalDecision(
            sim_time_sec=snapshot.sim_time_sec,
            signal_id=signal_id,
            current_phase=phase_state.phase_name,
            action="HOLD_GREEN",
            switch_requested=False,
            target_green_sec=cross_target,
            predicted_arrival_sec=nearest_eta,
            downstream_free_ratio=ds_free,
            som_regime=som_regime,
            reason=f"Serving cross-street demand ({metrics.cross_vehicle_count} veh, target={cross_target:.0f}s).",
        )


class SignalOptimizer:
    """Coordinates SOM regime lookup, arrival predictions, and signal policy decisions."""

    def __init__(
        self,
        policy: SignalPolicy | None = None,
        som_model: TrafficPatternSOM | None = None,
    ) -> None:
        self.policy = policy or AdaptiveGreenWavePolicy()
        self.som_model = som_model

    def classify_intersection_regime(
        self,
        signal_id: str,
        snapshot: NetworkSnapshot,
    ) -> str:
        """Use trained SOM (or deterministic fallback if untrained) to label congestion regime."""
        metrics = snapshot.intersections[signal_id]
        if self.som_model is not None and self.som_model.is_trained:
            # Classify dominant incoming arterial segment
            candidate_edges = [
                e for e in snapshot.segments if e.endswith(f"_{signal_id}")
            ]
            if candidate_edges:
                busiest = max(
                    (snapshot.segments[e] for e in candidate_edges),
                    key=lambda s: s.vehicle_count,
                )
                return self.som_model.predict(busiest).regime_label

        # Fallback classification if SOM artifact not yet loaded
        if metrics.arterial_occupancy >= 0.65 or metrics.total_queue_veh >= 12:
            return "Severe Congestion"
        if metrics.arterial_occupancy >= 0.35 or metrics.total_queue_veh >= 6:
            return "High Traffic"
        if metrics.total_vehicle_count >= 5:
            return "Medium Traffic"
        return "Low Traffic"

    def evaluate_all_signals(
        self,
        snapshot: NetworkSnapshot,
        phase_manager: PhaseManager,
        platoons_by_signal: dict[str, list[PlatoonArrivalPrediction]],
    ) -> dict[str, SignalDecision]:
        """Produce explainable optimization decisions for J1..J4."""
        decisions: dict[str, SignalDecision] = {}
        for sig_id in ("J1", "J2", "J3", "J4"):
            regime = self.classify_intersection_regime(sig_id, snapshot)
            decision = self.policy.decide(
                signal_id=sig_id,
                snapshot=snapshot,
                phase_state=phase_manager.states[sig_id],
                platoons=platoons_by_signal.get(sig_id, []),
                som_regime=regime,
                transition_lead_sec=phase_manager.transition_lead_time_sec,
            )
            decisions[sig_id] = decision
        return decisions
