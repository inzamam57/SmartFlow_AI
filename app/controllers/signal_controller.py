"""TraCI traffic signal controller for Baseline (Fixed-Time) and AI Green-Wave modes."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import traci

from app.algorithms.arrival_prediction import ArrivalPredictor, PlatoonArrivalPrediction
from app.algorithms.signal_optimizer import SignalDecision, SignalOptimizer
from app.algorithms.som_model import TrafficPatternSOM
from app.algorithms.traffic_analysis import EdgeMetadata, NetworkSnapshot
from app.controllers.phase_manager import PHASE_STATES, PhaseManager
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


def configure_fixed_time_baseline(conn: Any) -> None:
    """Apply clean 60s fixed-time TLS programs (30s main, 20s cross + clearances) to J1..J4."""
    main_walk = max(5, settings.fixed_main_green_sec - 5)
    cross_walk = max(5, settings.fixed_cross_green_sec - 5)
    durations = [
        main_walk,
        5,
        settings.yellow_sec,
        settings.all_red_sec,
        cross_walk,
        5,
        settings.yellow_sec,
        settings.all_red_sec,
    ]
    phases = [
        traci.trafficlight.Phase(dur, state)
        for dur, state in zip(durations, PHASE_STATES)
    ]
    for sig_id in ("J1", "J2", "J3", "J4"):
        logic = traci.trafficlight.Logic(
            programID="baseline_fixed",
            type=0,
            currentPhaseIndex=0,
            phases=phases,
        )
        conn.trafficlight.setProgramLogic(sig_id, logic)
        conn.trafficlight.setProgram(sig_id, "baseline_fixed")


class AITrafficSignalController:
    """Executes predictive Green-Wave signal control on J1..J4 via TraCI."""

    def __init__(
        self,
        som_model: TrafficPatternSOM | None = None,
        phase_manager: PhaseManager | None = None,
        predictor: ArrivalPredictor | None = None,
        optimizer: SignalOptimizer | None = None,
    ) -> None:
        self.phase_manager = phase_manager or PhaseManager()
        self.predictor = predictor or ArrivalPredictor()
        self.optimizer = optimizer or SignalOptimizer(som_model=som_model)
        self.last_platoons: dict[str, list[PlatoonArrivalPrediction]] = {}
        self.last_decisions: dict[str, SignalDecision] = {}

    def initialize_traci(self, conn: Any, edge_meta: dict[str, EdgeMetadata] | None = None) -> None:
        """Disable SUMO internal fixed cycling by holding active phase states via TraCI."""
        for sig_id in ("J1", "J2", "J3", "J4"):
            st = self.phase_manager.states[sig_id]
            conn.trafficlight.setRedYellowGreenState(sig_id, st.state_string)

    def step(
        self,
        conn: Any,
        snapshot: NetworkSnapshot,
        edge_meta: dict[str, EdgeMetadata],
    ) -> list[dict]:
        """Run one control step: predict arrivals, optimize timings, enforce safety, push to TraCI."""
        step_logs: list[dict] = []
        dt = settings.sumo_step_length

        try:
            platoons = self.predictor.predict_platoons(snapshot)
            decisions = self.optimizer.evaluate_all_signals(
                snapshot=snapshot,
                phase_manager=self.phase_manager,
                platoons_by_signal=platoons,
            )
            self.last_platoons = platoons
            self.last_decisions = decisions

            for sig_id in ("J1", "J2", "J3", "J4"):
                dec = decisions[sig_id]
                switched = False

                if dec.switch_requested:
                    switched = self.phase_manager.request_phase_switch(sig_id)
                elif not self.phase_manager.states[sig_id].is_clearance_phase:
                    self.phase_manager.extend_green(sig_id, dec.target_green_sec)

                if not switched:
                    _, auto_changed = self.phase_manager.step(sig_id, dt_sec=dt)
                    switched = auto_changed

                new_state = self.phase_manager.states[sig_id]
                safety_check = self.phase_manager.safety.validate_no_conflicting_greens(
                    new_state.state_string
                )
                if not safety_check.safe:
                    raise RuntimeError(
                        f"Safety violation blocked at {sig_id}: {safety_check.reason}"
                    )

                conn.trafficlight.setRedYellowGreenState(sig_id, new_state.state_string)

                if switched or dec.action in ("EXTEND_GREEN_WAVE", "PREOPEN_GREEN_WAVE", "SPILLBACK_PROTECT"):
                    entry = asdict(dec)
                    entry["applied_phase"] = new_state.phase_name
                    entry["switched"] = switched
                    step_logs.append(entry)

        except Exception as exc:
            logger.error(
                "AI controller fallback triggered at t=%.1fs: %s",
                snapshot.sim_time_sec,
                exc,
            )
            configure_fixed_time_baseline(conn)

        return step_logs
