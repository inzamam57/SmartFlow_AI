"""Simulation and analytics service layer backing FastAPI endpoints."""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone

from sqlalchemy import desc

from app.algorithms.arrival_prediction import PlatoonArrivalPrediction
from app.algorithms.signal_optimizer import SignalDecision
from app.algorithms.som_model import TrafficPatternSOM
from app.algorithms.traffic_analysis import (
    NetworkSnapshot,
    collect_and_analyze_step,
    extract_edge_metadata,
)
from app.controllers.phase_manager import PHASE_NAMES, PhaseManager
from app.controllers.signal_controller import (
    AITrafficSignalController,
    configure_fixed_time_baseline,
)
from app.database.db import get_db_session, init_db
from app.database.models import (
    IntersectionTelemetryRecord,
    PerformanceComparisonRecord,
    SignalDecisionLogRecord,
    SimulationRunRecord,
)
from app.simulation.network import build_corridor_network
from app.simulation.traci_manager import TraCIManager
from app.simulation.traffic_generator import (
    ScenarioName,
    generate_routes_xml,
    generate_sumocfg,
)
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class SimulationService:
    """Thread-safe controller managing live SUMO runs, telemetry state, and DB queries."""

    def __init__(self) -> None:
        init_db()
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self.running: bool = False
        self.run_id: int | None = None
        self.mode: str = "ai"
        self.scenario: ScenarioName = "medium"
        self.seed: int = settings.default_seed
        self.duration_sec: int = 300
        self.sim_time_sec: float = 0.0
        self.completed_vehicles: int = 0
        self.last_error: str | None = None

        self.latest_snapshot: NetworkSnapshot | None = None
        self.latest_platoons: dict[str, list[PlatoonArrivalPrediction]] = {}
        self.latest_decisions: dict[str, SignalDecision] = {}
        self.latest_regimes: dict[str, str] = {f"J{i}": "Unknown" for i in range(1, 5)}
        self.phase_manager: PhaseManager = PhaseManager()
        self.decision_history: deque[dict] = deque(maxlen=250)
        self.som_model: TrafficPatternSOM | None = self._load_som_if_exists()

    @staticmethod
    def _load_som_if_exists() -> TrafficPatternSOM | None:
        model_path = settings.models_dir / "traffic_som.pkl"
        if model_path.exists():
            try:
                return TrafficPatternSOM.load(model_path)
            except Exception as exc:
                logger.warning("Failed to load SOM model at %s: %s", model_path, exc)
        return None

    def reload_som(self) -> TrafficPatternSOM | None:
        with self._lock:
            self.som_model = self._load_som_if_exists()
            return self.som_model

    def start_simulation(
        self,
        mode: str = "ai",
        scenario: ScenarioName = "medium",
        duration_sec: int = 300,
        seed: int = 42,
        use_gui: bool = False,
        step_delay_sec: float = 0.1,
    ) -> int:
        """Launch a live SUMO simulation in a background thread."""
        with self._lock:
            if self.running:
                raise RuntimeError("A simulation is already running. Stop it first.")

            self._stop_event.clear()
            self.running = True
            self.mode = mode
            self.scenario = scenario
            self.seed = seed
            self.duration_sec = duration_sec
            self.sim_time_sec = 0.0
            self.completed_vehicles = 0
            self.last_error = None
            self.latest_snapshot = None
            self.latest_platoons = {}
            self.latest_decisions = {}
            self.decision_history.clear()
            self.phase_manager = PhaseManager()
            self.reload_som()

            with get_db_session() as db:
                rec = SimulationRunRecord(
                    mode=mode,
                    scenario=scenario,
                    seed=seed,
                    status="running",
                    duration_sec=duration_sec,
                )
                db.add(rec)
                db.flush()
                self.run_id = rec.id

            self._worker = threading.Thread(
                target=self._run_loop,
                args=(mode, scenario, duration_sec, seed, use_gui, step_delay_sec, self.run_id),
                daemon=True,
            )
            self._worker.start()
            return self.run_id

    def stop_simulation(self) -> bool:
        """Signal the background simulation loop to stop cleanly."""
        with self._lock:
            if not self.running:
                return False
            self._stop_event.set()
            return True

    def _run_loop(
        self,
        mode: str,
        scenario: ScenarioName,
        duration_sec: int,
        seed: int,
        use_gui: bool,
        step_delay_sec: float,
        run_id: int,
    ) -> None:
        try:
            settings.ensure_directories()
            net_file = settings.network_dir / "corridor.net.xml"
            if not net_file.exists():
                net_file = build_corridor_network()

            route_file = generate_routes_xml(scenario=scenario, duration_sec=duration_sec, seed=seed)
            tripinfo_file = settings.config_dir / f"live_tripinfo_{run_id}.xml"
            cfg_file = generate_sumocfg(
                net_file=net_file,
                route_file=route_file,
                duration_sec=duration_sec,
                output_path=settings.config_dir / f"live_{run_id}.sumocfg",
                tripinfo_file=tripinfo_file,
            )

            mgr = TraCIManager(
                sumocfg_path=cfg_file,
                use_gui=use_gui,
                seed=seed,
                label=f"live_run_{run_id}",
            )

            controller = AITrafficSignalController(som_model=self.som_model)
            max_queue = 0
            speed_samples: list[float] = []

            with mgr.session() as conn:
                edge_meta = extract_edge_metadata(conn)
                if mode == "ai":
                    controller.initialize_traci(conn, edge_meta)
                else:
                    configure_fixed_time_baseline(conn)

                num_steps = int(duration_sec / settings.sumo_step_length)
                for _ in range(num_steps):
                    if self._stop_event.is_set():
                        break

                    sim_time = mgr.step()
                    snap = collect_and_analyze_step(conn, sim_time, edge_meta)

                    step_q = sum(s.queue_length_veh for s in snap.segments.values())
                    max_queue = max(max_queue, step_q)
                    if snap.vehicles:
                        speed_samples.append(snap.network_avg_speed_mps)

                    step_logs: list[dict] = []
                    regimes: dict[str, str] = {}

                    if mode == "ai":
                        step_logs = controller.step(conn, snap, edge_meta)
                        for sig_id in ("J1", "J2", "J3", "J4"):
                            dec = controller.last_decisions.get(sig_id)
                            regimes[sig_id] = dec.som_regime if dec else "Unknown"
                        pm_state = controller.phase_manager
                        platoons = controller.last_platoons
                        decisions = controller.last_decisions
                    else:
                        # Query actual TraCI phase state in fixed-time mode
                        for sig_id in ("J1", "J2", "J3", "J4"):
                            p_idx = int(conn.trafficlight.getPhase(sig_id)) % len(PHASE_NAMES)
                            st_str = str(conn.trafficlight.getRedYellowGreenState(sig_id))
                            next_sw = float(conn.trafficlight.getNextSwitch(sig_id))
                            rem = max(0.0, next_sw - sim_time)
                            st = self.phase_manager.states[sig_id]
                            st.phase_index = p_idx
                            st.target_green_sec = rem
                            st.elapsed_in_phase_sec = 0.0
                            regimes[sig_id] = controller.optimizer.classify_intersection_regime(sig_id, snap)
                            _ = st_str
                        pm_state = self.phase_manager
                        platoons = controller.predictor.predict_platoons(snap)
                        decisions = {}

                    with self._lock:
                        self.sim_time_sec = sim_time
                        self.completed_vehicles += snap.total_arrived_step
                        self.latest_snapshot = snap
                        self.latest_platoons = platoons
                        self.latest_decisions = decisions
                        self.latest_regimes = regimes
                        self.phase_manager = pm_state
                        for entry in step_logs:
                            self.decision_history.appendleft(entry)

                    # Persist every 2s to SQLite to keep DB compact and responsive
                    if int(sim_time) % 2 == 0 or step_logs:
                        self._persist_step(run_id, sim_time, snap, pm_state, regimes, step_logs)

                    if step_delay_sec > 0:
                        time.sleep(step_delay_sec)

            avg_spd = round(sum(speed_samples) / len(speed_samples), 3) if speed_samples else 0.0
            with get_db_session() as db:
                rec = db.get(SimulationRunRecord, run_id)
                if rec is not None:
                    rec.status = "stopped" if self._stop_event.is_set() else "completed"
                    rec.ended_at = datetime.now(timezone.utc)
                    rec.completed_vehicles = self.completed_vehicles
                    rec.max_queue_length_veh = max_queue
                    rec.avg_vehicle_speed_mps = avg_spd
                    rec.throughput_vph = round(
                        self.completed_vehicles * (3600.0 / max(1.0, self.sim_time_sec)), 2
                    )

        except Exception as exc:
            logger.exception("Live simulation run %d failed: %s", run_id, exc)
            with self._lock:
                self.last_error = str(exc)
            with get_db_session() as db:
                rec = db.get(SimulationRunRecord, run_id)
                if rec is not None:
                    rec.status = "failed"
                    rec.ended_at = datetime.now(timezone.utc)
        finally:
            with self._lock:
                self.running = False

    @staticmethod
    def _persist_step(
        run_id: int,
        sim_time: float,
        snap: NetworkSnapshot,
        pm: PhaseManager,
        regimes: dict[str, str],
        step_logs: list[dict],
    ) -> None:
        with get_db_session() as db:
            if int(sim_time) % 2 == 0:
                for sig_id, m in snap.intersections.items():
                    st = pm.states[sig_id]
                    db.add(
                        IntersectionTelemetryRecord(
                            run_id=run_id,
                            sim_time_sec=sim_time,
                            signal_id=sig_id,
                            arterial_count=m.arterial_vehicle_count,
                            cross_count=m.cross_vehicle_count,
                            total_count=m.total_vehicle_count,
                            queue_length_veh=m.total_queue_veh,
                            avg_speed_mps=m.arterial_avg_speed_mps,
                            traffic_density_vpkm=m.traffic_density_vpkm,
                            road_occupancy=m.arterial_occupancy,
                            avg_waiting_time_sec=m.avg_waiting_time_sec,
                            downstream_eb_free_ratio=m.downstream_eb_free_ratio,
                            downstream_wb_free_ratio=m.downstream_wb_free_ratio,
                            som_regime=regimes.get(sig_id, "Unknown"),
                            phase_name=st.phase_name,
                            remaining_green_sec=st.remaining_green_sec,
                        )
                    )
            for entry in step_logs:
                db.add(
                    SignalDecisionLogRecord(
                        run_id=run_id,
                        sim_time_sec=float(entry["sim_time_sec"]),
                        signal_id=str(entry["signal_id"]),
                        current_phase=str(entry["current_phase"]),
                        applied_phase=str(entry["applied_phase"]),
                        action=str(entry["action"]),
                        switched=bool(entry["switched"]),
                        target_green_sec=float(entry["target_green_sec"]),
                        predicted_arrival_sec=entry.get("predicted_arrival_sec"),
                        downstream_free_ratio=float(entry["downstream_free_ratio"]),
                        som_regime=str(entry["som_regime"]),
                        reason=str(entry["reason"]),
                    )
                )

    def get_performance_comparisons(self) -> list[PerformanceComparisonRecord]:
        with get_db_session() as db:
            return list(
                db.query(PerformanceComparisonRecord)
                .order_by(desc(PerformanceComparisonRecord.created_at))
                .all()
            )

    def get_recent_decision_logs(self, limit: int = 50) -> list[dict]:
        with self._lock:
            if self.decision_history:
                return list(self.decision_history)[:limit]

        with get_db_session() as db:
            rows = (
                db.query(SignalDecisionLogRecord)
                .order_by(desc(SignalDecisionLogRecord.id))
                .limit(limit)
                .all()
            )
            return [
                {
                    "sim_time_sec": r.sim_time_sec,
                    "signal_id": r.signal_id,
                    "current_phase": r.current_phase,
                    "applied_phase": r.applied_phase,
                    "action": r.action,
                    "switched": r.switched,
                    "target_green_sec": r.target_green_sec,
                    "predicted_arrival_sec": r.predicted_arrival_sec,
                    "downstream_free_ratio": r.downstream_free_ratio,
                    "som_regime": r.som_regime,
                    "reason": r.reason,
                }
                for r in rows
            ]


service = SimulationService()
