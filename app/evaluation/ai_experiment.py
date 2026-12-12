"""Mode B: Proposed AI predictive Green-Wave synchronization experiment runner."""

from __future__ import annotations

from app.algorithms.som_model import TrafficPatternSOM
from app.controllers.signal_controller import AITrafficSignalController
from app.simulation.simulation_runner import SimulationRunResult, run_simulation
from app.simulation.traffic_generator import ScenarioName
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


def run_ai_experiment(
    scenario: ScenarioName = "medium",
    duration_sec: int | None = None,
    seed: int | None = None,
    use_gui: bool = False,
    som_model: TrafficPatternSOM | None = None,
) -> SimulationRunResult:
    """Run Mode B (adaptive predictive Green-Wave control) with deterministic seed."""
    sim_duration = duration_sec or settings.simulation_duration_sec
    sim_seed = seed if seed is not None else settings.default_seed

    loaded_som = som_model
    if loaded_som is None:
        som_path = settings.models_dir / "traffic_som.pkl"
        if som_path.exists():
            loaded_som = TrafficPatternSOM.load(som_path)
        else:
            logger.warning("SOM model not found at %s; running with deterministic fallback labels.", som_path)

    controller = AITrafficSignalController(som_model=loaded_som)

    return run_simulation(
        scenario=scenario,
        duration_sec=sim_duration,
        seed=sim_seed,
        use_gui=use_gui,
        mode="ai",
        on_start=controller.initialize_traci,
        step_controller=controller.step,
        keep_snapshots=False,
        label=f"eval_ai_{scenario}_{sim_seed}",
    )
