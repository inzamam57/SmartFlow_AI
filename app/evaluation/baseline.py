"""Mode A: Traditional fixed-time independent traffic signal baseline runner."""

from __future__ import annotations

from app.controllers.signal_controller import configure_fixed_time_baseline
from app.simulation.simulation_runner import SimulationRunResult, run_simulation
from app.simulation.traffic_generator import ScenarioName
from app.utils.config import settings


def run_baseline_experiment(
    scenario: ScenarioName = "medium",
    duration_sec: int | None = None,
    seed: int | None = None,
    use_gui: bool = False,
) -> SimulationRunResult:
    """Run Mode A (fixed-time traffic control) on a scenario with deterministic seed."""
    sim_duration = duration_sec or settings.simulation_duration_sec
    sim_seed = seed if seed is not None else settings.default_seed

    return run_simulation(
        scenario=scenario,
        duration_sec=sim_duration,
        seed=sim_seed,
        use_gui=use_gui,
        mode="baseline",
        on_start=lambda conn, _meta: configure_fixed_time_baseline(conn),
        step_controller=None,
        keep_snapshots=False,
        label=f"eval_baseline_{scenario}_{sim_seed}",
    )
