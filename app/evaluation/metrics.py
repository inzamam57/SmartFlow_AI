"""Performance comparison formulas and metric structures (Module 11)."""

from __future__ import annotations

from dataclasses import dataclass

from app.simulation.simulation_runner import SimulationRunResult


def compute_improvement_pct(baseline_value: float, ai_value: float) -> float:
    """Percentage reduction for metrics where lower is better: ((Baseline - AI) / Baseline) * 100."""
    if baseline_value <= 0.0:
        return 0.0
    return round(((baseline_value - ai_value) / baseline_value) * 100.0, 2)


def compute_increase_pct(baseline_value: float, ai_value: float) -> float:
    """Percentage increase for metrics where higher is better: ((AI - Baseline) / Baseline) * 100."""
    if baseline_value <= 0.0:
        return 0.0
    return round(((ai_value - baseline_value) / baseline_value) * 100.0, 2)


@dataclass(frozen=True)
class ScenarioComparison:
    """Side-by-side Baseline vs AI evaluation metrics for one scenario and seed."""

    scenario: str
    seed: int
    duration_sec: int
    baseline_wait_sec: float
    ai_wait_sec: float
    wait_improvement_pct: float
    baseline_travel_sec: float
    ai_travel_sec: float
    travel_improvement_pct: float
    baseline_max_queue: int
    ai_max_queue: int
    queue_improvement_pct: float
    baseline_speed_mps: float
    ai_speed_mps: float
    speed_increase_pct: float
    baseline_completed: int
    ai_completed: int
    baseline_throughput_vph: float
    ai_throughput_vph: float
    throughput_increase_pct: float


def compare_runs(baseline: SimulationRunResult, ai: SimulationRunResult) -> ScenarioComparison:
    """Compute exact comparison metrics from identical-seed Baseline and AI runs."""
    b_wait = baseline.trip_stats.avg_waiting_time_sec
    a_wait = ai.trip_stats.avg_waiting_time_sec

    b_travel = baseline.trip_stats.avg_travel_time_sec
    a_travel = ai.trip_stats.avg_travel_time_sec

    b_queue = baseline.max_queue_length_veh
    a_queue = ai.max_queue_length_veh

    b_speed = baseline.avg_vehicle_speed_mps
    a_speed = ai.avg_vehicle_speed_mps

    b_done = baseline.trip_stats.completed_vehicles
    a_done = ai.trip_stats.completed_vehicles

    b_tput = baseline.throughput_vph
    a_tput = ai.throughput_vph

    return ScenarioComparison(
        scenario=baseline.scenario,
        seed=baseline.seed,
        duration_sec=baseline.duration_sec,
        baseline_wait_sec=b_wait,
        ai_wait_sec=a_wait,
        wait_improvement_pct=compute_improvement_pct(b_wait, a_wait),
        baseline_travel_sec=b_travel,
        ai_travel_sec=a_travel,
        travel_improvement_pct=compute_improvement_pct(b_travel, a_travel),
        baseline_max_queue=b_queue,
        ai_max_queue=a_queue,
        queue_improvement_pct=compute_improvement_pct(float(b_queue), float(a_queue)),
        baseline_speed_mps=b_speed,
        ai_speed_mps=a_speed,
        speed_increase_pct=compute_increase_pct(b_speed, a_speed),
        baseline_completed=b_done,
        ai_completed=a_done,
        baseline_throughput_vph=b_tput,
        ai_throughput_vph=a_tput,
        throughput_increase_pct=compute_increase_pct(b_tput, a_tput),
    )
