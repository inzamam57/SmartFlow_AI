"""Unit tests for Baseline vs AI performance metric calculations."""

from __future__ import annotations

from app.evaluation.metrics import (
    compare_runs,
    compute_improvement_pct,
    compute_increase_pct,
)
from app.simulation.simulation_runner import SimulationRunResult, TripSummaryStats


def test_percentage_improvement_and_increase_formulas() -> None:
    assert compute_improvement_pct(40.0, 28.0) == 30.0
    assert compute_improvement_pct(20.0, 25.0) == -25.0
    assert compute_improvement_pct(0.0, 5.0) == 0.0

    assert compute_increase_pct(1000.0, 1250.0) == 25.0
    assert compute_increase_pct(1000.0, 900.0) == -10.0


def test_compare_runs_populates_all_fields() -> None:
    base = SimulationRunResult(
        mode="baseline",
        scenario="medium",
        seed=42,
        duration_sec=600,
        trip_stats=TripSummaryStats(200, 30.0, 120.0, 35.0, 6000.0),
        max_queue_length_veh=40,
        avg_vehicle_speed_mps=8.0,
        throughput_vph=1200.0,
    )
    ai = SimulationRunResult(
        mode="ai",
        scenario="medium",
        seed=42,
        duration_sec=600,
        trip_stats=TripSummaryStats(230, 18.0, 96.0, 20.0, 4140.0),
        max_queue_length_veh=24,
        avg_vehicle_speed_mps=10.0,
        throughput_vph=1380.0,
    )
    comp = compare_runs(base, ai)
    assert comp.wait_improvement_pct == 40.0
    assert comp.travel_improvement_pct == 20.0
    assert comp.queue_improvement_pct == 40.0
    assert comp.speed_increase_pct == 25.0
    assert comp.throughput_increase_pct == 15.0
