"""Unit and integration tests for TraCI collection and traffic analysis engine."""

from __future__ import annotations

from app.algorithms.traffic_analysis import (
    EdgeMetadata,
    VehicleTelemetry,
    analyze_network_snapshot,
    analyze_segment,
    compute_distance_to_next_signal,
)
from app.simulation.simulation_runner import run_simulation


def test_analyze_segment_empty_returns_free_flow() -> None:
    meta = EdgeMetadata("J1_J2", length_m=300.0, num_lanes=2, speed_limit_mps=13.89)
    metrics = analyze_segment(sim_time_sec=10.0, meta=meta, vehicles_on_edge=[])

    assert metrics.vehicle_count == 0
    assert metrics.avg_speed_mps == 13.89
    assert metrics.queue_length_veh == 0
    assert metrics.road_occupancy == 0.0
    assert metrics.downstream_free_ratio == 1.0
    assert metrics.downstream_capacity_veh > 0


def test_analyze_segment_congested_queue_and_density() -> None:
    meta = EdgeMetadata("J1_J2", length_m=300.0, num_lanes=2, speed_limit_mps=13.89)
    vehicles = [
        VehicleTelemetry(
            vehicle_id=f"v{i}",
            x=300.0 + i * 7.0,
            y=0.0,
            speed_mps=0.2 if i < 6 else 8.0,
            acceleration_mps2=0.0,
            lane_id="J1_J2_0",
            edge_id="J1_J2",
            route_edges=("W0_J1", "J1_J2", "J2_J3"),
            waiting_time_sec=12.0 if i < 6 else 0.0,
            accumulated_waiting_sec=12.0 if i < 6 else 0.0,
            lane_position_m=250.0 - i * 7.0,
            distance_to_next_signal_m=50.0 + i * 7.0,
            next_signal_id="J2",
            length_m=4.5,
        )
        for i in range(10)
    ]

    metrics = analyze_segment(sim_time_sec=25.0, meta=meta, vehicles_on_edge=vehicles)
    assert metrics.vehicle_count == 10
    assert metrics.queue_length_veh == 6
    assert abs(metrics.traffic_density_vpkm - (10 / 0.3)) < 0.05
    assert 0.0 < metrics.road_occupancy < 1.0
    assert metrics.downstream_free_ratio == round(1.0 - metrics.road_occupancy, 4)
    assert metrics.traffic_flow_vph > 0.0


def test_compute_distance_to_next_signal() -> None:
    edge_meta = {
        "W0_J1": EdgeMetadata("W0_J1", 250.0, 2, 13.89),
        "J1_J2": EdgeMetadata("J1_J2", 300.0, 2, 13.89),
    }
    sig, dist = compute_distance_to_next_signal(
        edge_id="W0_J1",
        lane_position_m=180.0,
        route_edges=("W0_J1", "J1_J2"),
        route_index=0,
        edge_meta=edge_meta,
    )
    assert sig == "J1"
    assert dist == 70.0


def test_analyze_network_snapshot_intersections() -> None:
    edge_meta = {
        "W0_J1": EdgeMetadata("W0_J1", 250.0, 2, 13.89),
        "J1_J2": EdgeMetadata("J1_J2", 300.0, 2, 13.89),
        "J2_J1": EdgeMetadata("J2_J1", 300.0, 2, 13.89),
        "J1_W0": EdgeMetadata("J1_W0", 250.0, 2, 13.89),
        "N1_J1": EdgeMetadata("N1_J1", 200.0, 1, 11.11),
        "S1_J1": EdgeMetadata("S1_J1", 200.0, 1, 11.11),
    }
    vehicles = [
        VehicleTelemetry("v1", 200.0, 0.0, 10.0, 0.5, "W0_J1_0", "W0_J1", ("W0_J1", "J1_J2"), 0.0, 0.0, 200.0, 50.0, "J1"),
        VehicleTelemetry("v2", 250.0, 10.0, 0.0, 0.0, "N1_J1_0", "N1_J1", ("N1_J1", "J1_S1"), 8.0, 8.0, 185.0, 15.0, "J1"),
    ]
    snap = analyze_network_snapshot(40.0, vehicles, edge_meta)
    assert snap.total_active_vehicles == 2
    assert snap.intersections["J1"].arterial_vehicle_count == 1
    assert snap.intersections["J1"].cross_vehicle_count == 1
    assert snap.intersections["J1"].cross_queue_veh == 1


def test_traci_simulation_runner_integration() -> None:
    res = run_simulation(scenario="low", duration_sec=240, seed=42, mode="smoke_test")
    assert len(res.snapshots) == 240
    assert any(s.total_active_vehicles > 0 for s in res.snapshots)
    assert res.trip_stats.completed_vehicles > 0
    assert res.avg_vehicle_speed_mps > 0.0
