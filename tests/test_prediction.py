"""Unit tests for predictive vehicle and platoon arrival estimation."""

from __future__ import annotations

from app.algorithms.arrival_prediction import ArrivalPredictor
from app.algorithms.traffic_analysis import (
    EdgeMetadata,
    SegmentMetrics,
    VehicleTelemetry,
    analyze_network_snapshot,
)


def test_zero_speed_stopped_vehicle_does_not_divide_by_zero() -> None:
    predictor = ArrivalPredictor()
    veh = VehicleTelemetry(
        vehicle_id="v_stop",
        x=400.0,
        y=0.0,
        speed_mps=0.0,
        acceleration_mps2=0.0,
        lane_id="J1_J2_0",
        edge_id="J1_J2",
        route_edges=("W0_J1", "J1_J2", "J2_J3"),
        waiting_time_sec=15.0,
        accumulated_waiting_sec=15.0,
        lane_position_m=240.0,
        distance_to_next_signal_m=60.0,
        next_signal_id="J2",
    )
    seg = SegmentMetrics(
        sim_time_sec=50.0,
        edge_id="J1_J2",
        vehicle_count=6,
        avg_speed_mps=1.5,
        traffic_density_vpkm=20.0,
        queue_length_veh=4,
        queue_length_m=28.0,
        road_occupancy=0.35,
        avg_waiting_time_sec=12.0,
        traffic_flow_vph=108.0,
        downstream_capacity_veh=70,
        downstream_free_ratio=0.65,
        estimated_travel_time_sec=60.0,
    )
    est = predictor.predict_vehicle_arrival(veh, seg)
    assert est is not None
    assert est.is_stopped is True
    assert est.predicted_eta_sec > est.queue_delay_sec > 0.0
    assert est.effective_speed_mps >= predictor.min_effective_speed_mps


def test_platoon_first_avg_last_arrival_ordering() -> None:
    predictor = ArrivalPredictor()
    edge_meta = {
        "J1_J2": EdgeMetadata("J1_J2", 300.0, 2, 13.89),
        "J2_J3": EdgeMetadata("J2_J3", 380.0, 2, 13.89),
    }
    vehicles = [
        VehicleTelemetry("v1", 500.0, 0.0, 12.0, 0.2, "J1_J2_0", "J1_J2", ("J1_J2", "J2_J3"), 0.0, 0.0, 240.0, 60.0, "J2"),
        VehicleTelemetry("v2", 470.0, 0.0, 11.5, 0.1, "J1_J2_0", "J1_J2", ("J1_J2", "J2_J3"), 0.0, 0.0, 210.0, 90.0, "J2"),
        VehicleTelemetry("v3", 440.0, 0.0, 11.0, 0.0, "J1_J2_0", "J1_J2", ("J1_J2", "J2_J3"), 0.0, 0.0, 180.0, 120.0, "J2"),
    ]
    snap = analyze_network_snapshot(30.0, vehicles, edge_meta)
    platoons = predictor.predict_platoons(snap, horizon_sec=45.0)

    j2_platoons = platoons["J2"]
    assert len(j2_platoons) == 1
    p = j2_platoons[0]
    assert p.group_size == 3
    assert p.first_vehicle_arrival_sec <= p.avg_group_arrival_sec <= p.last_vehicle_arrival_sec
    assert p.direction == "arterial_eb"
    assert p.downstream_edge_id == "J2_J3"
    assert p.congestion_warning is False
