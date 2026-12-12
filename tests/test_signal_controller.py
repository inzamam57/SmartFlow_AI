"""Unit tests for safety manager, 8-phase state machine, and Green-Wave signal optimizer."""

from __future__ import annotations

from app.algorithms.arrival_prediction import ArrivalPredictor
from app.algorithms.signal_optimizer import AdaptiveGreenWavePolicy, SignalOptimizer
from app.algorithms.traffic_analysis import (
    EdgeMetadata,
    VehicleTelemetry,
    analyze_network_snapshot,
)
from app.controllers.phase_manager import PHASE_STATES, PhaseManager
from app.controllers.safety_manager import SafetyManager


def test_safety_manager_blocks_conflicting_greens() -> None:
    safety = SafetyManager()
    # Both arterial (idx 10) and cross-street (idx 0) green simultaneously
    unsafe = "G" + PHASE_STATES[0][1:]
    assert safety.validate_no_conflicting_greens(unsafe).safe is False

    # N-S pedestrian crossing green while arterial vehicles are green
    unsafe_ped = PHASE_STATES[0][:15] + "G" + PHASE_STATES[0][16:]
    assert safety.validate_no_conflicting_greens(unsafe_ped).safe is False

    # All configured 8 phases are conflict-free
    for state in PHASE_STATES:
        assert safety.validate_no_conflicting_greens(state).safe is True


def test_phase_manager_enforces_min_green_and_full_clearance_cycle() -> None:
    pm = PhaseManager(SafetyManager(min_green_sec=10, max_green_sec=55, yellow_sec=3, all_red_sec=2, ped_clearance_sec=5))
    # Cannot switch before min_green_sec
    for _ in range(9):
        pm.step("J1", 1.0)
    assert pm.request_phase_switch("J1") is False
    assert pm.states["J1"].phase_index == 0

    # At 10s, switch enters phase 1 (MAIN_PED_CLEAR), then 2 (YELLOW), then 3 (ALL_RED), then 4 (CROSS_GREEN)
    pm.step("J1", 1.0)
    assert pm.request_phase_switch("J1") is True
    assert pm.states["J1"].phase_name == "MAIN_PED_CLEAR"

    visited = [pm.states["J1"].phase_name]
    for _ in range(10):  # 5s ped clear + 3s yellow + 2s all-red = 10s
        pm.step("J1", 1.0)
        if pm.states["J1"].phase_name != visited[-1]:
            visited.append(pm.states["J1"].phase_name)

    assert visited == [
        "MAIN_PED_CLEAR",
        "MAIN_YELLOW",
        "ALL_RED_TO_CROSS",
        "CROSS_GREEN",
    ]


def test_green_wave_preopen_and_spillback_protection() -> None:
    edge_meta = {
        "W0_J1": EdgeMetadata("W0_J1", 250.0, 2, 13.89),
        "J1_J2": EdgeMetadata("J1_J2", 300.0, 2, 13.89),
        "J2_J3": EdgeMetadata("J2_J3", 380.0, 2, 13.89),
        "J3_J4": EdgeMetadata("J3_J4", 280.0, 2, 13.89),
        "J4_E5": EdgeMetadata("J4_E5", 250.0, 2, 13.89),
        "E5_J4": EdgeMetadata("E5_J4", 250.0, 2, 13.89),
        "J4_J3": EdgeMetadata("J4_J3", 280.0, 2, 13.89),
        "J3_J2": EdgeMetadata("J3_J2", 380.0, 2, 13.89),
        "J2_J1": EdgeMetadata("J2_J1", 300.0, 2, 13.89),
        "J1_W0": EdgeMetadata("J1_W0", 250.0, 2, 13.89),
        "N1_J1": EdgeMetadata("N1_J1", 200.0, 1, 11.11),
        "S1_J1": EdgeMetadata("S1_J1", 200.0, 1, 11.11),
        "N2_J2": EdgeMetadata("N2_J2", 200.0, 1, 11.11),
        "S2_J2": EdgeMetadata("S2_J2", 200.0, 1, 11.11),
        "N3_J3": EdgeMetadata("N3_J3", 200.0, 1, 11.11),
        "S3_J3": EdgeMetadata("S3_J3", 200.0, 1, 11.11),
        "N4_J4": EdgeMetadata("N4_J4", 200.0, 1, 11.11),
        "S4_J4": EdgeMetadata("S4_J4", 200.0, 1, 11.11),
    }

    # Put J2 in CROSS_GREEN for 12s while a 4-vehicle platoon approaches J2 (~9s ETA)
    pm = PhaseManager()
    pm.states["J2"].phase_index = 4
    pm.states["J2"].elapsed_in_phase_sec = 12.0

    platoon_vehs = [
        VehicleTelemetry(
            f"p{i}",
            430.0 - i * 10.0,
            0.0,
            12.0,
            0.0,
            "J1_J2_0",
            "J1_J2",
            ("W0_J1", "J1_J2", "J2_J3"),
            0.0,
            0.0,
            190.0 - i * 10.0,
            110.0 + i * 10.0,
            "J2",
        )
        for i in range(4)
    ]
    snap = analyze_network_snapshot(60.0, platoon_vehs, edge_meta)
    predictor = ArrivalPredictor()
    platoons = predictor.predict_platoons(snap)
    optimizer = SignalOptimizer(policy=AdaptiveGreenWavePolicy())
    decisions = optimizer.evaluate_all_signals(snap, pm, platoons)

    assert decisions["J2"].action == "PREOPEN_GREEN_WAVE"
    assert decisions["J2"].switch_requested is True

    # Now saturate downstream J2_J3 (>80% occupancy) and verify J2 in MAIN_GREEN triggers SPILLBACK_PROTECT
    pm.states["J2"].phase_index = 0
    pm.states["J2"].elapsed_in_phase_sec = 12.0
    jammed_ds = [
        VehicleTelemetry(
            f"jam_{i}",
            600.0,
            0.0,
            0.0,
            0.0,
            "J2_J3_0",
            "J2_J3",
            ("J2_J3", "J3_J4"),
            20.0,
            20.0,
            10.0 + (i % 45) * 7.0,
            100.0,
            "J3",
            length_m=6.0,
        )
        for i in range(85)
    ]
    snap_jam = analyze_network_snapshot(75.0, platoon_vehs + jammed_ds, edge_meta)
    platoons_jam = predictor.predict_platoons(snap_jam)
    dec_jam = optimizer.evaluate_all_signals(snap_jam, pm, platoons_jam)

    assert dec_jam["J2"].action == "SPILLBACK_PROTECT"
    assert dec_jam["J2"].switch_requested is True
