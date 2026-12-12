"""Unit tests for the optional YOLO + OpenCV computer vision tracking module."""

from __future__ import annotations

from app.vision.vehicle_detection import DetectedVehicle
from app.vision.vehicle_tracking import VehicleTracker


def test_vehicle_tracker_speed_and_density_estimation() -> None:
    tracker = VehicleTracker(meters_per_pixel=0.1, segment_length_m=100.0)

    frame0 = [
        DetectedVehicle((100.0, 200.0, 140.0, 230.0), 0.92, 2, "car"),
        DetectedVehicle((300.0, 200.0, 360.0, 240.0), 0.88, 7, "truck"),
    ]
    est0 = tracker.update(frame0, dt_sec=0.5, frame_index=0)
    assert est0.vehicle_count == 2
    assert est0.class_counts == {"car": 1, "truck": 1}
    assert est0.density_vpkm == 20.0

    # Move both vehicles +25 px in 0.5s -> 2.5 m / 0.5 s = 5.0 m/s
    frame1 = [
        DetectedVehicle((125.0, 200.0, 165.0, 230.0), 0.91, 2, "car"),
        DetectedVehicle((325.0, 200.0, 385.0, 240.0), 0.87, 7, "truck"),
    ]
    est1 = tracker.update(frame1, dt_sec=0.5, frame_index=1)
    assert est1.vehicle_count == 2
    assert abs(est1.avg_speed_mps - 5.0) < 0.05
