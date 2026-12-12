"""Predictive vehicle and platoon arrival engine (Module 5)."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.algorithms.traffic_analysis import (
    EDGE_TO_DOWNSTREAM_SIGNAL,
    NetworkSnapshot,
    SegmentMetrics,
    VehicleTelemetry,
)
from app.utils.config import settings


@dataclass(frozen=True)
class VehicleArrivalEstimate:
    """Arrival time forecast for an individual vehicle approaching a signal."""

    vehicle_id: str
    edge_id: str
    target_signal_id: str
    distance_m: float
    current_speed_mps: float
    effective_speed_mps: float
    naive_eta_sec: float
    predicted_eta_sec: float
    queue_delay_sec: float
    is_stopped: bool


@dataclass(frozen=True)
class PlatoonArrivalPrediction:
    """Group-level arrival prediction for a vehicle platoon approaching a signal."""

    target_signal_id: str
    approach_edge_id: str
    direction: str  # "arterial_eb", "arterial_wb", "cross_ns"
    group_size: int
    first_vehicle_arrival_sec: float
    avg_group_arrival_sec: float
    last_vehicle_arrival_sec: float
    avg_distance_m: float
    avg_speed_mps: float
    predicted_approach_density_vpkm: float
    downstream_edge_id: str | None
    downstream_free_ratio: float
    downstream_capacity_veh: int
    congestion_warning: bool
    vehicle_estimates: tuple[VehicleArrivalEstimate, ...] = field(default_factory=tuple)


def _edge_direction(edge_id: str) -> str:
    if edge_id in ("W0_J1", "J1_J2", "J2_J3", "J3_J4"):
        return "arterial_eb"
    if edge_id in ("E5_J4", "J4_J3", "J3_J2", "J2_J1"):
        return "arterial_wb"
    return "cross_ns"


def _downstream_edge_for_approach(edge_id: str) -> str | None:
    mapping = {
        "W0_J1": "J1_J2",
        "J1_J2": "J2_J3",
        "J2_J3": "J3_J4",
        "J3_J4": "J4_E5",
        "E5_J4": "J4_J3",
        "J4_J3": "J3_J2",
        "J3_J2": "J2_J1",
        "J2_J1": "J1_W0",
    }
    return mapping.get(edge_id)


class ArrivalPredictor:
    """Estimates individual and platoon arrival times using kinematics and congestion state."""

    def __init__(
        self,
        min_effective_speed_mps: float = settings.min_effective_speed_mps,
        saturation_headway_sec: float = settings.saturation_headway_sec,
        ewma_alpha: float = 0.35,
    ) -> None:
        self.min_effective_speed_mps = max(0.5, min_effective_speed_mps)
        self.saturation_headway_sec = max(1.0, saturation_headway_sec)
        self.ewma_alpha = ewma_alpha
        self._historical_segment_speed: dict[str, float] = {}

    def update_history(self, snapshot: NetworkSnapshot) -> None:
        """Update smoothed historical speeds per road segment."""
        for edge_id, seg in snapshot.segments.items():
            if seg.vehicle_count <= 0:
                continue
            prev = self._historical_segment_speed.get(edge_id, seg.avg_speed_mps)
            self._historical_segment_speed[edge_id] = (
                self.ewma_alpha * seg.avg_speed_mps + (1.0 - self.ewma_alpha) * prev
            )

    def predict_vehicle_arrival(
        self,
        vehicle: VehicleTelemetry,
        segment: SegmentMetrics | None,
        speed_limit_mps: float = settings.arterial_speed_limit_mps,
    ) -> VehicleArrivalEstimate | None:
        """Estimate ETA for a single vehicle approaching its next signalized junction."""
        if vehicle.next_signal_id is None or vehicle.distance_to_next_signal_m is None:
            return None

        dist = max(0.0, vehicle.distance_to_next_signal_m)
        cur_speed = max(0.0, vehicle.speed_mps)
        is_stopped = cur_speed < 0.5

        naive_speed = max(self.min_effective_speed_mps, cur_speed)
        naive_eta = dist / naive_speed

        occupancy = segment.road_occupancy if segment else 0.0
        queue_veh = segment.queue_length_veh if segment else 0
        seg_avg_speed = segment.avg_speed_mps if segment else speed_limit_mps
        hist_speed = self._historical_segment_speed.get(vehicle.edge_id, seg_avg_speed)

        # Congestion-damped cruise speed based on occupancy & historical segment speed
        congestion_factor = max(0.25, 1.0 - 0.65 * occupancy)
        cruise_target = min(speed_limit_mps, max(self.min_effective_speed_mps, hist_speed * congestion_factor))

        # Project short-horizon kinematic blend (1.5s lookahead acceleration bounded safely)
        accel_clamped = max(-3.0, min(2.6, vehicle.acceleration_mps2))
        projected_speed = max(0.0, min(speed_limit_mps, cur_speed + accel_clamped * 1.5))

        if is_stopped:
            # Stopped vehicle: must wait for queue ahead to discharge + accelerate
            est_queue_ahead = max(0.5, min(float(queue_veh), dist / 7.0))
            queue_delay = est_queue_ahead * self.saturation_headway_sec
            effective_speed = max(self.min_effective_speed_mps, 0.7 * cruise_target)
            travel_eta = dist / effective_speed
            predicted_eta = queue_delay + travel_eta
        else:
            # Moving vehicle: blend current kinematics with congestion-damped cruise speed
            effective_speed = max(
                self.min_effective_speed_mps,
                0.50 * projected_speed + 0.30 * cruise_target + 0.20 * seg_avg_speed,
            )
            # Partial queue delay if there is a standing queue near the stop bar
            queue_delay = 0.0
            if queue_veh > 0 and dist > 15.0:
                queue_delay = min(15.0, queue_veh * 0.65 * self.saturation_headway_sec)
            elif queue_veh > 0:
                queue_delay = min(10.0, queue_veh * 0.4 * self.saturation_headway_sec)
            predicted_eta = (dist / effective_speed) + queue_delay

        return VehicleArrivalEstimate(
            vehicle_id=vehicle.vehicle_id,
            edge_id=vehicle.edge_id,
            target_signal_id=vehicle.next_signal_id,
            distance_m=round(dist, 2),
            current_speed_mps=round(cur_speed, 2),
            effective_speed_mps=round(effective_speed, 2),
            naive_eta_sec=round(naive_eta, 2),
            predicted_eta_sec=round(max(0.0, predicted_eta), 2),
            queue_delay_sec=round(queue_delay, 2),
            is_stopped=is_stopped,
        )

    def predict_platoons(
        self,
        snapshot: NetworkSnapshot,
        horizon_sec: float = 45.0,
    ) -> dict[str, list[PlatoonArrivalPrediction]]:
        """Group approaching vehicles per intersection and forecast platoon arrivals."""
        self.update_history(snapshot)

        by_edge: dict[str, list[VehicleArrivalEstimate]] = {}
        for veh in snapshot.vehicles:
            if veh.edge_id not in EDGE_TO_DOWNSTREAM_SIGNAL:
                continue
            seg = snapshot.segments.get(veh.edge_id)
            est = self.predict_vehicle_arrival(veh, seg)
            if est is None:
                continue
            if est.predicted_eta_sec <= horizon_sec:
                by_edge.setdefault(veh.edge_id, []).append(est)

        predictions_by_signal: dict[str, list[PlatoonArrivalPrediction]] = {
            f"J{i}": [] for i in range(1, 5)
        }

        for edge_id, estimates in by_edge.items():
            if not estimates:
                continue
            estimates.sort(key=lambda e: e.predicted_eta_sec)
            target_sig = EDGE_TO_DOWNSTREAM_SIGNAL[edge_id]
            seg = snapshot.segments.get(edge_id)

            ds_edge_id = _downstream_edge_for_approach(edge_id)
            ds_seg = snapshot.segments.get(ds_edge_id) if ds_edge_id else None
            ds_free_ratio = ds_seg.downstream_free_ratio if ds_seg else 1.0
            ds_cap_veh = ds_seg.downstream_capacity_veh if ds_seg else 50
            congestion_warning = ds_free_ratio < (1.0 - settings.downstream_capacity_caution_threshold)

            etas = [e.predicted_eta_sec for e in estimates]
            dists = [e.distance_m for e in estimates]
            speeds = [e.current_speed_mps for e in estimates]

            # Forecasted density near intersection once platoon reaches approach
            current_density = seg.traffic_density_vpkm if seg else 0.0
            projected_density = round(current_density + len(estimates) * 1.5, 2)

            platoon = PlatoonArrivalPrediction(
                target_signal_id=target_sig,
                approach_edge_id=edge_id,
                direction=_edge_direction(edge_id),
                group_size=len(estimates),
                first_vehicle_arrival_sec=round(min(etas), 2),
                avg_group_arrival_sec=round(sum(etas) / len(etas), 2),
                last_vehicle_arrival_sec=round(max(etas), 2),
                avg_distance_m=round(sum(dists) / len(dists), 2),
                avg_speed_mps=round(sum(speeds) / len(speeds), 2),
                predicted_approach_density_vpkm=projected_density,
                downstream_edge_id=ds_edge_id,
                downstream_free_ratio=round(ds_free_ratio, 4),
                downstream_capacity_veh=ds_cap_veh,
                congestion_warning=congestion_warning,
                vehicle_estimates=tuple(estimates),
            )
            predictions_by_signal[target_sig].append(platoon)

        return predictions_by_signal
