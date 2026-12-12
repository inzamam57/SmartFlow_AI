"""TraCI vehicle telemetry collection (Module 2) and traffic analysis engine (Module 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import traci.constants as tc

from app.utils.config import settings

_VEHICLE_SUBSCRIPTION_VARS: tuple[int, ...] = (
    tc.VAR_POSITION,
    tc.VAR_SPEED,
    tc.VAR_ACCELERATION,
    tc.VAR_LANE_ID,
    tc.VAR_ROAD_ID,
    tc.VAR_EDGES,
    tc.VAR_ROUTE_INDEX,
    tc.VAR_WAITING_TIME,
    tc.VAR_ACCUMULATED_WAITING_TIME,
    tc.VAR_LANEPOSITION,
    tc.VAR_LENGTH,
    tc.VAR_TYPE,
)

# Mapping of directed road edges to the signalized junction at their downstream end
EDGE_TO_DOWNSTREAM_SIGNAL: dict[str, str] = {
    "W0_J1": "J1",
    "J1_J2": "J2",
    "J2_J3": "J3",
    "J3_J4": "J4",
    "E5_J4": "J4",
    "J4_J3": "J3",
    "J3_J2": "J2",
    "J2_J1": "J1",
    "N1_J1": "J1",
    "S1_J1": "J1",
    "N2_J2": "J2",
    "S2_J2": "J2",
    "N3_J3": "J3",
    "S3_J3": "J3",
    "N4_J4": "J4",
    "S4_J4": "J4",
}

# Downstream edge for straight-through Eastbound and Westbound arterial movements
EASTBOUND_NEXT_EDGE: dict[str, str] = {
    "W0_J1": "J1_J2",
    "J1_J2": "J2_J3",
    "J2_J3": "J3_J4",
    "J3_J4": "J4_E5",
}

WESTBOUND_NEXT_EDGE: dict[str, str] = {
    "E5_J4": "J4_J3",
    "J4_J3": "J3_J2",
    "J3_J2": "J2_J1",
    "J2_J1": "J1_W0",
}

SIGNAL_INCOMING_EDGES: dict[str, dict[str, tuple[str, ...]]] = {
    "J1": {"arterial": ("W0_J1", "J2_J1"), "cross": ("N1_J1", "S1_J1")},
    "J2": {"arterial": ("J1_J2", "J3_J2"), "cross": ("N2_J2", "S2_J2")},
    "J3": {"arterial": ("J2_J3", "J4_J3"), "cross": ("N3_J3", "S3_J3")},
    "J4": {"arterial": ("J3_J4", "E5_J4"), "cross": ("N4_J4", "S4_J4")},
}

SIGNAL_DOWNSTREAM_ARTERIAL_EDGES: dict[str, tuple[str, str]] = {
    # (Eastbound exit edge, Westbound exit edge)
    "J1": ("J1_J2", "J1_W0"),
    "J2": ("J2_J3", "J2_J1"),
    "J3": ("J3_J4", "J3_J2"),
    "J4": ("J4_E5", "J4_J3"),
}

MONITORED_EDGES: tuple[str, ...] = tuple(EDGE_TO_DOWNSTREAM_SIGNAL.keys()) + (
    "J4_E5",
    "J1_W0",
)


@dataclass(frozen=True)
class EdgeMetadata:
    """Static geometric metadata for a road segment."""

    edge_id: str
    length_m: float
    num_lanes: int
    speed_limit_mps: float


@dataclass(frozen=True)
class VehicleTelemetry:
    """Instantaneous telemetry collected for a single vehicle."""

    vehicle_id: str
    x: float
    y: float
    speed_mps: float
    acceleration_mps2: float
    lane_id: str
    edge_id: str
    route_edges: tuple[str, ...]
    waiting_time_sec: float
    accumulated_waiting_sec: float
    lane_position_m: float
    distance_to_next_signal_m: float | None
    next_signal_id: str | None
    length_m: float = 4.5
    vehicle_type: str = "car"


@dataclass(frozen=True)
class SegmentMetrics:
    """Calculated macroscopic traffic metrics for a single road segment."""

    sim_time_sec: float
    edge_id: str
    vehicle_count: int
    avg_speed_mps: float
    traffic_density_vpkm: float
    queue_length_veh: int
    queue_length_m: float
    road_occupancy: float
    avg_waiting_time_sec: float
    traffic_flow_vph: float
    downstream_capacity_veh: int
    downstream_free_ratio: float
    estimated_travel_time_sec: float


@dataclass(frozen=True)
class IntersectionMetrics:
    """Aggregated approach & downstream conditions for one signalized intersection."""

    sim_time_sec: float
    signal_id: str
    arterial_vehicle_count: int
    cross_vehicle_count: int
    total_vehicle_count: int
    arterial_queue_veh: int
    cross_queue_veh: int
    total_queue_veh: int
    arterial_avg_speed_mps: float
    cross_avg_speed_mps: float
    arterial_occupancy: float
    cross_occupancy: float
    avg_waiting_time_sec: float
    traffic_density_vpkm: float
    downstream_eb_free_ratio: float
    downstream_wb_free_ratio: float
    downstream_eb_capacity_veh: int
    downstream_wb_capacity_veh: int
    som_cluster_label: str = "Unknown"


@dataclass
class NetworkSnapshot:
    """Complete simulation step snapshot across vehicles, segments, and intersections."""

    sim_time_sec: float
    vehicles: list[VehicleTelemetry] = field(default_factory=list)
    segments: dict[str, SegmentMetrics] = field(default_factory=dict)
    intersections: dict[str, IntersectionMetrics] = field(default_factory=dict)
    total_arrived_step: int = 0
    total_departed_step: int = 0

    @property
    def total_active_vehicles(self) -> int:
        return len(self.vehicles)

    @property
    def network_avg_speed_mps(self) -> float:
        if not self.vehicles:
            return settings.arterial_speed_limit_mps
        return sum(v.speed_mps for v in self.vehicles) / len(self.vehicles)

    @property
    def network_avg_occupancy(self) -> float:
        if not self.segments:
            return 0.0
        return sum(s.road_occupancy for s in self.segments.values()) / len(self.segments)


def extract_edge_metadata(conn: Any) -> dict[str, EdgeMetadata]:
    """Query static edge lengths, lane counts, and speed limits from TraCI."""
    metadata: dict[str, EdgeMetadata] = {}
    for edge_id in MONITORED_EDGES:
        lane_id = f"{edge_id}_0"
        try:
            length_m = float(conn.lane.getLength(lane_id))
            speed_limit = float(conn.lane.getMaxSpeed(lane_id))
            num_lanes = int(conn.edge.getLaneNumber(edge_id))
        except Exception:
            # Fallback to configured geometry if edge not present in custom test net
            is_arterial = "_" in edge_id and not (
                edge_id.startswith("N")
                or edge_id.startswith("S")
                or edge_id.endswith(tuple(f"N{i}" for i in range(1, 5)))
                or edge_id.endswith(tuple(f"S{i}" for i in range(1, 5)))
            )
            length_m = settings.inter_signal_distances_m[0] if is_arterial else settings.cross_street_length_m
            speed_limit = settings.arterial_speed_limit_mps if is_arterial else settings.cross_speed_limit_mps
            num_lanes = settings.arterial_lanes if is_arterial else settings.cross_lanes

        metadata[edge_id] = EdgeMetadata(
            edge_id=edge_id,
            length_m=max(1.0, length_m),
            num_lanes=max(1, num_lanes),
            speed_limit_mps=max(1.0, speed_limit),
        )
    return metadata


def compute_distance_to_next_signal(
    edge_id: str,
    lane_position_m: float,
    route_edges: tuple[str, ...],
    route_index: int,
    edge_meta: dict[str, EdgeMetadata],
) -> tuple[str | None, float | None]:
    """Compute exact remaining distance (m) to the next signalized intersection stop bar."""
    if edge_id in EDGE_TO_DOWNSTREAM_SIGNAL:
        meta = edge_meta.get(edge_id)
        edge_len = meta.length_m if meta else 250.0
        dist = max(0.0, edge_len - lane_position_m)
        return EDGE_TO_DOWNSTREAM_SIGNAL[edge_id], dist

    # If inside an internal junction edge or past a signal, scan ahead on route
    if route_index >= 0 and route_index < len(route_edges):
        for future_edge in route_edges[route_index + 1 :]:
            if future_edge in EDGE_TO_DOWNSTREAM_SIGNAL:
                meta = edge_meta.get(future_edge)
                return EDGE_TO_DOWNSTREAM_SIGNAL[future_edge], meta.length_m if meta else 250.0

    return None, None


def collect_vehicle_telemetry(
    conn: Any,
    edge_meta: dict[str, EdgeMetadata],
) -> list[VehicleTelemetry]:
    """Collect per-vehicle telemetry from active SUMO simulation via TraCI subscriptions."""
    vehicles: list[VehicleTelemetry] = []

    # Subscribe any newly departed vehicles once so SUMO streams all fields in one batch
    if hasattr(conn.simulation, "getDepartedIDList") and hasattr(conn.vehicle, "getAllSubscriptionResults"):
        for vid in conn.simulation.getDepartedIDList():
            try:
                conn.vehicle.subscribe(vid, _VEHICLE_SUBSCRIPTION_VARS)
            except Exception:
                pass
        sub_results = conn.vehicle.getAllSubscriptionResults() or {}
        # Handle vehicles already in simulation before first subscription call
        active_ids = conn.vehicle.getIDList()
        if len(sub_results) < len(active_ids):
            for vid in active_ids:
                if vid not in sub_results:
                    try:
                        conn.vehicle.subscribe(vid, _VEHICLE_SUBSCRIPTION_VARS)
                    except Exception:
                        pass
            sub_results = conn.vehicle.getAllSubscriptionResults() or {}
    else:
        sub_results = {}

    if sub_results:
        for vid, data in sub_results.items():
            try:
                x, y = data[tc.VAR_POSITION]
                speed = max(0.0, float(data[tc.VAR_SPEED]))
                accel = float(data[tc.VAR_ACCELERATION])
                lane_id = str(data[tc.VAR_LANE_ID])
                edge_id = str(data[tc.VAR_ROAD_ID])
                route_edges = tuple(str(e) for e in data[tc.VAR_EDGES])
                route_index = int(data[tc.VAR_ROUTE_INDEX])
                wait_sec = max(0.0, float(data[tc.VAR_WAITING_TIME]))
                acc_wait_sec = max(0.0, float(data[tc.VAR_ACCUMULATED_WAITING_TIME]))
                lane_pos = max(0.0, float(data[tc.VAR_LANEPOSITION]))
                veh_len = max(2.0, float(data[tc.VAR_LENGTH]))
                veh_type = str(data.get(tc.VAR_TYPE, "car"))
            except Exception:
                continue

            next_sig, dist_to_sig = compute_distance_to_next_signal(
                edge_id=edge_id,
                lane_position_m=lane_pos,
                route_edges=route_edges,
                route_index=route_index,
                edge_meta=edge_meta,
            )

            vehicles.append(
                VehicleTelemetry(
                    vehicle_id=str(vid),
                    x=float(x),
                    y=float(y),
                    speed_mps=speed,
                    acceleration_mps2=accel,
                    lane_id=lane_id,
                    edge_id=edge_id,
                    route_edges=route_edges,
                    waiting_time_sec=wait_sec,
                    accumulated_waiting_sec=acc_wait_sec,
                    lane_position_m=lane_pos,
                    distance_to_next_signal_m=dist_to_sig,
                    next_signal_id=next_sig,
                    length_m=veh_len,
                    vehicle_type=veh_type,
                )
            )
        return vehicles

    for vid in conn.vehicle.getIDList():
        try:
            x, y = conn.vehicle.getPosition(vid)
            speed = max(0.0, float(conn.vehicle.getSpeed(vid)))
            accel = float(conn.vehicle.getAcceleration(vid))
            lane_id = str(conn.vehicle.getLaneID(vid))
            edge_id = str(conn.vehicle.getRoadID(vid))
            route_edges = tuple(str(e) for e in conn.vehicle.getRoute(vid))
            route_index = int(conn.vehicle.getRouteIndex(vid))
            wait_sec = max(0.0, float(conn.vehicle.getWaitingTime(vid)))
            acc_wait_sec = max(0.0, float(conn.vehicle.getAccumulatedWaitingTime(vid)))
            lane_pos = max(0.0, float(conn.vehicle.getLanePosition(vid)))
            veh_len = max(2.0, float(conn.vehicle.getLength(vid)))
            veh_type = str(conn.vehicle.getTypeID(vid)) if hasattr(conn.vehicle, "getTypeID") else "car"
        except Exception:
            continue

        next_sig, dist_to_sig = compute_distance_to_next_signal(
            edge_id=edge_id,
            lane_position_m=lane_pos,
            route_edges=route_edges,
            route_index=route_index,
            edge_meta=edge_meta,
        )

        vehicles.append(
            VehicleTelemetry(
                vehicle_id=str(vid),
                x=float(x),
                y=float(y),
                speed_mps=speed,
                acceleration_mps2=accel,
                lane_id=lane_id,
                edge_id=edge_id,
                route_edges=route_edges,
                waiting_time_sec=wait_sec,
                accumulated_waiting_sec=acc_wait_sec,
                lane_position_m=lane_pos,
                distance_to_next_signal_m=dist_to_sig,
                next_signal_id=next_sig,
                length_m=veh_len,
                vehicle_type=veh_type,
            )
        )
    return vehicles


def analyze_segment(
    sim_time_sec: float,
    meta: EdgeMetadata,
    vehicles_on_edge: list[VehicleTelemetry],
    avg_vehicle_footprint_m: float = 7.0,
    halting_speed_threshold_mps: float = 0.5,
) -> SegmentMetrics:
    """Compute macroscopic traffic parameters for a single road segment."""
    count = len(vehicles_on_edge)
    total_lane_length_m = meta.length_m * meta.num_lanes
    max_vehicle_slots = max(1, int(total_lane_length_m // avg_vehicle_footprint_m))

    if count == 0:
        return SegmentMetrics(
            sim_time_sec=sim_time_sec,
            edge_id=meta.edge_id,
            vehicle_count=0,
            avg_speed_mps=meta.speed_limit_mps,
            traffic_density_vpkm=0.0,
            queue_length_veh=0,
            queue_length_m=0.0,
            road_occupancy=0.0,
            avg_waiting_time_sec=0.0,
            traffic_flow_vph=0.0,
            downstream_capacity_veh=max_vehicle_slots,
            downstream_free_ratio=1.0,
            estimated_travel_time_sec=meta.length_m / meta.speed_limit_mps,
        )

    avg_speed = sum(v.speed_mps for v in vehicles_on_edge) / count
    halting = [v for v in vehicles_on_edge if v.speed_mps < halting_speed_threshold_mps]
    queue_veh = len(halting)
    queue_m = sum(v.length_m + 2.0 for v in halting)

    occupied_m = sum(v.length_m + 2.0 for v in vehicles_on_edge)
    occupancy = min(1.0, max(0.0, occupied_m / total_lane_length_m))

    length_km = meta.length_m / 1000.0
    density_vpkm = count / max(0.001, length_km)
    avg_wait = sum(v.waiting_time_sec for v in vehicles_on_edge) / count

    # Macroscopic fundamental relation: Flow (veh/h) = Density (veh/km) * Speed (km/h)
    avg_speed_kmph = avg_speed * 3.6
    flow_vph = density_vpkm * avg_speed_kmph

    remaining_slots = max(0, max_vehicle_slots - count)
    free_ratio = max(0.0, 1.0 - occupancy)

    eff_speed = max(settings.min_effective_speed_mps, avg_speed)
    travel_time = meta.length_m / eff_speed

    return SegmentMetrics(
        sim_time_sec=sim_time_sec,
        edge_id=meta.edge_id,
        vehicle_count=count,
        avg_speed_mps=round(avg_speed, 3),
        traffic_density_vpkm=round(density_vpkm, 3),
        queue_length_veh=queue_veh,
        queue_length_m=round(queue_m, 2),
        road_occupancy=round(occupancy, 4),
        avg_waiting_time_sec=round(avg_wait, 3),
        traffic_flow_vph=round(flow_vph, 2),
        downstream_capacity_veh=remaining_slots,
        downstream_free_ratio=round(free_ratio, 4),
        estimated_travel_time_sec=round(travel_time, 2),
    )


def analyze_network_snapshot(
    sim_time_sec: float,
    vehicles: list[VehicleTelemetry],
    edge_meta: dict[str, EdgeMetadata],
    total_arrived_step: int = 0,
    total_departed_step: int = 0,
) -> NetworkSnapshot:
    """Build segment-level and intersection-level traffic analytics from vehicle telemetry."""
    by_edge: dict[str, list[VehicleTelemetry]] = {edge_id: [] for edge_id in edge_meta}
    for veh in vehicles:
        if veh.edge_id in by_edge:
            by_edge[veh.edge_id].append(veh)

    segments: dict[str, SegmentMetrics] = {
        edge_id: analyze_segment(sim_time_sec, meta, by_edge.get(edge_id, []))
        for edge_id, meta in edge_meta.items()
    }

    intersections: dict[str, IntersectionMetrics] = {}
    for sig_id, approaches in SIGNAL_INCOMING_EDGES.items():
        art_segs = [segments[e] for e in approaches["arterial"] if e in segments]
        crs_segs = [segments[e] for e in approaches["cross"] if e in segments]
        all_segs = art_segs + crs_segs

        art_count = sum(s.vehicle_count for s in art_segs)
        crs_count = sum(s.vehicle_count for s in crs_segs)
        tot_count = art_count + crs_count

        art_queue = sum(s.queue_length_veh for s in art_segs)
        crs_queue = sum(s.queue_length_veh for s in crs_segs)
        tot_queue = art_queue + crs_queue

        art_speed = (
            sum(s.avg_speed_mps * s.vehicle_count for s in art_segs) / art_count
            if art_count > 0
            else settings.arterial_speed_limit_mps
        )
        crs_speed = (
            sum(s.avg_speed_mps * s.vehicle_count for s in crs_segs) / crs_count
            if crs_count > 0
            else settings.cross_speed_limit_mps
        )

        art_occ = sum(s.road_occupancy for s in art_segs) / max(1, len(art_segs))
        crs_occ = sum(s.road_occupancy for s in crs_segs) / max(1, len(crs_segs))

        avg_wait = (
            sum(s.avg_waiting_time_sec * s.vehicle_count for s in all_segs) / tot_count
            if tot_count > 0
            else 0.0
        )
        avg_density = sum(s.traffic_density_vpkm for s in all_segs) / max(1, len(all_segs))

        eb_exit, wb_exit = SIGNAL_DOWNSTREAM_ARTERIAL_EDGES[sig_id]
        eb_seg = segments.get(eb_exit)
        wb_seg = segments.get(wb_exit)

        intersections[sig_id] = IntersectionMetrics(
            sim_time_sec=sim_time_sec,
            signal_id=sig_id,
            arterial_vehicle_count=art_count,
            cross_vehicle_count=crs_count,
            total_vehicle_count=tot_count,
            arterial_queue_veh=art_queue,
            cross_queue_veh=crs_queue,
            total_queue_veh=tot_queue,
            arterial_avg_speed_mps=round(art_speed, 3),
            cross_avg_speed_mps=round(crs_speed, 3),
            arterial_occupancy=round(art_occ, 4),
            cross_occupancy=round(crs_occ, 4),
            avg_waiting_time_sec=round(avg_wait, 3),
            traffic_density_vpkm=round(avg_density, 3),
            downstream_eb_free_ratio=eb_seg.downstream_free_ratio if eb_seg else 1.0,
            downstream_wb_free_ratio=wb_seg.downstream_free_ratio if wb_seg else 1.0,
            downstream_eb_capacity_veh=eb_seg.downstream_capacity_veh if eb_seg else 50,
            downstream_wb_capacity_veh=wb_seg.downstream_capacity_veh if wb_seg else 50,
        )

    return NetworkSnapshot(
        sim_time_sec=sim_time_sec,
        vehicles=vehicles,
        segments=segments,
        intersections=intersections,
        total_arrived_step=total_arrived_step,
        total_departed_step=total_departed_step,
    )


def collect_and_analyze_step(
    conn: Any,
    sim_time_sec: float,
    edge_meta: dict[str, EdgeMetadata],
) -> NetworkSnapshot:
    """Collect TraCI data and compute full traffic analysis for the current step."""
    vehicles = collect_vehicle_telemetry(conn, edge_meta)
    arrived = int(conn.simulation.getArrivedNumber())
    departed = int(conn.simulation.getDepartedNumber())
    return analyze_network_snapshot(
        sim_time_sec=sim_time_sec,
        vehicles=vehicles,
        edge_meta=edge_meta,
        total_arrived_step=arrived,
        total_departed_step=departed,
    )
