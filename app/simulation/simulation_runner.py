"""Simulation runner orchestrating SUMO steps, telemetry collection, and signal control."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.algorithms.traffic_analysis import (
    EdgeMetadata,
    NetworkSnapshot,
    collect_and_analyze_step,
    extract_edge_metadata,
)
from app.simulation.network import build_corridor_network
from app.simulation.traci_manager import TraCIManager
from app.simulation.traffic_generator import (
    ScenarioName,
    generate_routes_xml,
    generate_sumocfg,
)
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

StepCallback = Callable[[object, NetworkSnapshot, EdgeMetadata | dict[str, EdgeMetadata]], None]


@dataclass
class TripSummaryStats:
    """Exact vehicle trip statistics parsed from SUMO tripinfo XML output."""

    completed_vehicles: int
    avg_waiting_time_sec: float
    avg_travel_time_sec: float
    avg_time_loss_sec: float
    total_waiting_time_sec: float


@dataclass
class SimulationRunResult:
    """Aggregated outcome of a completed SUMO simulation run."""

    mode: str
    scenario: ScenarioName
    seed: int
    duration_sec: int
    trip_stats: TripSummaryStats
    max_queue_length_veh: int
    avg_vehicle_speed_mps: float
    throughput_vph: float
    snapshots: list[NetworkSnapshot] = field(default_factory=list)
    decision_logs: list[dict] = field(default_factory=list)
    tripinfo_path: Path | None = None


def parse_tripinfo_xml(tripinfo_path: Path) -> TripSummaryStats:
    """Parse SUMO tripinfo output XML into exact waiting and travel time statistics."""
    if not tripinfo_path.exists():
        raise FileNotFoundError(f"Tripinfo file not found: {tripinfo_path}")

    tree = ET.parse(tripinfo_path)
    root = tree.getroot()
    trips = root.findall("tripinfo")
    if not trips:
        return TripSummaryStats(0, 0.0, 0.0, 0.0, 0.0)

    waits = [float(t.attrib.get("waitingTime", 0.0)) for t in trips]
    durations = [float(t.attrib.get("duration", 0.0)) for t in trips]
    losses = [float(t.attrib.get("timeLoss", 0.0)) for t in trips]

    n = len(trips)
    return TripSummaryStats(
        completed_vehicles=n,
        avg_waiting_time_sec=round(sum(waits) / n, 3),
        avg_travel_time_sec=round(sum(durations) / n, 3),
        avg_time_loss_sec=round(sum(losses) / n, 3),
        total_waiting_time_sec=round(sum(waits), 3),
    )


def run_simulation(
    scenario: ScenarioName = "medium",
    duration_sec: int | None = None,
    seed: int | None = None,
    use_gui: bool = False,
    mode: str = "baseline",
    step_controller: Callable[[object, NetworkSnapshot, dict[str, EdgeMetadata]], list[dict] | None] | None = None,
    on_start: Callable[[object, dict[str, EdgeMetadata]], None] | None = None,
    keep_snapshots: bool = True,
    label: str | None = None,
) -> SimulationRunResult:
    """Execute a complete SUMO simulation and return measured metrics."""
    settings.ensure_directories()
    sim_duration = duration_sec or settings.simulation_duration_sec
    sim_seed = seed if seed is not None else settings.default_seed

    net_file = settings.network_dir / "corridor.net.xml"
    if not net_file.exists():
        net_file = build_corridor_network()

    route_file = generate_routes_xml(
        scenario=scenario,
        duration_sec=sim_duration,
        seed=sim_seed,
    )
    tripinfo_file = settings.config_dir / f"tripinfo_{mode}_{scenario}_seed{sim_seed}.xml"
    sumocfg_file = generate_sumocfg(
        net_file=net_file,
        route_file=route_file,
        duration_sec=sim_duration,
        output_path=settings.config_dir / f"run_{mode}_{scenario}_seed{sim_seed}.sumocfg",
        tripinfo_file=tripinfo_file,
    )

    run_label = label or f"{mode}_{scenario}_{sim_seed}"
    mgr = TraCIManager(
        sumocfg_path=sumocfg_file,
        use_gui=use_gui,
        seed=sim_seed,
        label=run_label,
    )

    snapshots: list[NetworkSnapshot] = []
    decision_logs: list[dict] = []
    max_queue_veh = 0
    speed_samples: list[float] = []

    num_steps = int(sim_duration / settings.sumo_step_length)

    with mgr.session() as conn:
        edge_meta = extract_edge_metadata(conn)
        if on_start is not None:
            on_start(conn, edge_meta)

        for _ in range(num_steps):
            sim_time = mgr.step()
            snapshot = collect_and_analyze_step(conn, sim_time, edge_meta)

            step_queue = sum(s.queue_length_veh for s in snapshot.segments.values())
            if step_queue > max_queue_veh:
                max_queue_veh = step_queue

            if snapshot.vehicles:
                speed_samples.append(snapshot.network_avg_speed_mps)

            if step_controller is not None:
                logs = step_controller(conn, snapshot, edge_meta)
                if logs:
                    decision_logs.extend(logs)

            if keep_snapshots:
                snapshots.append(snapshot)

    trip_stats = parse_tripinfo_xml(tripinfo_file)
    avg_speed = round(sum(speed_samples) / len(speed_samples), 3) if speed_samples else 0.0
    throughput_vph = round(trip_stats.completed_vehicles * (3600.0 / max(1, sim_duration)), 2)

    logger.info(
        "Completed %s (%s, seed=%d): arrived=%d, avg_wait=%.2fs, avg_travel=%.2fs, max_q=%d, throughput=%.1f vph",
        mode,
        scenario,
        sim_seed,
        trip_stats.completed_vehicles,
        trip_stats.avg_waiting_time_sec,
        trip_stats.avg_travel_time_sec,
        max_queue_veh,
        throughput_vph,
    )

    return SimulationRunResult(
        mode=mode,
        scenario=scenario,
        seed=sim_seed,
        duration_sec=sim_duration,
        trip_stats=trip_stats,
        max_queue_length_veh=max_queue_veh,
        avg_vehicle_speed_mps=avg_speed,
        throughput_vph=throughput_vph,
        snapshots=snapshots,
        decision_logs=decision_logs,
        tripinfo_path=tripinfo_file,
    )
