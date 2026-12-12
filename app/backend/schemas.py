"""Pydantic response and request schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    som_loaded: bool
    simulation_running: bool
    database_connected: bool


class SimulationStartRequest(BaseModel):
    mode: Literal["ai", "baseline"] = "ai"
    scenario: Literal[
        "low",
        "medium",
        "high",
        "peak",
        "uneven",
        "office_rush",
        "school_zone",
        "freight_corridor",
        "event_egress",
    ] = "office_rush"
    duration_sec: int = Field(default=300, ge=30, le=3600)
    seed: int = Field(default=42, ge=0, le=999999)
    use_gui: bool = False
    step_delay_sec: float = Field(default=0.1, ge=0.0, le=2.0)


class ScenarioCatalogItem(BaseModel):
    name: str
    title: str
    description: str
    total_vehicles: int
    pedestrian_count: int
    vtype_weights: dict[str, float]


class SimulationStatusResponse(BaseModel):
    running: bool
    run_id: int | None
    mode: str
    scenario: str
    sim_time_sec: float
    duration_sec: int
    progress_pct: float
    completed_vehicles: int
    active_vehicles: int
    last_error: str | None = None


class TrafficOverviewResponse(BaseModel):
    sim_time_sec: float
    total_vehicles: int
    active_intersections: int
    avg_vehicle_speed_mps: float
    avg_traffic_density_vpkm: float
    avg_road_occupancy: float
    total_completed_vehicles: int
    system_status: str
    dominant_regime: str


class IntersectionDetail(BaseModel):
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
    som_regime: str


class SegmentDensityItem(BaseModel):
    edge_id: str
    vehicle_count: int
    avg_speed_mps: float
    traffic_density_vpkm: float
    queue_length_veh: int
    road_occupancy: float
    traffic_flow_vph: float
    downstream_capacity_veh: int
    downstream_free_ratio: float


class VehicleItem(BaseModel):
    vehicle_id: str
    vehicle_type: str
    x: float
    y: float
    edge_id: str
    lane_id: str
    speed_mps: float
    acceleration_mps2: float
    waiting_time_sec: float
    next_signal_id: str | None
    distance_to_next_signal_m: float | None


class SignalStatusItem(BaseModel):
    signal_id: str
    phase_index: int
    phase_name: str
    state_string: str
    elapsed_in_phase_sec: float
    target_green_sec: float
    remaining_green_sec: float
    is_transitioning: bool
    next_predicted_transition: str


class PlatoonPredictionItem(BaseModel):
    target_signal_id: str
    approach_edge_id: str
    direction: str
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


class DecisionLogItem(BaseModel):
    sim_time_sec: float
    signal_id: str
    current_phase: str
    applied_phase: str
    action: str
    switched: bool
    target_green_sec: float
    predicted_arrival_sec: float | None
    downstream_free_ratio: float
    som_regime: str
    reason: str


class SOMStatusResponse(BaseModel):
    trained: bool
    sample_count: int
    grid_rows: int
    grid_cols: int
    quantization_error: float
    topographic_error: float
    silhouette_score: float
    regime_counts: dict[str, int]
    regime_centroids: dict[str, dict[str, float]]
    u_matrix: list[list[float]]
    regime_grid: list[list[str]]


class PerformanceComparisonItem(BaseModel):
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
