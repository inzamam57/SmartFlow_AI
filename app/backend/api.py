"""FastAPI REST endpoints for live traffic monitoring, AI predictions, and simulation control."""

from __future__ import annotations

from collections import Counter

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.backend.schemas import (
    DecisionLogItem,
    HealthResponse,
    IntersectionDetail,
    PerformanceComparisonItem,
    PlatoonPredictionItem,
    ScenarioCatalogItem,
    SegmentDensityItem,
    SignalStatusItem,
    SimulationStartRequest,
    SimulationStatusResponse,
    SOMStatusResponse,
    TrafficOverviewResponse,
    VehicleItem,
)
from app.backend.services import service
from app.database.db import get_db_session
from app.simulation.traffic_generator import SCENARIO_PROFILES

app = FastAPI(
    title="AI_Traffic Synchronization API",
    description="REST API for predictive Green-Wave traffic signal synchronization, SOM clustering, and evaluation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    db_ok = True
    try:
        with get_db_session() as db:
            db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    return HealthResponse(
        status="ok",
        som_loaded=bool(service.som_model and service.som_model.is_trained),
        simulation_running=service.running,
        database_connected=db_ok,
    )


@app.get("/api/scenarios", response_model=list[ScenarioCatalogItem], tags=["Simulation"])
def get_scenarios() -> list[ScenarioCatalogItem]:
    return [
        ScenarioCatalogItem(
            name=p.name,
            title=p.title,
            description=p.description,
            total_vehicles=p.total_vehicles,
            pedestrian_count=p.pedestrian_count,
            vtype_weights=p.vtype_weights,
        )
        for p in SCENARIO_PROFILES.values()
    ]


@app.post("/api/simulation/start", response_model=SimulationStatusResponse, tags=["Simulation"])
def start_simulation(req: SimulationStartRequest) -> SimulationStatusResponse:
    try:
        service.start_simulation(
            mode=req.mode,
            scenario=req.scenario,
            duration_sec=req.duration_sec,
            seed=req.seed,
            use_gui=req.use_gui,
            step_delay_sec=req.step_delay_sec,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return get_simulation_status()


@app.post("/api/simulation/stop", response_model=SimulationStatusResponse, tags=["Simulation"])
def stop_simulation() -> SimulationStatusResponse:
    service.stop_simulation()
    return get_simulation_status()


@app.get("/api/simulation/status", response_model=SimulationStatusResponse, tags=["Simulation"])
def get_simulation_status() -> SimulationStatusResponse:
    with service._lock:
        snap = service.latest_snapshot
        pct = min(100.0, round((service.sim_time_sec / max(1, service.duration_sec)) * 100.0, 1))
        return SimulationStatusResponse(
            running=service.running,
            run_id=service.run_id,
            mode=service.mode,
            scenario=service.scenario,
            sim_time_sec=service.sim_time_sec,
            duration_sec=service.duration_sec,
            progress_pct=pct,
            completed_vehicles=service.completed_vehicles,
            active_vehicles=snap.total_active_vehicles if snap else 0,
            last_error=service.last_error,
        )


@app.get("/api/traffic/overview", response_model=TrafficOverviewResponse, tags=["Traffic"])
def get_traffic_overview() -> TrafficOverviewResponse:
    with service._lock:
        snap = service.latest_snapshot
        if snap is None:
            return TrafficOverviewResponse(
                sim_time_sec=0.0,
                total_vehicles=0,
                active_intersections=4,
                avg_vehicle_speed_mps=0.0,
                avg_traffic_density_vpkm=0.0,
                avg_road_occupancy=0.0,
                total_completed_vehicles=service.completed_vehicles,
                system_status="Running" if service.running else "Idle",
                dominant_regime="Low Traffic",
            )

        densities = [s.traffic_density_vpkm for s in snap.segments.values()]
        regimes = [r for r in service.latest_regimes.values() if r != "Unknown"]
        dominant = Counter(regimes).most_common(1)[0][0] if regimes else "Low Traffic"
        return TrafficOverviewResponse(
            sim_time_sec=snap.sim_time_sec,
            total_vehicles=snap.total_active_vehicles,
            active_intersections=len(snap.intersections),
            avg_vehicle_speed_mps=round(snap.network_avg_speed_mps, 2),
            avg_traffic_density_vpkm=round(sum(densities) / max(1, len(densities)), 2),
            avg_road_occupancy=round(snap.network_avg_occupancy, 4),
            total_completed_vehicles=service.completed_vehicles,
            system_status="Active (" + service.mode.upper() + ")" if service.running else "Completed",
            dominant_regime=dominant,
        )


@app.get("/api/traffic/intersections", response_model=list[IntersectionDetail], tags=["Traffic"])
def get_intersections() -> list[IntersectionDetail]:
    with service._lock:
        snap = service.latest_snapshot
        if snap is None:
            return []
        return [
            IntersectionDetail(
                signal_id=m.signal_id,
                arterial_vehicle_count=m.arterial_vehicle_count,
                cross_vehicle_count=m.cross_vehicle_count,
                total_vehicle_count=m.total_vehicle_count,
                arterial_queue_veh=m.arterial_queue_veh,
                cross_queue_veh=m.cross_queue_veh,
                total_queue_veh=m.total_queue_veh,
                arterial_avg_speed_mps=m.arterial_avg_speed_mps,
                cross_avg_speed_mps=m.cross_avg_speed_mps,
                arterial_occupancy=m.arterial_occupancy,
                cross_occupancy=m.cross_occupancy,
                avg_waiting_time_sec=m.avg_waiting_time_sec,
                traffic_density_vpkm=m.traffic_density_vpkm,
                downstream_eb_free_ratio=m.downstream_eb_free_ratio,
                downstream_wb_free_ratio=m.downstream_wb_free_ratio,
                downstream_eb_capacity_veh=m.downstream_eb_capacity_veh,
                downstream_wb_capacity_veh=m.downstream_wb_capacity_veh,
                som_regime=service.latest_regimes.get(m.signal_id, "Unknown"),
            )
            for m in snap.intersections.values()
        ]


@app.get("/api/traffic/density", response_model=list[SegmentDensityItem], tags=["Traffic"])
def get_traffic_density() -> list[SegmentDensityItem]:
    with service._lock:
        snap = service.latest_snapshot
        if snap is None:
            return []
        return [
            SegmentDensityItem(
                edge_id=s.edge_id,
                vehicle_count=s.vehicle_count,
                avg_speed_mps=s.avg_speed_mps,
                traffic_density_vpkm=s.traffic_density_vpkm,
                queue_length_veh=s.queue_length_veh,
                road_occupancy=s.road_occupancy,
                traffic_flow_vph=s.traffic_flow_vph,
                downstream_capacity_veh=s.downstream_capacity_veh,
                downstream_free_ratio=s.downstream_free_ratio,
            )
            for s in snap.segments.values()
        ]


@app.get("/api/vehicles", response_model=list[VehicleItem], tags=["Traffic"])
def get_vehicles(limit: int = Query(default=250, ge=1, le=1000)) -> list[VehicleItem]:
    with service._lock:
        snap = service.latest_snapshot
        if snap is None:
            return []
        return [
            VehicleItem(
                vehicle_id=v.vehicle_id,
                vehicle_type=v.vehicle_type,
                x=round(v.x, 1),
                y=round(v.y, 1),
                edge_id=v.edge_id,
                lane_id=v.lane_id,
                speed_mps=round(v.speed_mps, 2),
                acceleration_mps2=round(v.acceleration_mps2, 2),
                waiting_time_sec=round(v.waiting_time_sec, 1),
                next_signal_id=v.next_signal_id,
                distance_to_next_signal_m=round(v.distance_to_next_signal_m, 1)
                if v.distance_to_next_signal_m is not None
                else None,
            )
            for v in snap.vehicles[:limit]
        ]


@app.get("/api/signals/status", response_model=list[SignalStatusItem], tags=["Signals"])
def get_signals_status() -> list[SignalStatusItem]:
    with service._lock:
        pm = service.phase_manager
        items: list[SignalStatusItem] = []
        for sig_id in ("J1", "J2", "J3", "J4"):
            st = pm.states[sig_id]
            next_phase = "CROSS_GREEN" if st.phase_index in (0, 1, 2, 3) else "MAIN_GREEN"
            items.append(
                SignalStatusItem(
                    signal_id=sig_id,
                    phase_index=st.phase_index,
                    phase_name=st.phase_name,
                    state_string=st.state_string,
                    elapsed_in_phase_sec=round(st.elapsed_in_phase_sec, 1),
                    target_green_sec=round(st.target_green_sec, 1),
                    remaining_green_sec=st.remaining_green_sec,
                    is_transitioning=st.is_transitioning,
                    next_predicted_transition=next_phase,
                )
            )
        return items


@app.get("/api/predictions/arrival", response_model=list[PlatoonPredictionItem], tags=["Predictions"])
def get_arrival_predictions() -> list[PlatoonPredictionItem]:
    with service._lock:
        results: list[PlatoonPredictionItem] = []
        for sig_id in ("J1", "J2", "J3", "J4"):
            for p in service.latest_platoons.get(sig_id, []):
                results.append(
                    PlatoonPredictionItem(
                        target_signal_id=p.target_signal_id,
                        approach_edge_id=p.approach_edge_id,
                        direction=p.direction,
                        group_size=p.group_size,
                        first_vehicle_arrival_sec=p.first_vehicle_arrival_sec,
                        avg_group_arrival_sec=p.avg_group_arrival_sec,
                        last_vehicle_arrival_sec=p.last_vehicle_arrival_sec,
                        avg_distance_m=p.avg_distance_m,
                        avg_speed_mps=p.avg_speed_mps,
                        predicted_approach_density_vpkm=p.predicted_approach_density_vpkm,
                        downstream_edge_id=p.downstream_edge_id,
                        downstream_free_ratio=p.downstream_free_ratio,
                        downstream_capacity_veh=p.downstream_capacity_veh,
                        congestion_warning=p.congestion_warning,
                    )
                )
        return results


@app.get("/api/optimization/decisions", response_model=list[DecisionLogItem], tags=["Optimization"])
def get_optimization_decisions(limit: int = Query(default=50, ge=1, le=250)) -> list[DecisionLogItem]:
    rows = service.get_recent_decision_logs(limit=limit)
    return [DecisionLogItem(**row) for row in rows]


@app.get("/api/som/status", response_model=SOMStatusResponse, tags=["Machine Learning"])
def get_som_status() -> SOMStatusResponse:
    som = service.som_model or service.reload_som()
    if som is None or not som.is_trained or som.evaluation is None:
        return SOMStatusResponse(
            trained=False,
            sample_count=0,
            grid_rows=0,
            grid_cols=0,
            quantization_error=0.0,
            topographic_error=0.0,
            silhouette_score=0.0,
            regime_counts={},
            regime_centroids={},
            u_matrix=[],
            regime_grid=[],
        )
    ev = som.evaluation
    return SOMStatusResponse(
        trained=True,
        sample_count=ev.sample_count,
        grid_rows=ev.grid_rows,
        grid_cols=ev.grid_cols,
        quantization_error=ev.quantization_error,
        topographic_error=ev.topographic_error,
        silhouette_score=ev.silhouette_score,
        regime_counts=ev.regime_counts,
        regime_centroids=ev.regime_centroids,
        u_matrix=som.get_u_matrix(),
        regime_grid=som.get_regime_grid(),
    )


@app.get("/api/analytics/performance", response_model=list[PerformanceComparisonItem], tags=["Analytics"])
def get_performance_analytics() -> list[PerformanceComparisonItem]:
    rows = service.get_performance_comparisons()
    return [
        PerformanceComparisonItem(
            scenario=r.scenario,
            seed=r.seed,
            duration_sec=r.duration_sec,
            baseline_wait_sec=r.baseline_wait_sec,
            ai_wait_sec=r.ai_wait_sec,
            wait_improvement_pct=r.wait_improvement_pct,
            baseline_travel_sec=r.baseline_travel_sec,
            ai_travel_sec=r.ai_travel_sec,
            travel_improvement_pct=r.travel_improvement_pct,
            baseline_max_queue=r.baseline_max_queue,
            ai_max_queue=r.ai_max_queue,
            queue_improvement_pct=r.queue_improvement_pct,
            baseline_speed_mps=r.baseline_speed_mps,
            ai_speed_mps=r.ai_speed_mps,
            speed_increase_pct=r.speed_increase_pct,
            baseline_completed=r.baseline_completed,
            ai_completed=r.ai_completed,
            baseline_throughput_vph=r.baseline_throughput_vph,
            ai_throughput_vph=r.ai_throughput_vph,
            throughput_increase_pct=r.throughput_increase_pct,
        )
        for r in rows
    ]
