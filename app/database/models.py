"""SQLAlchemy ORM models for simulation telemetry, signal decisions, and evaluations."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base ORM declarative class."""


class SimulationRunRecord(Base):
    """Summary metadata and KPIs for a simulation execution."""

    __tablename__ = "simulation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    mode: Mapped[str] = mapped_column(String(32), index=True)
    scenario: Mapped[str] = mapped_column(String(32), index=True)
    seed: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), default="running")
    started_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    duration_sec: Mapped[int] = mapped_column(Integer, default=900)
    completed_vehicles: Mapped[int] = mapped_column(Integer, default=0)
    avg_waiting_time_sec: Mapped[float] = mapped_column(Float, default=0.0)
    avg_travel_time_sec: Mapped[float] = mapped_column(Float, default=0.0)
    max_queue_length_veh: Mapped[int] = mapped_column(Integer, default=0)
    avg_vehicle_speed_mps: Mapped[float] = mapped_column(Float, default=0.0)
    throughput_vph: Mapped[float] = mapped_column(Float, default=0.0)


class IntersectionTelemetryRecord(Base):
    """Per-step intersection traffic telemetry persisted to SQLite."""

    __tablename__ = "intersection_telemetry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(Integer, index=True)
    sim_time_sec: Mapped[float] = mapped_column(Float, index=True)
    signal_id: Mapped[str] = mapped_column(String(16), index=True)
    arterial_count: Mapped[int] = mapped_column(Integer)
    cross_count: Mapped[int] = mapped_column(Integer)
    total_count: Mapped[int] = mapped_column(Integer)
    queue_length_veh: Mapped[int] = mapped_column(Integer)
    avg_speed_mps: Mapped[float] = mapped_column(Float)
    traffic_density_vpkm: Mapped[float] = mapped_column(Float)
    road_occupancy: Mapped[float] = mapped_column(Float)
    avg_waiting_time_sec: Mapped[float] = mapped_column(Float)
    downstream_eb_free_ratio: Mapped[float] = mapped_column(Float)
    downstream_wb_free_ratio: Mapped[float] = mapped_column(Float)
    som_regime: Mapped[str] = mapped_column(String(32))
    phase_name: Mapped[str] = mapped_column(String(32))
    remaining_green_sec: Mapped[float] = mapped_column(Float)


class SignalDecisionLogRecord(Base):
    """Explainable AI signal decision log record."""

    __tablename__ = "signal_decision_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(Integer, index=True)
    sim_time_sec: Mapped[float] = mapped_column(Float, index=True)
    signal_id: Mapped[str] = mapped_column(String(16), index=True)
    current_phase: Mapped[str] = mapped_column(String(32))
    applied_phase: Mapped[str] = mapped_column(String(32))
    action: Mapped[str] = mapped_column(String(32))
    switched: Mapped[bool] = mapped_column(Boolean, default=False)
    target_green_sec: Mapped[float] = mapped_column(Float)
    predicted_arrival_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    downstream_free_ratio: Mapped[float] = mapped_column(Float)
    som_regime: Mapped[str] = mapped_column(String(32))
    reason: Mapped[str] = mapped_column(Text)


class PerformanceComparisonRecord(Base):
    """Paired Baseline vs AI evaluation comparison summary."""

    __tablename__ = "performance_comparisons"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scenario: Mapped[str] = mapped_column(String(32), index=True)
    seed: Mapped[int] = mapped_column(Integer)
    duration_sec: Mapped[int] = mapped_column(Integer)
    baseline_wait_sec: Mapped[float] = mapped_column(Float)
    ai_wait_sec: Mapped[float] = mapped_column(Float)
    wait_improvement_pct: Mapped[float] = mapped_column(Float)
    baseline_travel_sec: Mapped[float] = mapped_column(Float)
    ai_travel_sec: Mapped[float] = mapped_column(Float)
    travel_improvement_pct: Mapped[float] = mapped_column(Float)
    baseline_max_queue: Mapped[int] = mapped_column(Integer)
    ai_max_queue: Mapped[int] = mapped_column(Integer)
    queue_improvement_pct: Mapped[float] = mapped_column(Float)
    baseline_speed_mps: Mapped[float] = mapped_column(Float)
    ai_speed_mps: Mapped[float] = mapped_column(Float)
    speed_increase_pct: Mapped[float] = mapped_column(Float)
    baseline_completed: Mapped[int] = mapped_column(Integer)
    ai_completed: Mapped[int] = mapped_column(Integer)
    baseline_throughput_vph: Mapped[float] = mapped_column(Float)
    ai_throughput_vph: Mapped[float] = mapped_column(Float)
    throughput_increase_pct: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
