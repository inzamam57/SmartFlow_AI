"""Configuration management for AI_Traffic."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_sumo_home(configured_home: str = "") -> Path:
    """Resolve and export SUMO_HOME from environment or installed eclipse-sumo package."""
    if configured_home:
        candidate = Path(configured_home)
        if candidate.exists():
            os.environ["SUMO_HOME"] = str(candidate)
            return candidate

    env_home = os.environ.get("SUMO_HOME", "").strip()
    if env_home and Path(env_home).exists():
        return Path(env_home)

    try:
        import sumo  # type: ignore[import-untyped]

        pkg_home = Path(sumo.SUMO_HOME)
        if pkg_home.exists():
            os.environ["SUMO_HOME"] = str(pkg_home)
            tools_dir = pkg_home / "tools"
            if tools_dir.exists() and str(tools_dir) not in sys.path:
                sys.path.append(str(tools_dir))
            return pkg_home
    except ImportError:
        pass

    raise RuntimeError(
        "SUMO_HOME could not be resolved. Install eclipse-sumo or set SUMO_HOME."
    )


def resolve_sumo_binary(name: str, sumo_home: Path | None = None) -> str:
    """Locate a SUMO executable (sumo, sumo-gui, netconvert) on Windows or POSIX."""
    exe_name = f"{name}.exe" if os.name == "nt" and not name.endswith(".exe") else name

    # 1. Check active Python environment Scripts directory first
    venv_bin = Path(sys.executable).resolve().parent / exe_name
    if venv_bin.exists():
        return str(venv_bin)

    # 2. Check SUMO_HOME/bin
    home = sumo_home or resolve_sumo_home()
    home_bin = home / "bin" / exe_name
    if home_bin.exists():
        return str(home_bin)

    # 3. Fallback to PATH / sumolib
    which_bin = shutil.which(name) or shutil.which(exe_name)
    if which_bin:
        return which_bin

    try:
        import sumolib  # type: ignore[import-untyped]

        return str(sumolib.checkBinary(name))
    except Exception as exc:
        raise FileNotFoundError(f"Could not locate SUMO binary '{name}'.") from exc


class Settings(BaseSettings):
    """Centralized, environment-configurable settings for AI_Traffic."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"

    # SUMO & Simulation
    sumo_home: str = ""
    sumo_use_gui: bool = False
    sumo_step_length: float = Field(default=1.0, ge=0.1, le=5.0)
    default_scenario: Literal[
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
    default_seed: int = 42
    simulation_duration_sec: int = Field(default=900, ge=60, le=7200)

    # Four-intersection arterial geometry (meters)
    west_entry_length_m: float = 250.0
    inter_signal_distances_m: tuple[float, float, float] = (300.0, 380.0, 280.0)
    east_exit_length_m: float = 250.0
    cross_street_length_m: float = 200.0
    arterial_speed_limit_mps: float = 13.89  # 50 km/h
    cross_speed_limit_mps: float = 11.11     # 40 km/h
    arterial_lanes: int = 2
    cross_lanes: int = 1

    # Signal Timing Safety Bounds (seconds)
    min_green_sec: int = 10
    max_green_sec: int = 55
    yellow_sec: int = 3
    all_red_sec: int = 2
    pedestrian_green_sec: int = 8
    fixed_main_green_sec: int = 30
    fixed_cross_green_sec: int = 20

    # Downstream Spillback & Prediction Tuning
    downstream_capacity_block_threshold: float = 0.80
    downstream_capacity_caution_threshold: float = 0.65
    min_effective_speed_mps: float = 2.0
    saturation_headway_sec: float = 2.0

    # Backend & Database
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'traffic.db').as_posix()}"

    # Optional Computer Vision
    yolo_model_path: str = "yolov8n.pt"
    cv_confidence_threshold: float = 0.35

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def sumo_dir(self) -> Path:
        return PROJECT_ROOT / "sumo"

    @property
    def network_dir(self) -> Path:
        return self.sumo_dir / "network"

    @property
    def routes_dir(self) -> Path:
        return self.sumo_dir / "routes"

    @property
    def config_dir(self) -> Path:
        return self.sumo_dir / "configuration"

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def generated_data_dir(self) -> Path:
        return self.data_dir / "generated"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def logs_dir(self) -> Path:
        return PROJECT_ROOT / "logs"

    def ensure_directories(self) -> None:
        """Create required runtime directories if missing."""
        for directory in (
            self.network_dir,
            self.routes_dir,
            self.config_dir,
            self.generated_data_dir,
            self.models_dir,
            self.reports_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
