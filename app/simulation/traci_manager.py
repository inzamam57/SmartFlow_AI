"""TraCI lifecycle manager for safe SUMO and SUMO-GUI connections."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import traci

from app.utils.config import resolve_sumo_binary, resolve_sumo_home, settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class TraCIManager:
    """Manages starting, stepping, and cleanly closing a TraCI SUMO session."""

    def __init__(
        self,
        sumocfg_path: Path,
        use_gui: bool = False,
        seed: int | None = None,
        step_length: float | None = None,
        label: str = "default",
    ) -> None:
        self.sumocfg_path = Path(sumocfg_path)
        self.use_gui = use_gui
        self.seed = seed if seed is not None else settings.default_seed
        self.step_length = step_length or settings.sumo_step_length
        self.label = label
        self._conn: traci.Connection | None = None

    @property
    def conn(self) -> traci.Connection:
        if self._conn is None:
            raise RuntimeError("TraCI connection is not active.")
        return self._conn

    def start(self) -> traci.Connection:
        """Start SUMO / SUMO-GUI and return the active TraCI connection."""
        if not self.sumocfg_path.exists():
            raise FileNotFoundError(f"SUMO config not found: {self.sumocfg_path}")

        sumo_home = resolve_sumo_home(settings.sumo_home)
        binary_name = "sumo-gui" if self.use_gui else "sumo"
        binary_path = resolve_sumo_binary(binary_name, sumo_home)

        cmd = [
            binary_path,
            "-c",
            str(self.sumocfg_path),
            "--step-length",
            f"{self.step_length:.2f}",
            "--seed",
            str(self.seed),
            "--no-warnings",
            "true",
            "--no-step-log",
            "true",
        ]
        if self.use_gui:
            cmd.extend(["--start", "--quit-on-end"])

        logger.info("Starting TraCI (%s) with label='%s'", binary_name, self.label)
        traci.start(cmd, label=self.label)
        self._conn = traci.getConnection(self.label)
        return self._conn

    def step(self) -> float:
        """Advance simulation by one step and return current simulation time (seconds)."""
        self.conn.simulationStep()
        return float(self.conn.simulation.getTime())

    def close(self) -> None:
        """Close the TraCI connection safely."""
        if self._conn is not None:
            try:
                self._conn.close(wait=False)
            except Exception as exc:
                logger.warning("Error closing TraCI connection '%s': %s", self.label, exc)
            finally:
                self._conn = None

    @contextmanager
    def session(self) -> Iterator[traci.Connection]:
        """Context manager guaranteeing clean TraCI teardown."""
        conn = self.start()
        try:
            yield conn
        finally:
            self.close()
