"""Self-Organizing Map (MiniSom) traffic pattern clustering (Module 4)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from app.algorithms.traffic_analysis import SegmentMetrics
from app.simulation.simulation_runner import run_simulation
from app.simulation.traffic_generator import ScenarioName
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

SOM_FEATURE_COLUMNS: tuple[str, ...] = (
    "vehicle_count",
    "avg_speed",
    "queue_length",
    "road_occupancy",
    "waiting_time",
)

TRAFFIC_REGIME_LABELS: tuple[str, ...] = (
    "Low Traffic",
    "Medium Traffic",
    "High Traffic",
    "Severe Congestion",
)


@dataclass(frozen=True)
class SOMPrediction:
    """Cluster assignment and BMU coordinates for a traffic state sample."""

    bmu_x: int
    bmu_y: int
    cluster_id: int
    regime_label: str
    quantization_distance: float


@dataclass
class SOMEvaluationMetrics:
    """Training and clustering quality metrics for the trained SOM."""

    sample_count: int
    grid_rows: int
    grid_cols: int
    quantization_error: float
    topographic_error: float
    silhouette_score: float
    regime_counts: dict[str, int]
    regime_centroids: dict[str, dict[str, float]]


class TrafficPatternSOM:
    """Unsupervised MiniSom clustering of road-segment traffic states into 4 regimes."""

    def __init__(
        self,
        grid_rows: int = 6,
        grid_cols: int = 6,
        sigma: float = 1.2,
        learning_rate: float = 0.5,
        num_iterations: int = 2000,
        seed: int = 42,
    ) -> None:
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.seed = seed

        self.scaler = StandardScaler()
        self.som: MiniSom | None = None
        self.neuron_cluster_map: dict[tuple[int, int], int] = {}
        self.cluster_to_regime: dict[int, str] = {}
        self.evaluation: SOMEvaluationMetrics | None = None

    @property
    def is_trained(self) -> bool:
        return self.som is not None and bool(self.cluster_to_regime)

    @staticmethod
    def features_from_segment(seg: SegmentMetrics) -> np.ndarray:
        """Convert a SegmentMetrics object into the 5-element SOM feature vector."""
        return np.array(
            [
                float(seg.vehicle_count),
                float(seg.avg_speed_mps),
                float(seg.queue_length_veh),
                float(seg.road_occupancy),
                float(seg.avg_waiting_time_sec),
            ],
            dtype=np.float64,
        )

    def fit(self, data: pd.DataFrame | np.ndarray) -> SOMEvaluationMetrics:
        """Normalize features, train MiniSom, and map neurons to 4 congestion regimes."""
        if isinstance(data, pd.DataFrame):
            missing = [c for c in SOM_FEATURE_COLUMNS if c not in data.columns]
            if missing:
                raise ValueError(f"Missing SOM feature columns: {missing}")
            x_raw = data[list(SOM_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        else:
            x_raw = np.asarray(data, dtype=np.float64)

        if x_raw.ndim != 2 or x_raw.shape[1] != len(SOM_FEATURE_COLUMNS):
            raise ValueError(
                f"Expected shape (N, {len(SOM_FEATURE_COLUMNS)}), got {x_raw.shape}"
            )
        if x_raw.shape[0] < 16:
            raise ValueError("At least 16 samples are required to train the SOM.")

        x_scaled = self.scaler.fit_transform(x_raw)

        self.som = MiniSom(
            x=self.grid_rows,
            y=self.grid_cols,
            input_len=len(SOM_FEATURE_COLUMNS),
            sigma=self.sigma,
            learning_rate=self.learning_rate,
            neighborhood_function="gaussian",
            random_seed=self.seed,
        )
        self.som.pca_weights_init(x_scaled)
        self.som.train_random(x_scaled, self.num_iterations, verbose=False)

        # Group SOM codebook vectors into 4 interpretable traffic regimes
        weights = self.som.get_weights().reshape(-1, len(SOM_FEATURE_COLUMNS))
        kmeans = KMeans(n_clusters=4, random_state=self.seed, n_init=10)
        raw_labels = kmeans.fit_predict(weights)

        # Rank clusters by composite congestion severity:
        # +count - avg_speed + queue + occupancy + waiting_time (in standardized units)
        severity_weights = np.array([1.0, -1.2, 1.3, 1.2, 1.1], dtype=np.float64)
        centroids_scaled = kmeans.cluster_centers_
        severity_scores = centroids_scaled @ severity_weights
        order = np.argsort(severity_scores)

        old_to_ordered = {int(old_id): int(rank) for rank, old_id in enumerate(order)}
        self.cluster_to_regime = {
            rank: TRAFFIC_REGIME_LABELS[rank] for rank in range(4)
        }

        self.neuron_cluster_map = {}
        idx = 0
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                self.neuron_cluster_map[(r, c)] = old_to_ordered[int(raw_labels[idx])]
                idx += 1

        # Evaluate clustering across all training samples
        assigned_clusters = []
        for vec in x_scaled:
            bmu = self.som.winner(vec)
            assigned_clusters.append(self.neuron_cluster_map[bmu])
        assigned_arr = np.asarray(assigned_clusters, dtype=np.int32)

        q_err = float(self.som.quantization_error(x_scaled))
        t_err = float(self.som.topographic_error(x_scaled))
        unique_clusters = np.unique(assigned_arr)
        sil = (
            float(silhouette_score(x_scaled, assigned_arr))
            if len(unique_clusters) >= 2
            else 0.0
        )

        regime_counts: dict[str, int] = {lbl: 0 for lbl in TRAFFIC_REGIME_LABELS}
        regime_centroids: dict[str, dict[str, float]] = {}
        for cid, lbl in self.cluster_to_regime.items():
            mask = assigned_arr == cid
            cnt = int(np.sum(mask))
            regime_counts[lbl] = cnt
            if cnt > 0:
                means = np.mean(x_raw[mask], axis=0)
                regime_centroids[lbl] = {
                    col: round(float(val), 3)
                    for col, val in zip(SOM_FEATURE_COLUMNS, means)
                }
            else:
                regime_centroids[lbl] = {col: 0.0 for col in SOM_FEATURE_COLUMNS}

        self.evaluation = SOMEvaluationMetrics(
            sample_count=int(x_raw.shape[0]),
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            quantization_error=round(q_err, 4),
            topographic_error=round(t_err, 4),
            silhouette_score=round(sil, 4),
            regime_counts=regime_counts,
            regime_centroids=regime_centroids,
        )
        logger.info(
            "SOM trained (%dx%d, N=%d): QE=%.4f, TE=%.4f, Silhouette=%.4f, counts=%s",
            self.grid_rows,
            self.grid_cols,
            x_raw.shape[0],
            q_err,
            t_err,
            sil,
            regime_counts,
        )
        return self.evaluation

    def predict(self, features: np.ndarray | SegmentMetrics) -> SOMPrediction:
        """Classify a single traffic state vector or SegmentMetrics into a traffic regime."""
        if not self.is_trained or self.som is None:
            raise RuntimeError("SOM model is not trained yet.")

        if isinstance(features, SegmentMetrics):
            vec_raw = self.features_from_segment(features).reshape(1, -1)
        else:
            vec_raw = np.asarray(features, dtype=np.float64).reshape(1, -1)

        vec_scaled = self.scaler.transform(vec_raw)[0]
        bmu_x, bmu_y = self.som.winner(vec_scaled)
        codebook_vec = self.som.get_weights()[bmu_x, bmu_y]
        q_dist = float(np.linalg.norm(vec_scaled - codebook_vec))

        cid = self.neuron_cluster_map[(int(bmu_x), int(bmu_y))]
        regime = self.cluster_to_regime[cid]
        return SOMPrediction(
            bmu_x=int(bmu_x),
            bmu_y=int(bmu_y),
            cluster_id=cid,
            regime_label=regime,
            quantization_distance=round(q_dist, 4),
        )

    def get_u_matrix(self) -> list[list[float]]:
        """Return the SOM U-Matrix distance map for dashboard visualization."""
        if self.som is None:
            return []
        return [[round(float(v), 4) for v in row] for row in self.som.distance_map()]

    def get_regime_grid(self) -> list[list[str]]:
        """Return a 2D grid of regime labels matching the SOM lattice."""
        if not self.is_trained:
            return []
        return [
            [self.cluster_to_regime[self.neuron_cluster_map[(r, c)]] for c in range(self.grid_cols)]
            for r in range(self.grid_rows)
        ]

    def save(self, path: Path | None = None) -> Path:
        """Persist trained SOM model to disk."""
        target = path or (settings.models_dir / "traffic_som.pkl")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            pickle.dump(self, fh)
        logger.info("Saved trained SOM model to %s", target)
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "TrafficPatternSOM":
        """Load a previously trained SOM model from disk."""
        target = path or (settings.models_dir / "traffic_som.pkl")
        if not target.exists():
            raise FileNotFoundError(f"Trained SOM model not found: {target}")
        with target.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is not a TrafficPatternSOM: {type(obj)}")
        return obj


def generate_som_training_dataset(
    scenarios: Iterable[ScenarioName] = ("low", "medium", "high", "peak"),
    duration_sec: int = 300,
    seed: int = 42,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Run SUMO simulations across multiple traffic scenarios to collect SOM training data."""
    settings.ensure_directories()
    rows: list[dict[str, float | str]] = []

    for idx, scenario in enumerate(scenarios):
        res = run_simulation(
            scenario=scenario,
            duration_sec=duration_sec,
            seed=seed + idx,
            use_gui=False,
            mode="som_datagen",
            keep_snapshots=True,
            label=f"som_gen_{scenario}",
        )
        for snap in res.snapshots:
            # Sample every 2 seconds to avoid redundant identical consecutive frames
            if int(snap.sim_time_sec) % 2 != 0:
                continue
            for edge_id, seg in snap.segments.items():
                # Keep active incoming segments and a small fraction of empty segments
                if seg.vehicle_count == 0 and int(snap.sim_time_sec) % 20 != 0:
                    continue
                rows.append(
                    {
                        "scenario": scenario,
                        "sim_time_sec": snap.sim_time_sec,
                        "edge_id": edge_id,
                        "vehicle_count": float(seg.vehicle_count),
                        "avg_speed": float(seg.avg_speed_mps),
                        "queue_length": float(seg.queue_length_veh),
                        "road_occupancy": float(seg.road_occupancy),
                        "waiting_time": float(seg.avg_waiting_time_sec),
                    }
                )

    df = pd.DataFrame(rows)
    csv_path = output_csv or (settings.generated_data_dir / "som_training_data.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    logger.info("Saved %d SOM training rows to %s", len(df), csv_path)
    return df


def train_and_save_default_som(
    duration_sec: int = 300,
    force_regenerate: bool = False,
) -> tuple[TrafficPatternSOM, SOMEvaluationMetrics]:
    """Train the default SOM model on SUMO-generated traffic data and persist it."""
    csv_path = settings.generated_data_dir / "som_training_data.csv"
    if force_regenerate or not csv_path.exists():
        df = generate_som_training_dataset(duration_sec=duration_sec)
    else:
        df = pd.read_csv(csv_path)

    model = TrafficPatternSOM(grid_rows=6, grid_cols=6, num_iterations=2500, seed=settings.default_seed)
    metrics = model.fit(df)
    model.save()
    return model, metrics
