"""Unit and integration tests for MiniSom traffic pattern clustering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.algorithms.som_model import (
    SOM_FEATURE_COLUMNS,
    TRAFFIC_REGIME_LABELS,
    TrafficPatternSOM,
)


def _synthetic_traffic_df(n_per_regime: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regimes = [
        # vehicle_count, avg_speed, queue_length, road_occupancy, waiting_time
        rng.normal([2.0, 13.5, 0.0, 0.04, 0.5], [1.0, 0.5, 0.2, 0.02, 0.4], (n_per_regime, 5)),
        rng.normal([8.0, 9.8, 2.0, 0.18, 5.0], [1.5, 0.8, 0.8, 0.04, 1.5], (n_per_regime, 5)),
        rng.normal([16.0, 5.5, 6.0, 0.42, 16.0], [2.0, 0.9, 1.2, 0.06, 3.0], (n_per_regime, 5)),
        rng.normal([28.0, 1.6, 15.0, 0.78, 38.0], [3.0, 0.6, 2.5, 0.08, 6.0], (n_per_regime, 5)),
    ]
    arr = np.vstack(regimes)
    arr = np.clip(arr, a_min=[0.0, 0.2, 0.0, 0.0, 0.0], a_max=[100.0, 16.0, 80.0, 1.0, 180.0])
    return pd.DataFrame(arr, columns=list(SOM_FEATURE_COLUMNS))


def test_som_training_and_regime_ordering(tmp_path: Path) -> None:
    df = _synthetic_traffic_df()
    som = TrafficPatternSOM(grid_rows=4, grid_cols=4, num_iterations=600, seed=42)
    metrics = som.fit(df)

    assert metrics.sample_count == len(df)
    assert metrics.quantization_error >= 0.0
    assert set(metrics.regime_counts.keys()) == set(TRAFFIC_REGIME_LABELS)

    low_pred = som.predict(np.array([1.5, 13.5, 0.0, 0.03, 0.2]))
    severe_pred = som.predict(np.array([29.0, 1.4, 16.0, 0.82, 40.0]))
    assert low_pred.cluster_id < severe_pred.cluster_id
    assert low_pred.regime_label in ("Low Traffic", "Medium Traffic")
    assert severe_pred.regime_label in ("High Traffic", "Severe Congestion")

    save_path = tmp_path / "som_test.pkl"
    som.save(save_path)
    loaded = TrafficPatternSOM.load(save_path)
    assert loaded.predict(np.array([1.5, 13.5, 0.0, 0.03, 0.2])).regime_label == low_pred.regime_label
    assert len(loaded.get_u_matrix()) == 4
    assert len(loaded.get_regime_grid()) == 4
