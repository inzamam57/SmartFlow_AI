"""Paired Baseline vs AI evaluation suite generating CSV reports, charts, and DB records."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.algorithms.som_model import TrafficPatternSOM
from app.database.db import get_db_session, init_db
from app.database.models import PerformanceComparisonRecord
from app.evaluation.ai_experiment import run_ai_experiment
from app.evaluation.baseline import run_baseline_experiment
from app.evaluation.metrics import ScenarioComparison, compare_runs
from app.simulation.traffic_generator import ScenarioName
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _save_comparison_charts(df: pd.DataFrame, reports_dir: Path) -> tuple[Path, Path]:
    """Render high-resolution Matplotlib comparison charts from actual evaluation results."""
    scenarios = df["scenario"].tolist()
    x = range(len(scenarios))
    width = 0.36

    # Chart 1: Waiting Time & Travel Time
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    axes[0].bar([i - width / 2 for i in x], df["baseline_wait_sec"], width, label="Traditional Fixed", color="#94A3B8")
    axes[0].bar([i + width / 2 for i in x], df["ai_wait_sec"], width, label="AI Green-Wave", color="#2563EB")
    axes[0].set_title("Average Vehicle Waiting Time (Lower is Better)")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(scenarios)
    axes[0].set_ylabel("Seconds")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar([i - width / 2 for i in x], df["baseline_travel_sec"], width, label="Traditional Fixed", color="#94A3B8")
    axes[1].bar([i + width / 2 for i in x], df["ai_travel_sec"], width, label="AI Green-Wave", color="#10B981")
    axes[1].set_title("Average Travel Time (Lower is Better)")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(scenarios)
    axes[1].set_ylabel("Seconds")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    wait_travel_path = reports_dir / "comparison_wait_travel.png"
    fig.savefig(wait_travel_path)
    plt.close(fig)

    # Chart 2: Max Queue Length & Throughput
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    axes2[0].bar([i - width / 2 for i in x], df["baseline_max_queue"], width, label="Traditional Fixed", color="#94A3B8")
    axes2[0].bar([i + width / 2 for i in x], df["ai_max_queue"], width, label="AI Green-Wave", color="#EF4444")
    axes2[0].set_title("Maximum Queue Length (Lower is Better)")
    axes2[0].set_xticks(list(x))
    axes2[0].set_xticklabels(scenarios)
    axes2[0].set_ylabel("Vehicles")
    axes2[0].legend()
    axes2[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes2[1].bar([i - width / 2 for i in x], df["baseline_throughput_vph"], width, label="Traditional Fixed", color="#94A3B8")
    axes2[1].bar([i + width / 2 for i in x], df["ai_throughput_vph"], width, label="AI Green-Wave", color="#0EA5E9")
    axes2[1].set_title("Corridor Throughput (Higher is Better)")
    axes2[1].set_xticks(list(x))
    axes2[1].set_xticklabels(scenarios)
    axes2[1].set_ylabel("Vehicles / Hour")
    axes2[1].legend()
    axes2[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig2.tight_layout()
    queue_tput_path = reports_dir / "comparison_queue_throughput.png"
    fig2.savefig(queue_tput_path)
    plt.close(fig2)

    return wait_travel_path, queue_tput_path


def run_evaluation_suite(
    scenarios: Iterable[ScenarioName] = ("low", "medium", "high", "peak", "uneven"),
    duration_sec: int = 600,
    seed: int = 42,
) -> tuple[pd.DataFrame, Path]:
    """Run paired Mode A vs Mode B experiments across scenarios and save CSV + charts + DB."""
    settings.ensure_directories()
    init_db()

    som_path = settings.models_dir / "traffic_som.pkl"
    som_model = TrafficPatternSOM.load(som_path) if som_path.exists() else None

    comparisons: list[ScenarioComparison] = []
    for scenario in scenarios:
        logger.info("=== Evaluating scenario '%s' (duration=%ds, seed=%d) ===", scenario, duration_sec, seed)
        baseline_res = run_baseline_experiment(scenario=scenario, duration_sec=duration_sec, seed=seed)
        ai_res = run_ai_experiment(scenario=scenario, duration_sec=duration_sec, seed=seed, som_model=som_model)
        comp = compare_runs(baseline_res, ai_res)
        comparisons.append(comp)

        with get_db_session() as db:
            db.add(PerformanceComparisonRecord(**asdict(comp)))

    df = pd.DataFrame([asdict(c) for c in comparisons])
    csv_path = settings.reports_dir / "baseline_vs_ai_comparison.csv"
    df.to_csv(csv_path, index=False)
    _save_comparison_charts(df, settings.reports_dir)

    logger.info("Evaluation report written to %s", csv_path)
    return df, csv_path
