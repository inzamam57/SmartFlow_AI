"""Command-line entry point for AI_Traffic simulation, training, evaluation, API, and UI."""

from __future__ import annotations

import argparse
import subprocess
import sys

import uvicorn

from app.algorithms.som_model import train_and_save_default_som
from app.evaluation.ai_experiment import run_ai_experiment
from app.evaluation.baseline import run_baseline_experiment
from app.evaluation.comparison import run_evaluation_suite
from app.simulation.network import build_corridor_network
from app.simulation.traffic_generator import SCENARIO_PROFILES, generate_routes_xml
from app.utils.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ai_traffic",
        description="AI-Based Intelligent Traffic Signal Synchronization System",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="Build SUMO 4-intersection network and scenario routes.")

    train_p = sub.add_parser("train-som", help="Generate SUMO traffic data and train MiniSom.")
    train_p.add_argument("--duration", type=int, default=240)
    train_p.add_argument("--regenerate", action="store_true")

    sim_p = sub.add_parser("simulate", help="Run a single SUMO simulation.")
    sim_p.add_argument("--mode", choices=["ai", "baseline"], default="ai")
    sim_p.add_argument("--scenario", choices=list(SCENARIO_PROFILES.keys()), default="medium")
    sim_p.add_argument("--duration", type=int, default=settings.simulation_duration_sec)
    sim_p.add_argument("--seed", type=int, default=settings.default_seed)
    sim_p.add_argument("--gui", action="store_true")

    eval_p = sub.add_parser("evaluate", help="Run paired Baseline vs AI evaluation.")
    eval_p.add_argument(
        "--scenarios",
        nargs="+",
        choices=list(SCENARIO_PROFILES.keys()),
        default=["low", "medium", "high", "peak", "uneven"],
    )
    eval_p.add_argument("--duration", type=int, default=600)
    eval_p.add_argument("--seed", type=int, default=settings.default_seed)

    sub.add_parser("api", help="Start FastAPI backend server.")
    sub.add_parser("dashboard", help="Start Streamlit dashboard.")

    args = parser.parse_args()
    settings.ensure_directories()

    if args.command == "setup":
        net = build_corridor_network()
        for scen in SCENARIO_PROFILES:
            generate_routes_xml(scenario=scen)  # type: ignore[arg-type]
        print(f"Network and all scenario routes ready at {net}")

    elif args.command == "train-som":
        _, ev = train_and_save_default_som(duration_sec=args.duration, force_regenerate=args.regenerate)
        print(f"SOM trained on {ev.sample_count} samples (QE={ev.quantization_error}, Sil={ev.silhouette_score})")

    elif args.command == "simulate":
        if args.mode == "ai":
            res = run_ai_experiment(
                scenario=args.scenario,
                duration_sec=args.duration,
                seed=args.seed,
                use_gui=args.gui,
            )
        else:
            res = run_baseline_experiment(
                scenario=args.scenario,
                duration_sec=args.duration,
                seed=args.seed,
                use_gui=args.gui,
            )
        print(res.trip_stats)

    elif args.command == "evaluate":
        df, csv_path = run_evaluation_suite(
            scenarios=args.scenarios,
            duration_sec=args.duration,
            seed=args.seed,
        )
        print(df.to_string(index=False))
        print(f"\nReport saved to: {csv_path}")

    elif args.command == "api":
        uvicorn.run("app.backend.api:app", host=settings.api_host, port=settings.api_port, reload=False)

    elif args.command == "dashboard":
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", "app/dashboard/app.py"],
            check=True,
        )


if __name__ == "__main__":
    main()
