"""AI_Traffic Streamlit Control Center Dashboard (Module 10)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Ensure project root precedes app/dashboard on sys.path so app.py never shadows the `app` package.
_THIS_DIR = str(Path(__file__).resolve().parent)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
sys.path = [p for p in sys.path if os.path.abspath(p) != _THIS_DIR]
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import requests
import streamlit as st

from app.dashboard.charts import (
    comparison_bar_chart,
    corridor_overview_chart,
    fleet_mix_chart,
    live_corridor_map_chart,
    platoon_eta_timeline_chart,
    segment_density_chart,
    som_cluster_counts_chart,
    som_umatrix_chart,
)
from app.dashboard.components import inject_dashboard_css, render_signal_card
from app.simulation.traffic_generator import SCENARIO_PROFILES
from app.simulation.vehicles import VEHICLE_TYPE_BY_ID

DEFAULT_API_URL = os.environ.get("AI_TRAFFIC_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="AI_Traffic Control Center",
    page_icon="🚦",
    layout="wide",
)
inject_dashboard_css()


def api_get(base_url: str, path: str) -> Any:
    resp = requests.get(f"{base_url.rstrip('/')}{path}", timeout=3.0)
    resp.raise_for_status()
    return resp.json()


def api_post(base_url: str, path: str, payload: dict | None = None) -> Any:
    resp = requests.post(f"{base_url.rstrip('/')}{path}", json=payload or {}, timeout=5.0)
    resp.raise_for_status()
    return resp.json()


def render_sidebar() -> tuple[str, bool]:
    st.sidebar.title("🚦 AI_Traffic Controls")
    api_url = st.sidebar.text_input("FastAPI Backend URL", value=DEFAULT_API_URL)

    st.sidebar.divider()
    st.sidebar.subheader("Simulation Scenario & Fleet")
    mode = st.sidebar.segmented_control(
        "Control Mode",
        options=["ai", "baseline"],
        default="ai",
        format_func=lambda m: "AI Green-Wave" if m == "ai" else "Fixed-Time Baseline",
    ) or "ai"

    scenario_keys = list(SCENARIO_PROFILES.keys())
    default_idx = scenario_keys.index("office_rush") if "office_rush" in scenario_keys else 1
    scenario = st.sidebar.selectbox(
        "Traffic Scenario",
        options=scenario_keys,
        index=default_idx,
        format_func=lambda k: SCENARIO_PROFILES[k].title,  # type: ignore[index]
    )
    prof = SCENARIO_PROFILES[scenario]  # type: ignore[index]
    fleet_summary = (
        ", ".join(
            f"{VEHICLE_TYPE_BY_ID[k].label if k in VEHICLE_TYPE_BY_ID else k}: {int(w * 100)}%"
            for k, w in prof.vtype_weights.items()
            if w >= 0.05
        )
        if prof.vtype_weights
        else "Mixed cars, company fleet, SUVs, vans, buses & trucks"
    )
    st.sidebar.markdown(
        f"""
        <div class="scenario-box">
            <strong>{prof.title}</strong><br>
            {prof.description}<br>
            <div style="margin-top:6px;">
                <strong>Volume:</strong> {prof.total_vehicles} vehicles | {prof.pedestrian_count} pedestrians<br>
                <strong>Fleet Mix:</strong> {fleet_summary}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    duration_sec = st.sidebar.slider("Duration (sec)", min_value=60, max_value=900, value=300, step=60)
    seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)
    step_delay = st.sidebar.slider("Live Speed Delay (sec/step)", min_value=0.0, max_value=0.5, value=0.15, step=0.05)
    use_gui = st.sidebar.checkbox("Open SUMO GUI Window", value=False)

    col_a, col_b = st.sidebar.columns(2)
    with col_a:
        if st.button("▶ Start", use_container_width=True, type="primary"):
            try:
                api_post(
                    api_url,
                    "/api/simulation/start",
                    {
                        "mode": mode,
                        "scenario": scenario,
                        "duration_sec": int(duration_sec),
                        "seed": int(seed),
                        "use_gui": bool(use_gui),
                        "step_delay_sec": float(step_delay),
                    },
                )
                st.sidebar.success(f"Started {mode.upper()} ({scenario}).")
            except Exception as exc:
                st.sidebar.error(f"Start failed: {exc}")
    with col_b:
        if st.button("⏹ Stop", use_container_width=True):
            try:
                api_post(api_url, "/api/simulation/stop")
                st.sidebar.info("Stop requested.")
            except Exception as exc:
                st.sidebar.error(f"Stop failed: {exc}")

    auto_refresh = st.sidebar.checkbox("Auto-refresh live views (2s)", value=True)
    return api_url, auto_refresh


def render_page_content(api_url: str, page: str) -> None:
    try:
        health = api_get(api_url, "/api/health")
        sim_status = api_get(api_url, "/api/simulation/status")
    except Exception as exc:
        st.error(
            f"Cannot reach FastAPI backend at `{api_url}` ({exc}). "
            "Start it with: `.\\.venv\\Scripts\\python.exe -m app.main api`"
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Backend", "Online" if health["status"] == "ok" else "Error", delta="SOM Ready" if health["som_loaded"] else "No SOM")
    c2.metric("Active Scenario", sim_status["scenario"], delta=sim_status["mode"].upper())
    c3.metric("Simulation Clock", f"{sim_status['sim_time_sec']:.0f} / {sim_status['duration_sec']} s")
    c4.metric("Progress", f"{sim_status['progress_pct']:.1f}%", delta=f"{sim_status['active_vehicles']} active")
    st.progress(min(1.0, max(0.0, sim_status["progress_pct"] / 100.0)))

    if sim_status.get("last_error"):
        st.error(f"Simulation error: {sim_status['last_error']}")

    if page == "Overview":
        ov = api_get(api_url, "/api/traffic/overview")
        intersections = api_get(api_url, "/api/traffic/intersections")
        vehicles = api_get(api_url, "/api/vehicles?limit=500")
        signals = api_get(api_url, "/api/signals/status")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Active Vehicles", ov["total_vehicles"])
        m2.metric("Intersections", ov["active_intersections"])
        m3.metric("Avg Speed", f"{ov['avg_vehicle_speed_mps']:.2f} m/s")
        m4.metric("Avg Density", f"{ov['avg_traffic_density_vpkm']:.1f} v/km")
        m5.metric("Completed", ov["total_completed_vehicles"])
        m6.metric("Regime", ov["dominant_regime"])

        if vehicles or intersections:
            st.plotly_chart(live_corridor_map_chart(vehicles, signals), use_container_width=True)
            col_l, col_r = st.columns([3, 2])
            with col_l:
                if intersections:
                    st.plotly_chart(corridor_overview_chart(intersections), use_container_width=True)
            with col_r:
                if vehicles:
                    st.plotly_chart(fleet_mix_chart(vehicles), use_container_width=True)
        else:
            st.info(
                "Simulation is idle. Choose a realistic scenario (e.g., **Corporate & Office Morning Rush** "
                "with Company Fleet Cars) in the sidebar and click **▶ Start**."
            )

    elif page == "Live Traffic":
        st.subheader("Live Intersection, Segment & Fleet Telemetry")
        intersections = api_get(api_url, "/api/traffic/intersections")
        segments = api_get(api_url, "/api/traffic/density")
        vehicles = api_get(api_url, "/api/vehicles?limit=250")

        if not intersections:
            st.warning("Waiting for active simulation telemetry. Click **▶ Start** in the sidebar.")
            return

        cols = st.columns(4)
        for idx, inter in enumerate(intersections):
            with cols[idx % 4]:
                st.markdown(f"#### {inter['signal_id']} — {inter['som_regime']}")
                st.metric("Vehicles", inter["total_vehicle_count"])
                st.metric("Queue Length", f"{inter['total_queue_veh']} veh")
                st.metric("Arterial Speed", f"{inter['arterial_avg_speed_mps']:.2f} m/s")
                st.metric("Occupancy", f"{inter['arterial_occupancy']:.1%}")

        st.plotly_chart(segment_density_chart(segments), use_container_width=True)
        tab_seg, tab_veh = st.tabs(["Road Segments", "Active Vehicles (Fleet & Speed)"])
        with tab_seg:
            st.dataframe(pd.DataFrame(segments), use_container_width=True, hide_index=True)
        with tab_veh:
            if vehicles:
                df_v = pd.DataFrame(vehicles)
                df_v["vehicle_label"] = df_v["vehicle_type"].map(
                    lambda t: VEHICLE_TYPE_BY_ID[t].label if t in VEHICLE_TYPE_BY_ID else t
                )
                st.dataframe(df_v, use_container_width=True, hide_index=True)

    elif page == "Signal Control":
        st.subheader("Four-Intersection Signal Monitoring & Phase Timing")
        signals = api_get(api_url, "/api/signals/status")
        cols = st.columns(2)
        for idx, sig in enumerate(signals):
            with cols[idx % 2]:
                render_signal_card(sig)

    elif page == "AI Prediction":
        st.subheader("Predictive Vehicle Arrival & Downstream Capacity")
        preds = api_get(api_url, "/api/predictions/arrival")
        if not preds:
            st.info("No approaching platoons within the prediction horizon (or simulation is idle).")
            return

        warnings = [p for p in preds if p["congestion_warning"]]
        if warnings:
            st.warning(
                f"Downstream congestion alert on {len(warnings)} approach(es): "
                + ", ".join(f"{w['approach_edge_id']} -> {w['downstream_edge_id']}" for w in warnings)
            )
        else:
            st.success("All downstream arterial links have healthy storage capacity.")

        st.plotly_chart(platoon_eta_timeline_chart(preds), use_container_width=True)
        st.dataframe(pd.DataFrame(preds), use_container_width=True, hide_index=True)

    elif page == "SOM Analysis":
        st.subheader("Self-Organizing Map (MiniSom) Traffic Pattern Clustering")
        som = api_get(api_url, "/api/som/status")
        if not som["trained"]:
            st.warning("Trained SOM model not found in `data/models/traffic_som.pkl`.")
            return

        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Status", "Trained")
        s2.metric("Samples", som["sample_count"])
        s3.metric("Grid", f"{som['grid_rows']} × {som['grid_cols']}")
        s4.metric("Quantization Error", f"{som['quantization_error']:.4f}")
        s5.metric("Silhouette", f"{som['silhouette_score']:.4f}")

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(som_umatrix_chart(som["u_matrix"], som["regime_grid"]), use_container_width=True)
        with c_right:
            st.plotly_chart(som_cluster_counts_chart(som["regime_counts"]), use_container_width=True)

        st.markdown("#### Cluster Centroid Profiles (Actual SUMO Feature Means)")
        centroid_rows = [{"Regime": regime, **vals} for regime, vals in som["regime_centroids"].items()]
        st.dataframe(pd.DataFrame(centroid_rows), use_container_width=True, hide_index=True)

    elif page == "Performance Analytics":
        st.subheader("Traditional Fixed-Time vs. AI Green-Wave Evaluation")
        comps = api_get(api_url, "/api/analytics/performance")
        if not comps:
            st.info("No evaluation comparisons recorded yet. Run `python -m app.main evaluate`.")
            return

        df_comp = pd.DataFrame(comps)
        latest = comps[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            f"Wait Time ({latest['scenario']})",
            f"{latest['ai_wait_sec']:.2f} s",
            delta=f"{latest['wait_improvement_pct']:+.1f}% vs {latest['baseline_wait_sec']:.2f}s",
        )
        k2.metric(
            "Travel Time",
            f"{latest['ai_travel_sec']:.2f} s",
            delta=f"{latest['travel_improvement_pct']:+.1f}% vs {latest['baseline_travel_sec']:.2f}s",
        )
        k3.metric(
            "Max Queue",
            f"{latest['ai_max_queue']} veh",
            delta=f"{latest['queue_improvement_pct']:+.1f}% vs {latest['baseline_max_queue']}",
        )
        k4.metric(
            "Throughput",
            f"{latest['ai_throughput_vph']:.0f} vph",
            delta=f"{latest['throughput_increase_pct']:+.1f}% vs {latest['baseline_throughput_vph']:.0f}",
        )

        st.plotly_chart(comparison_bar_chart(comps), use_container_width=True)
        st.dataframe(df_comp, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Download Evaluation CSV",
            data=df_comp.to_csv(index=False).encode("utf-8"),
            file_name="baseline_vs_ai_comparison.csv",
            mime="text/csv",
        )

    elif page == "System Logs":
        st.subheader("AI Signal Decision Logs & Event Stream")
        logs = api_get(api_url, "/api/optimization/decisions?limit=100")
        if not logs:
            st.info("No signal decision logs recorded yet.")
            return
        st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)


def main() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h2 style="margin:0;">🚦 AI_Traffic — Predictive Green-Wave Control Center</h2>
            <p style="margin:4px 0 0 0; opacity:0.85;">
                Real-time 4-intersection SUMO synchronization, MiniSom regime clustering, and platoon arrival forecasting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_url, auto_refresh = render_sidebar()

    nav_pages = [
        "Overview",
        "Live Traffic",
        "Signal Control",
        "AI Prediction",
        "SOM Analysis",
        "Performance Analytics",
        "System Logs",
    ]
    page = st.segmented_control("Workspace View", options=nav_pages, default="Overview") or "Overview"

    live_pages = {"Overview", "Live Traffic", "Signal Control", "AI Prediction", "System Logs"}
    if auto_refresh and page in live_pages:
        @st.fragment(run_every="2s")
        def _live_fragment() -> None:
            render_page_content(api_url, page)

        _live_fragment()
    else:
        render_page_content(api_url, page)


if __name__ == "__main__":
    main()
