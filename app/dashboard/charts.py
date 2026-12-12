"""Plotly visualizations for live corridor map, fleet mix, signals, SOM, and evaluation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.simulation.vehicles import VEHICLE_TYPE_BY_ID

JUNCTION_COORDS: dict[str, float] = {
    "J1": 250.0,
    "J2": 550.0,
    "J3": 930.0,
    "J4": 1210.0,
}


def _phase_marker_color(phase_name: str) -> str:
    if "MAIN_GREEN" in phase_name or "MAIN_PED_CLEAR" in phase_name:
        return "#22C55E"
    if "CROSS_GREEN" in phase_name or "CROSS_PED_CLEAR" in phase_name:
        return "#3B82F6"
    if "YELLOW" in phase_name:
        return "#F59E0B"
    return "#EF4444"


def live_corridor_map_chart(vehicles: list[dict], signals: list[dict]) -> go.Figure:
    """Plot real-time vehicle positions (x, y) and signal states across the 1,460m corridor."""
    fig = go.Figure()

    # Draw arterial road band & cross-street corridors
    fig.add_shape(
        type="rect",
        x0=0,
        y0=-12,
        x1=1460,
        y1=12,
        fillcolor="rgba(100, 116, 139, 0.22)",
        line=dict(color="rgba(148, 163, 184, 0.5)", width=1),
        layer="below",
    )
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1460,
        y1=0,
        line=dict(color="rgba(226, 232, 240, 0.5)", width=1, dash="dash"),
        layer="below",
    )
    for jx in JUNCTION_COORDS.values():
        fig.add_shape(
            type="rect",
            x0=jx - 12,
            y0=-200,
            x1=jx + 12,
            y1=200,
            fillcolor="rgba(100, 116, 139, 0.16)",
            line=dict(color="rgba(148, 163, 184, 0.35)", width=1),
            layer="below",
        )

    # Plot live signal beacons at J1..J4
    if signals:
        sig_x = [JUNCTION_COORDS[s["signal_id"]] for s in signals if s["signal_id"] in JUNCTION_COORDS]
        sig_y = [24.0 for _ in sig_x]
        sig_colors = [_phase_marker_color(s["phase_name"]) for s in signals]
        sig_labels = [f"{s['signal_id']} ({s['phase_name']})" for s in signals]
        fig.add_trace(
            go.Scatter(
                x=sig_x,
                y=sig_y,
                mode="markers+text",
                name="Traffic Signals",
                text=[s["signal_id"] for s in signals],
                textposition="top center",
                hovertext=sig_labels,
                hoverinfo="text",
                marker=dict(
                    size=16,
                    color=sig_colors,
                    symbol="diamond",
                    line=dict(color="white", width=1.5),
                ),
            )
        )

    # Plot live vehicles at exact SUMO coordinates colored by speed
    if vehicles:
        df_v = pd.DataFrame(vehicles)
        df_v["type_label"] = df_v["vehicle_type"].map(
            lambda t: VEHICLE_TYPE_BY_ID[t].label if t in VEHICLE_TYPE_BY_ID else t
        )
        hover_text = [
            (
                f"<b>{row.vehicle_id}</b> ({row.type_label})<br>"
                f"Speed: {row.speed_mps:.1f} m/s | Wait: {row.waiting_time_sec:.1f}s<br>"
                f"Edge: {row.edge_id} | Next: {row.next_signal_id or 'Exit'}"
            )
            for row in df_v.itertuples()
        ]
        fig.add_trace(
            go.Scatter(
                x=df_v["x"],
                y=df_v["y"],
                mode="markers",
                name="Active Vehicles",
                hovertext=hover_text,
                hoverinfo="text",
                marker=dict(
                    size=9,
                    color=df_v["speed_mps"],
                    colorscale=[[0.0, "#EF4444"], [0.45, "#F59E0B"], [1.0, "#22C55E"]],
                    cmin=0,
                    cmax=15,
                    colorbar=dict(title="Speed (m/s)", thickness=12),
                    line=dict(color="rgba(15, 23, 42, 0.7)", width=0.8),
                ),
            )
        )

    fig.update_layout(
        title="Live 4-Intersection Corridor Telemetry Map (0m – 1,460m)",
        xaxis=dict(title="Corridor Position X (meters)", range=[-30, 1490], showgrid=False),
        yaxis=dict(title="Cross-Street Y (m)", range=[-215, 215], showgrid=False),
        height=340,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.04)",
    )
    return fig


def fleet_mix_chart(vehicles: list[dict]) -> go.Figure:
    """Donut chart showing live vehicle fleet composition."""
    if not vehicles:
        return go.Figure()
    df_v = pd.DataFrame(vehicles)
    counts = df_v["vehicle_type"].value_counts().reset_index()
    counts.columns = ["type_id", "count"]
    counts["label"] = counts["type_id"].map(
        lambda t: VEHICLE_TYPE_BY_ID[t].label if t in VEHICLE_TYPE_BY_ID else t
    )
    fig = px.pie(
        counts,
        values="count",
        names="label",
        hole=0.52,
        title="Active Fleet Mix (Company Cars, Commuters, Transit & Freight)",
    )
    fig.update_layout(height=340, margin=dict(l=15, r=15, t=48, b=15), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def platoon_eta_timeline_chart(predictions: list[dict]) -> go.Figure:
    """Plot predicted platoon arrival windows (first -> last vehicle ETA) per signal."""
    if not predictions:
        return go.Figure()
    df = pd.DataFrame(predictions)
    df["approach_label"] = df["target_signal_id"] + " ← " + df["approach_edge_id"]
    df["window_span"] = (df["last_vehicle_arrival_sec"] - df["first_vehicle_arrival_sec"]).clip(lower=0.8)
    df["status"] = df["congestion_warning"].map(lambda w: "Congestion Alert" if w else "Clear Downstream")

    fig = go.Figure()
    for _, row in df.iterrows():
        color = "#EF4444" if row["congestion_warning"] else "#0EA5E9"
        fig.add_trace(
            go.Bar(
                y=[row["approach_label"]],
                x=[row["window_span"]],
                base=[row["first_vehicle_arrival_sec"]],
                orientation="h",
                marker_color=color,
                name=row["approach_label"],
                hovertemplate=(
                    f"<b>{row['approach_label']}</b><br>"
                    f"Platoon Size: {row['group_size']} veh<br>"
                    f"First ETA: {row['first_vehicle_arrival_sec']}s<br>"
                    f"Avg ETA: {row['avg_group_arrival_sec']}s<br>"
                    f"Last ETA: {row['last_vehicle_arrival_sec']}s<br>"
                    f"Downstream Free: {row['downstream_free_ratio']:.0%}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title="Predicted Platoon Arrival Windows (First → Last Vehicle ETA)",
        xaxis_title="Seconds from Now",
        yaxis_title="Signal Approach",
        showlegend=False,
        height=350,
        margin=dict(l=20, r=20, t=48, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def corridor_overview_chart(intersections: list[dict]) -> go.Figure:
    """Plot vehicle count, queue length, and average speed across J1..J4."""
    df = pd.DataFrame(intersections)
    fig = go.Figure()
    if df.empty:
        return fig

    fig.add_trace(
        go.Bar(
            name="Total Vehicles",
            x=df["signal_id"],
            y=df["total_vehicle_count"],
            marker_color="#2563EB",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Queued Vehicles",
            x=df["signal_id"],
            y=df["total_queue_veh"],
            marker_color="#EF4444",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Arterial Speed (m/s)",
            x=df["signal_id"],
            y=df["arterial_avg_speed_mps"],
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#10B981", width=3),
        )
    )
    fig.update_layout(
        title="4-Intersection Corridor Live Load & Speed",
        barmode="group",
        yaxis=dict(title="Vehicles"),
        yaxis2=dict(title="Speed (m/s)", overlaying="y", side="right", range=[0, 16]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        height=340,
        margin=dict(l=20, r=20, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def segment_density_chart(segments: list[dict]) -> go.Figure:
    """Horizontal bar chart of road segment occupancy and density."""
    df = pd.DataFrame(segments)
    if df.empty:
        return go.Figure()
    df = df.sort_values("road_occupancy", ascending=True)
    fig = px.bar(
        df,
        x="road_occupancy",
        y="edge_id",
        orientation="h",
        color="traffic_density_vpkm",
        color_continuous_scale="YlOrRd",
        labels={
            "road_occupancy": "Road Occupancy (0-1)",
            "edge_id": "Road Segment",
            "traffic_density_vpkm": "Density (veh/km)",
        },
        title="Segment Occupancy & Traffic Density",
    )
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def som_umatrix_chart(u_matrix: list[list[float]], regime_grid: list[list[str]]) -> go.Figure:
    """Interactive SOM U-Matrix heatmap annotated with traffic regime labels."""
    if not u_matrix:
        return go.Figure()
    fig = go.Figure(
        data=go.Heatmap(
            z=u_matrix,
            text=regime_grid if regime_grid else None,
            texttemplate="%{text}",
            colorscale="Viridis",
            colorbar=dict(title="Neighbor Distance"),
        )
    )
    fig.update_layout(
        title="SOM U-Matrix & Learned Congestion Regimes",
        xaxis_title="SOM Column",
        yaxis_title="SOM Row",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def som_cluster_counts_chart(regime_counts: dict[str, int]) -> go.Figure:
    """Bar chart of sample counts assigned to each SOM congestion regime."""
    if not regime_counts:
        return go.Figure()
    df = pd.DataFrame(
        [{"Regime": k, "Samples": v} for k, v in regime_counts.items()]
    )
    color_map = {
        "Low Traffic": "#10B981",
        "Medium Traffic": "#3B82F6",
        "High Traffic": "#F59E0B",
        "Severe Congestion": "#EF4444",
    }
    fig = px.bar(
        df,
        x="Regime",
        y="Samples",
        color="Regime",
        color_discrete_map=color_map,
        title="SOM Cluster Distribution Across Simulation Dataset",
    )
    fig.update_layout(showlegend=False, height=360, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def comparison_bar_chart(comparisons: list[dict]) -> go.Figure:
    """Grouped bar chart comparing Baseline vs AI waiting & travel times."""
    df = pd.DataFrame(comparisons)
    if df.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline Wait (s)",
            x=df["scenario"],
            y=df["baseline_wait_sec"],
            marker_color="#94A3B8",
        )
    )
    fig.add_trace(
        go.Bar(
            name="AI Green-Wave Wait (s)",
            x=df["scenario"],
            y=df["ai_wait_sec"],
            marker_color="#2563EB",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Baseline Travel (s)",
            x=df["scenario"],
            y=df["baseline_travel_sec"],
            marker_color="#CBD5E1",
        )
    )
    fig.add_trace(
        go.Bar(
            name="AI Green-Wave Travel (s)",
            x=df["scenario"],
            y=df["ai_travel_sec"],
            marker_color="#10B981",
        )
    )
    fig.update_layout(
        title="Traditional Fixed-Time vs AI Green-Wave Performance",
        barmode="group",
        yaxis_title="Seconds",
        xaxis_title="Traffic Scenario",
        height=390,
        margin=dict(l=20, r=20, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
