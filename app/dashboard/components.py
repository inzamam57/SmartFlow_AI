"""Reusable UI components and styling for the Streamlit Control Center."""

from __future__ import annotations

import streamlit as st


def inject_dashboard_css() -> None:
    """Apply clean, theme-aware control-room card and badge styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        .hero-banner {
            background: linear-gradient(120deg, rgba(14,165,233,0.14), rgba(16,185,129,0.10));
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }
        .signal-card {
            border: 1px solid rgba(148, 163, 184, 0.30);
            background: rgba(148, 163, 184, 0.05);
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .scenario-box {
            border: 1px solid rgba(14, 165, 233, 0.32);
            background: rgba(14, 165, 233, 0.07);
            border-radius: 10px;
            padding: 10px 12px;
            font-size: 0.85rem;
            margin: 8px 0 12px 0;
        }
        .badge-green {
            background-color: #DCFCE7; color: #166534;
            padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem;
        }
        .badge-yellow {
            background-color: #FEF3C7; color: #92400E;
            padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem;
        }
        .badge-red {
            background-color: #FEE2E2; color: #991B1B;
            padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem;
        }
        .badge-blue {
            background-color: #DBEAFE; color: #1E40AF;
            padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def phase_badge_html(phase_name: str) -> str:
    """Return color-coded HTML pill badge for an intersection signal phase."""
    if "MAIN_GREEN" in phase_name or "MAIN_PED_CLEAR" in phase_name:
        cls = "badge-green"
    elif "CROSS_GREEN" in phase_name or "CROSS_PED_CLEAR" in phase_name:
        cls = "badge-blue"
    elif "YELLOW" in phase_name:
        cls = "badge-yellow"
    else:
        cls = "badge-red"
    return f'<span class="{cls}">{phase_name}</span>'


def pedestrian_status_label(state_string: str) -> str:
    """Decode indices 14..17 of the 18-char SUMO state string into pedestrian crossing status."""
    if len(state_string) < 18:
        return "Unknown"
    ew_walk = state_string[14] in ("G", "g") or state_string[16] in ("G", "g")
    ns_walk = state_string[15] in ("G", "g") or state_string[17] in ("G", "g")
    if ew_walk:
        return "E-W Crossings WALK (N-S STOP)"
    if ns_walk:
        return "N-S Crossings WALK (E-W STOP)"
    return "All Crossings CLEAR / RED"


def render_signal_card(signal: dict) -> None:
    """Render a traffic signal card with phase badge, pedestrian state, and timers."""
    badge = phase_badge_html(signal["phase_name"])
    ped_status = pedestrian_status_label(signal["state_string"])
    st.markdown(
        f"""
        <div class="signal-card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <strong style="font-size:1.1rem;">Signal {signal['signal_id']}</strong>
                {badge}
            </div>
            <div style="font-size:0.9rem; line-height:1.5;">
                <div><strong>Remaining Green:</strong> {signal['remaining_green_sec']} s (Target: {signal['target_green_sec']} s)</div>
                <div><strong>Elapsed in Phase:</strong> {signal['elapsed_in_phase_sec']} s</div>
                <div><strong>Next Transition:</strong> {signal['next_predicted_transition']}</div>
                <div><strong>Pedestrian Phase:</strong> {ped_status}</div>
                <div style="font-family:monospace; font-size:0.78rem; margin-top:5px; opacity:0.78;">
                    SUMO State: {signal['state_string']}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
