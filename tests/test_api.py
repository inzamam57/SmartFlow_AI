"""Integration tests for FastAPI backend endpoints and live SUMO worker control."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.backend.api import app

client = TestClient(app)


def test_health_and_read_endpoints() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database_connected"] is True

    for path in (
        "/api/scenarios",
        "/api/simulation/status",
        "/api/traffic/overview",
        "/api/traffic/intersections",
        "/api/traffic/density",
        "/api/vehicles",
        "/api/signals/status",
        "/api/predictions/arrival",
        "/api/optimization/decisions",
        "/api/som/status",
        "/api/analytics/performance",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} failed: {resp.text}"

    scenarios = client.get("/api/scenarios").json()
    names = {s["name"] for s in scenarios}
    assert {"office_rush", "school_zone", "freight_corridor", "event_egress"}.issubset(names)


def test_live_simulation_start_poll_and_stop() -> None:
    start_resp = client.post(
        "/api/simulation/start",
        json={
            "mode": "ai",
            "scenario": "office_rush",
            "duration_sec": 60,
            "seed": 42,
            "use_gui": False,
            "step_delay_sec": 0.0,
        },
    )
    assert start_resp.status_code == 200

    deadline = time.time() + 25.0
    status_data = {}
    while time.time() < deadline:
        status_data = client.get("/api/simulation/status").json()
        if not status_data["running"] and status_data["sim_time_sec"] > 0:
            break
        time.sleep(0.3)

    assert status_data.get("last_error") is None
    assert status_data.get("sim_time_sec", 0.0) > 0.0

    overview = client.get("/api/traffic/overview").json()
    assert overview["active_intersections"] == 4

    intersections = client.get("/api/traffic/intersections").json()
    assert len(intersections) == 4

    signals = client.get("/api/signals/status").json()
    assert len(signals) == 4

    vehicles = client.get("/api/vehicles?limit=50").json()
    if vehicles:
        assert "vehicle_type" in vehicles[0]
        assert "x" in vehicles[0] and "y" in vehicles[0]

    client.post("/api/simulation/stop")
