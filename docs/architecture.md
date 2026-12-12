# System Architecture — AI_Traffic

## 1. Overview

`AI_Traffic` is a modular, zero-cost intelligent traffic signal synchronization system built around **SUMO**, **TraCI**, **MiniSom**, **FastAPI**, **SQLite**, and **Streamlit**. Instead of running intersections independently on fixed timers, the system coordinates four consecutive signalized junctions (`J1 → J2 → J3 → J4`) using real-time vehicle telemetry, congestion-aware arrival prediction, SOM traffic regime clustering, and downstream anti-spillback gating.

## 2. Layered Architecture

```text
Layer 1: Simulation & Data Collection (SUMO + TraCI Subscriptions)
    ├── 4-intersection corridor (W0 - J1 - J2 - J3 - J4 - E5)
    ├── Variable inter-intersection spacing: 250m / 300m / 380m / 280m / 250m
    └── Pedestrian crossings & multi-class vehicles (car, suv, truck)
            │
            ▼
Layer 2: Macroscopic Traffic Analysis Engine (`traffic_analysis.py`)
    └── Vehicle count, average speed, density (veh/km), halting queue, occupancy, flow, downstream capacity
            │
            ▼
Layer 3: Unsupervised Traffic Pattern Clustering (`som_model.py`)
    └── 6×6 MiniSom + severity-ranked KMeans mapping -> Low / Medium / High / Severe Congestion
            │
            ▼
Layer 4: Predictive Vehicle & Platoon Arrival (`arrival_prediction.py`)
    └── Kinematics + EWMA speed history + occupancy damping + queue-dissipation delay + zero-speed floor
            │
            ▼
Layer 5: Explainable Signal Decision Engine & Safe Controller (`signal_optimizer.py`, `phase_manager.py`, `safety_manager.py`)
    ├── 8-phase NEMA-style cycle with pedestrian green, pedestrian clearance, yellow, and all-red
    ├── Predictive Green-Wave pre-opening (triggered transition_lead_time before platoon ETA)
    ├── Downstream spillback gating (halts arterial green when exit occupancy >= 80%)
    └── Abstract `SignalPolicy` interface ready for future Reinforcement Learning integration
            │
            ▼
Layer 6: Persistence, API & Visualization (`db.py`, `api.py`, `dashboard/app.py`)
    ├── SQLite (WAL mode) storing run summaries, telemetry, decision rationales, and evaluations
    ├── FastAPI REST backend with Pydantic validation
    └── 7-page Streamlit Control Center
            │
            ▼
Layer 7: Scientific Evaluation (`evaluation/`)
    └── Identical network, routes, demand, duration, and seed across Mode A (Fixed-Time) vs. Mode B (AI)
```

## 3. Signal Phase & Safety State Machine

Every junction `J1..J4` has 18 controlled signal links (14 vehicle movements + 4 pedestrian crossings). All transitions pass through `PhaseManager` and `SafetyManager`:

| Phase | Name | Duration | Description |
| :--- | :--- | :--- | :--- |
| 0 | `MAIN_GREEN` | Adaptive `10s–55s` | East-West arterial green + parallel E-W pedestrian walk |
| 1 | `MAIN_PED_CLEAR` | Fixed `5s` | Arterial green continues while E-W pedestrian crossings clear |
| 2 | `MAIN_YELLOW` | Fixed `3s` | Arterial yellow clearance |
| 3 | `ALL_RED_TO_CROSS` | Fixed `2s` | All-red intersection clearance |
| 4 | `CROSS_GREEN` | Adaptive `10s–28s` | North-South cross-street green + parallel N-S pedestrian walk |
| 5 | `CROSS_PED_CLEAR` | Fixed `5s` | Cross-street green while N-S pedestrian crossings clear |
| 6 | `CROSS_YELLOW` | Fixed `3s` | Cross-street yellow clearance |
| 7 | `ALL_RED_TO_MAIN` | Fixed `2s` | All-red intersection clearance |

Total transition lead time from Cross Green to Main Green is `5 + 3 + 2 = 10s`. When an approaching arterial platoon is predicted to arrive within `transition_lead_time + 2.5s` and downstream capacity is healthy, `AdaptiveGreenWavePolicy` triggers `PREOPEN_GREEN_WAVE` so Main Arterial opens right as the platoon reaches the stop bar.

## 4. Optional Computer Vision Extension (`app/vision/`)

`YOLOVehicleDetector` (Ultralytics YOLO) and `VehicleTracker` (centroid tracking + calibrated speed estimation) process recorded video files or webcam feeds independently of SUMO. The core simulation and backend never require external camera access.
