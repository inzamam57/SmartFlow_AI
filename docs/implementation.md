# Implementation Details & Experimental Results — AI_Traffic

## 1. Implemented Algorithms

### 1.1 Traffic Analysis (`app/algorithms/traffic_analysis.py`)
At every 1.0-second simulation step, `collect_vehicle_telemetry` collects batched TraCI vehicle subscriptions (`VAR_POSITION`, `VAR_SPEED`, `VAR_ACCELERATION`, `VAR_LANE_ID`, `VAR_ROAD_ID`, `VAR_EDGES`, `VAR_ROUTE_INDEX`, `VAR_WAITING_TIME`, `VAR_ACCUMULATED_WAITING_TIME`, `VAR_LANEPOSITION`, `VAR_LENGTH`) and computes per-segment:
- Vehicle count and halting queue length (`speed < 0.5 m/s`)
- Density (`veh / km`), occupancy (`occupied_meters / (edge_length * lanes)`), and macroscopic flow (`q = k * v` in `veh/h`)
- Remaining downstream storage capacity (`downstream_capacity_veh` and `downstream_free_ratio`)

### 1.2 MiniSom Traffic Pattern Clustering (`app/algorithms/som_model.py`)
- **Features**: `[vehicle_count, avg_speed, queue_length, road_occupancy, waiting_time]`
- **Training Data**: `5,480` samples collected directly from SUMO `low`, `medium`, `high`, and `peak` simulations (`data/generated/som_training_data.csv`).
- **Architecture**: `6 × 6` hexagonal/rectangular `MiniSom` grid (`sigma=1.2`, `learning_rate=0.5`, `2,500` iterations, `StandardScaler` preprocessing), followed by `KMeans(k=4)` over the learned neuron weights sorted by composite congestion severity into:
  - `Low Traffic` (`2,482` samples)
  - `Medium Traffic` (`1,452` samples)
  - `High Traffic` (`909` samples)
  - `Severe Congestion` (`637` samples)
- **Measured Quality**: Quantization Error = `0.4312`, Topographic Error = `0.0369`, Silhouette Score = `0.4448`.

### 1.3 Predictive Vehicle Arrival (`app/algorithms/arrival_prediction.py`)
Refines `Distance / Average Speed` with:
- EWMA-smoothed historical segment speed (`alpha = 0.35`)
- Occupancy-based cruise damping (`max(0.25, 1.0 - 0.65 * occupancy)`)
- Short-horizon bounded acceleration projection (`1.5s`)
- Queue dissipation delay (`est_queue * saturation_headway_sec`)
- Zero-speed / stopped-vehicle protection (`min_effective_speed_mps = 2.0 m/s` floor, preventing division-by-zero)
- Group platoon outputs: `first_vehicle_arrival_sec`, `avg_group_arrival_sec`, `last_vehicle_arrival_sec`, `group_size`, and `downstream_free_ratio`.

### 1.4 Adaptive Green-Wave Signal Decision Engine (`app/algorithms/signal_optimizer.py`)
Explainable deterministic control built on an extensible `SignalPolicy` base class (ready for future RL policies):
- **`PREOPEN_GREEN_WAVE`**: While in `CROSS_GREEN`, if an arterial platoon is predicted to arrive within `transition_lead_time + 2.5s` (`12.5s`) and downstream capacity is healthy, triggers clearance (`5s ped clear + 3s yellow + 2s all-red = 10s`) ahead of platoon arrival.
- **`EXTEND_GREEN_WAVE`**: Holds/extends `MAIN_GREEN` (up to `max_green_sec = 55s`) to carry approaching platoons cleanly without splitting.
- **`SPILLBACK_PROTECT`**: Suppresses arterial green once downstream occupancy reaches `80%` (`downstream_free_ratio <= 0.20`).
- **`EARLY_YIELD`**: Yields empty arterial or empty cross-street approaches after `min_green_sec = 10s`.

---

## 2. Paired Baseline vs. AI Evaluation Results (`duration = 600s`, `seed = 42`)

Both Mode A (Traditional Fixed-Time: 30s Main / 20s Cross + clearances) and Mode B (AI Predictive Green-Wave) ran on identical `.net.xml` and `.rou.xml` files (`data/reports/baseline_vs_ai_comparison.csv`).

| Scenario | Avg Wait (Base → AI) | Wait Red. | Avg Travel (Base → AI) | Travel Red. | Max Queue (Base → AI) | Queue Red. | Avg Speed (Base → AI) | Completed (Base / AI) | Throughput (Base → AI) | Tput Inc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **low** | 26.73s → 10.83s | **59.48%** | 130.66s → 109.04s | **16.54%** | 34 → 10 | **70.59%** | 9.19 → 11.05 m/s (+20.25%) | 120 / 120 | 720 → 720 vph | 0.00% |
| **medium** | 41.00s → 15.35s | **62.55%** | 155.59s → 121.21s | **22.10%** | 95 → 26 | **72.63%** | 7.63 → 10.32 m/s (+35.21%) | 250 / 260 | 1500 → 1560 vph | **+4.00%** |
| **high** | 50.50s → 19.92s | **60.56%** | 174.35s → 132.60s | **23.95%** | 143 → 56 | **60.84%** | 7.01 → 9.86 m/s (+40.57%) | 386 / 419 | 2316 → 2514 vph | **+8.55%** |
| **peak** | 62.74s → 28.26s | **54.96%** | 192.09s → 152.16s | **20.79%** | 201 → 103 | **48.76%** | 5.92 → 8.15 m/s (+37.80%) | 468 / 547 | 2808 → 3282 vph | **+16.88%** |
| **uneven** | 48.13s → 12.55s | **73.93%** | 166.06s → 120.02s | **27.72%** | 110 → 27 | **75.45%** | 6.79 → 9.93 m/s (+46.16%) | 309 / 340 | 1854 → 2040 vph | **+10.03%** |

*Note*: In `low` demand, all 120 vehicles complete within 600s under both controllers, yielding `0.00%` throughput change while still cutting waiting time by `59.48%` and max queue by `70.59%`.
