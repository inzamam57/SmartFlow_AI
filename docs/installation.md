# Installation & Usage Guide — AI_Traffic

## 1. Prerequisites (Zero-Cost Local Stack)

- **Operating System**: Windows 10 / 11 (64-bit)
- **Python**: Python 3.11+
- **SUMO**: Installed directly via PyPI (`eclipse-sumo`, `traci`, `sumolib`) — no manual system installer required.

## 2. Environment Setup

```powershell
cd C:\Users\Asus\OneDrive\Desktop\AI_Traffic
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`app/utils/config.py` automatically resolves `SUMO_HOME` from the installed `eclipse-sumo` package and locates `sumo.exe`, `sumo-gui.exe`, and `netconvert.exe` in `.venv\Scripts\`.

Copy `.env.example` to `.env` if you want to customize simulation duration, ports, or timing thresholds:

```powershell
Copy-Item .env.example .env
```

## 3. Package Licensing Notes

All core dependencies use permissive open-source licenses (`EPL-2.0` for SUMO/TraCI, `MIT` for MiniSom/FastAPI/SQLAlchemy/Pytest, `BSD-3-Clause` for NumPy/Pandas/Scikit-learn, `Apache-2.0` for Streamlit/OpenCV). The optional computer-vision module (`ultralytics`) is licensed under `AGPL-3.0` and is decoupled in `app/vision/`.

## 4. Running the System

### Step 1: Build SUMO Network & Routes
```powershell
.\.venv\Scripts\python.exe -m app.main setup
```

### Step 2: Train MiniSom Traffic Clustering Model
```powershell
.\.venv\Scripts\python.exe -m app.main train-som --duration 240
```

### Step 3: Run a Simulation (Headless or SUMO GUI)
```powershell
# AI Predictive Green-Wave (headless)
.\.venv\Scripts\python.exe -m app.main simulate --mode ai --scenario medium --duration 600

# AI Predictive Green-Wave (visual SUMO GUI)
.\.venv\Scripts\python.exe -m app.main simulate --mode ai --scenario medium --duration 600 --gui
```

### Step 4: Run Baseline vs AI Evaluation
```powershell
.\.venv\Scripts\python.exe -m app.main evaluate --scenarios low medium high peak uneven --duration 600
```

### Step 5: Launch Backend & Dashboard
Open two PowerShell terminals in `AI_Traffic`:

Terminal 1 (FastAPI Backend):
```powershell
.\.venv\Scripts\python.exe -m app.main api
```

Terminal 2 (Streamlit Control Center):
```powershell
.\.venv\Scripts\python.exe -m app.main dashboard
```

Then open `http://localhost:8501` in your browser (API docs available at `http://127.0.0.1:8000/docs`).

## 5. Running Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
