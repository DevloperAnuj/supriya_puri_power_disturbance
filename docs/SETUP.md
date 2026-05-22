# Setup Guide — Power Quality Disturbance Classifier

## Prerequisites

- Python 3.9–3.11
- MATLAB R2023a or later (for MATLAB Engine integration)
- A virtual environment (`.venv/` is pre-created in this repo)

---

## 1. Install Python Dependencies

```bash
# Activate the venv
source .venv/Scripts/activate      # Windows Git Bash / WSL
# or
.venv\Scripts\activate.bat         # Windows CMD

pip install -r requirements.txt
```

---

## 2. Install MATLAB Engine API for Python

The MATLAB Engine for Python must be installed from your local MATLAB installation.

### Locate `matlabroot`

In MATLAB:
```matlab
matlabroot
```
This returns something like `C:\Program Files\MATLAB\R2023a`.

### Install the Engine

```bash
cd "C:\Program Files\MATLAB\R2023a\extern\engines\python"
python setup.py install
```

> **Tip:** Run this inside the same virtual environment you will use for the app.

### Verify

```bash
python -c "import matlab.engine; eng = matlab.engine.start_matlab(); print('MATLAB Engine OK'); eng.quit()"
```

---

## 3. MATLAB Online Fallback

If a local MATLAB license is unavailable:

1. Sign in at https://matlab.mathworks.com
2. Upload the `matlab_functions/` folder to your MATLAB Drive.
3. Run the individual `.m` scripts directly in the MATLAB Online environment to validate signal generation and feature extraction.
4. The Python app will fall back to a **SciPy-based feature extractor** automatically when `matlab.engine` is not importable.

---

## 4. Generate the Dummy Model (first-time setup)

```bash
python python_modules/generate_dummy_model.py
```

This creates `models/pq_classifier_rf.pkl` using synthetic data so the app can run even before real training data is collected.

---

## 5. Run the Streamlit App

```bash
streamlit run main_app.py
```

Open http://localhost:8501 in your browser.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: matlab` | Re-run the `setup.py install` step inside the active venv |
| MATLAB engine hangs on startup | Ensure MATLAB is not already running with a conflicting license |
| `pq_classifier_rf.pkl` not found | Run `python python_modules/generate_dummy_model.py` first |
| Port 8501 in use | `streamlit run main_app.py --server.port 8502` |
