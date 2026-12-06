# Explainable & Personalization-Aware Sleep-Based Stress Prediction (SaYoPillow)

Reproducible Python experimental framework for benchmarking sleep-based stress classifiers with leakage-controlled Nested Cross-Validation, probability calibration, sensor noise & missingness robustness testing, multi-method XAI (SHAP, LIME, Permutation Importance), feature ablation, PAN baseline-shift simulation, and edge deployment profiling.

## Project Structure

```text
CP-2/
├── SaYoPillow.csv                  # Input dataset (630 rows x 9 cols)
├── requirements.txt                # Exact pinned Python dependencies (Python 3.13.7)
├── run_all.py                      # Master script to run all 6 experimental stages
├── src/
│   ├── config.py                   # Column disambiguation, paths, 8 model grids
│   ├── data_audit.py               # Stage 1: Provenance, EDA, collinearity, ranges
│   ├── benchmarking.py             # Stage 2: 5x3 Nested CV, Bootstrap CIs, calibration
│   ├── robustness.py               # Stage 3: Gaussian noise & MCAR + KNN/MICE imputation
│   ├── xai_ablation.py             # Stage 4: SHAP, LIME, Permutation, stability, ablation
│   ├── personalization_feasibility.py  # Stage 5: Feasibility audit & PAN offset simulation
│   └── edge_profiling.py           # Stage 6: Latency, SHAP speed & memory vs Table 5.1
└── results/
    ├── PAPER_RESULTS_SUMMARY.md    # Auto-generated Markdown tables & findings
    ├── tables/                     # 12 CSV tables (table1..table12)
    └── figures/                    # 10 publication figures @ 300 DPI (fig1..fig10)
```

## Quick Start (Windows PowerShell)

1. Open PowerShell in the project folder:
   ```powershell
   cd "c:\Users\ASUS\Downloads\Nirnay\CP-2"
   ```

2. *(Optional)* Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. Run the complete pipeline:
   ```powershell
   python run_all.py
   ```
   This executes Stages 1–6 sequentially (~4–5 minutes total) and writes all tables, 300 DPI figures, and `results/PAPER_RESULTS_SUMMARY.md`.

## Running Individual Stages

If you only want to re-run one stage after modifying a module:

```powershell
# Stage 1: Data audit & EDA only
python -c "import matplotlib; matplotlib.use('Agg'); from src.config import ensure_output_dirs; from src.data_audit import load_sayopillow, run_data_audit; ensure_output_dirs(); run_data_audit(load_sayopillow())"

# Stage 3: Sensor noise & missingness robustness only
python -c "import matplotlib; matplotlib.use('Agg'); from src.config import ensure_output_dirs; from src.data_audit import load_sayopillow; from src.robustness import run_robustness_suite; ensure_output_dirs(); run_robustness_suite(load_sayopillow())"

# Stage 4: SHAP, LIME, Permutation & Feature Ablation only
python -c "import matplotlib; matplotlib.use('Agg'); from src.config import ensure_output_dirs; from src.data_audit import load_sayopillow; from src.xai_ablation import run_xai_and_ablation; ensure_output_dirs(); run_xai_and_ablation(load_sayopillow())"

# Stage 5: Personalization Feasibility & PAN Simulation only
python -c "import matplotlib; matplotlib.use('Agg'); from src.config import ensure_output_dirs; from src.data_audit import load_sayopillow; from src.personalization_feasibility import run_personalization_feasibility; ensure_output_dirs(); run_personalization_feasibility(load_sayopillow())"
```
