"""End-to-end publication pipeline for SaYoPillow sleep-based stress prediction."""

import matplotlib
matplotlib.use("Agg")

from src.config import RESULTS_DIR, ensure_output_dirs
from src.data_audit import load_sayopillow, run_data_audit
from src.benchmarking import run_nested_cv_benchmark
from src.robustness import run_robustness_suite
from src.xai_ablation import run_xai_and_ablation
from src.personalization_feasibility import run_personalization_feasibility
from src.edge_profiling import run_edge_profiling


def write_paper_summary(audit_res, bench_res, rob_res, xai_res, pan_res, edge_res) -> None:
    """Compile a structured Markdown report with exact observed metrics for paper insertion."""
    bench_df = bench_res["benchmark_df"]
    noise_df = rob_res["noise_df"]
    miss_df = rob_res["miss_df"]
    imp_df = xai_res["imp_df"]
    ablation_df = xai_res["ablation_df"]
    pan_df = pan_res["pan_df"]
    edge_df = edge_res["edge_df"]

    noise_05 = noise_df[noise_df["Noise_Alpha_Std"] == 0.5][["Model", "Accuracy_Mean", "Macro_F1_Mean", "Macro_F1_Std"]]
    miss_25 = miss_df[miss_df["Missing_Rate"] == 0.25][["Imputer", "Model", "Accuracy_Mean", "Macro_F1_Mean"]]
    topk_df = ablation_df[ablation_df["Experiment"] == "Top-k Progressive"]
    pan_05 = pan_df[pan_df["Shift_Severity_Delta_Std"] == 0.5]

    lines = [
        "# Implementation Results Summary — Sleep-Based Stress Prediction (SaYoPillow)",
        "",
        "## 1. Dataset Provenance & Structural Audit (`table1`–`table3`, `fig1`)",
        f"- **Dataset:** `SaYoPillow.csv` ({audit_res['n_rows']} instances, {audit_res['n_cols']} columns).",
        f"- **Class Balance:** Exact uniform balance across 5 stress levels (`0–4`): `{audit_res['class_counts']}`.",
        "- **Data Quality Issues Resolved:** Duplicate raw header (`sr` repeated at column 0 and column 6) disambiguated to `snoring_rate` and `sleep_hours`; 0 missing values; 0 duplicate rows.",
        "- **Structural Finding:** All 8 features exhibit very strong correlation with `stress_level` (`|r| > 0.95`) and piecewise-disjoint class intervals (see `results/tables/table3_class_feature_ranges.csv`). Consequently, clean population accuracy approaches 100%, motivating nested CV, calibration, sensor noise/missingness stress-testing, attribution stability, and ablation.",
        "- **Personalization Limitation:** No human subject IDs or timestamps exist in `SaYoPillow.csv`; real-world LOSO or human personalization cannot be validated on this file alone.",
        "",
        "## 2. Leakage-Controlled 5×3 Nested Stratified CV Benchmark (`table4`, `fig2`, `fig3`)",
        bench_df.to_markdown(index=False),
        "",
        "## 3. Sensor Noise & Missingness Robustness (`table6`, `table7`, `fig4`)",
        "### Gaussian Sensor Noise (α = 0.5σ)",
        noise_05.to_markdown(index=False),
        "",
        "### MCAR Missingness (25% Missing Sensor Readings) by Imputer",
        miss_25.to_markdown(index=False),
        "",
        "## 4. Multi-Method XAI, Stability & Feature Ablation (`table8`–`table10`, `fig5`–`fig8`)",
        f"- **Cross-Model SHAP Rank Agreement (Spearman ρ):** XGBoost vs. RF = `{xai_res['rho_xgb_rf']:.4f}`, XGBoost vs. LightGBM = `{xai_res['rho_xgb_lgb']:.4f}`, XGBoost SHAP vs. Permutation Importance = `{xai_res['rho_xgb_perm']:.4f}`.",
        f"- **5-Fold XGBoost SHAP Rank Stability:** Mean pairwise Spearman ρ = `{xai_res['mean_fold_rho']:.4f}` (min = `{xai_res['min_fold_rho']:.4f}`).",
        "",
        "### Feature Attribution Comparison",
        imp_df[["Readable_Label", "XGB_Mean_Abs_SHAP", "RF_Mean_Abs_SHAP", "LGBM_Mean_Abs_SHAP", "XGB_Perm_Importance"]].to_markdown(index=False),
        "",
        "### Top-k Feature Ablation (Clean vs. Noisy α = 0.5σ)",
        topk_df[["Feature_Set", "Num_Features", "Clean_Accuracy", "Clean_Macro_F1", "Noisy_a0.5_Accuracy", "Noisy_a0.5_Macro_F1"]].to_markdown(index=False),
        "",
        "## 5. Personalization Feasibility & PAN Baseline-Shift Simulation (`table11`, `fig9`)",
        "> **Caveat:** Synthetic inter-individual offset simulation on `SaYoPillow.csv` (because real subject IDs are absent). Evaluates the PAN formula `F_personalized = (F_obs - Mean_user) / (Std_user + eps)` under controlled baseline shifts.",
        "",
        "### Results at Moderate Inter-Individual Shift (δ = 0.5σ)",
        pan_05.to_markdown(index=False),
        "",
        "## 6. Edge Deployment Profiling vs. Phase 1 Table 5.1 Targets (`table12`, `fig10`)",
        edge_df.to_markdown(index=False),
        "",
        "## 7. Generated Artifacts",
        "- **CSV Tables:** `results/tables/table1_*.csv` through `table12_*.csv`",
        "- **300 DPI Figures:** `results/figures/fig1_*.png` through `fig10_*.png`",
    ]
    (RESULTS_DIR / "PAPER_RESULTS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_output_dirs()
    print("[1/6] Loading and auditing SaYoPillow.csv...")
    df = load_sayopillow()
    audit_res = run_data_audit(df)

    print("[2/6] Running 5x3 Nested Stratified CV benchmark & probability calibration...")
    bench_res = run_nested_cv_benchmark(df)

    print("[3/6] Running Gaussian noise & MCAR missingness/imputation robustness suite...")
    rob_res = run_robustness_suite(df)

    print("[4/6] Running SHAP, LIME, Permutation Importance, stability & feature ablation...")
    xai_res = run_xai_and_ablation(df)

    print("[5/6] Running Personalization Feasibility & PAN baseline-shift simulation...")
    pan_res = run_personalization_feasibility(df)

    print("[6/6] Running Edge Deployment profiling & compiling paper summary...")
    edge_res = run_edge_profiling(df, bench_res["benchmark_df"])
    write_paper_summary(audit_res, bench_res, rob_res, xai_res, pan_res, edge_res)
    print("DONE! Results saved under results/")


if __name__ == "__main__":
    main()
