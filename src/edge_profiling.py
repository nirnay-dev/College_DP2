"""Stage 6: Edge deployment profiling (latency, memory footprint, XAI latency vs Table 5.1 targets)."""

import io
import pickle
import time
import tracemalloc
import warnings
import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src.config import FEATURE_NAMES, FIGURES_DIR, N_CLASSES, RANDOM_STATE, STRESS_LABELS, TABLES_DIR, TARGET_NAME, get_model_specs


def run_edge_profiling(df: pd.DataFrame, benchmark_df: pd.DataFrame) -> dict:
    """Measure training time, single-sample inference latency, XAI latency, and memory footprint."""
    X = df[FEATURE_NAMES].values.astype(float)
    y = df[TARGET_NAME].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    f1_lookup = dict(zip(benchmark_df["Model"], benchmark_df["Macro_F1"]))
    specs = get_model_specs()
    rows = []

    lime_exp = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train,
        feature_names=FEATURE_NAMES,
        class_names=[STRESS_LABELS[i] for i in range(N_CLASSES)],
        mode="classification",
        random_state=RANDOM_STATE,
    )

    for m_name, (est, _) in specs.items():
        clf = clone(est)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        # Serialized footprint (KB / MB)
        buf = io.BytesIO()
        pickle.dump(clf, buf)
        model_kb = len(buf.getvalue()) / 1024.0
        model_mb = model_kb / 1024.0

        # Single-instance inference latency (averaged over 500 calls)
        sample = X_test[:1]
        t_start = time.perf_counter()
        for _ in range(500):
            _ = clf.predict(sample)
        infer_ms = ((time.perf_counter() - t_start) / 500.0) * 1000.0

        # Peak RAM allocation during inference (MB)
        tracemalloc.start()
        _ = clf.predict_proba(X_test)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_ram_mb = peak_bytes / (1024.0 * 1024.0)

        # SHAP generation latency (TreeExplainer for tree models; N/A for non-tree fast check)
        shap_ms = np.nan
        if m_name in ["Random Forest", "Extra Trees", "XGBoost", "LightGBM"]:
            exp = shap.TreeExplainer(clf)
            t_s = time.perf_counter()
            for _ in range(50):
                _ = exp.shap_values(sample)
            shap_ms = ((time.perf_counter() - t_s) / 50.0) * 1000.0

        # LIME single-instance latency (5 runs)
        t_l = time.perf_counter()
        for _ in range(5):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ = lime_exp.explain_instance(sample[0], clf.predict_proba, num_features=8, num_samples=500)
        lime_ms = ((time.perf_counter() - t_l) / 5.0) * 1000.0

        f1_pct = f1_lookup.get(m_name, np.nan) * 100.0
        rows.append({
            "Model": m_name,
            "Nested_CV_Macro_F1_Pct": round(f1_pct, 2),
            "Train_Time_s": round(train_time_s, 4),
            "Inference_Latency_ms": round(infer_ms, 4),
            "Model_Size_KB": round(model_kb, 2),
            "Model_Size_MB": round(model_mb, 4),
            "Peak_Inference_RAM_MB": round(peak_ram_mb, 4),
            "SHAP_Latency_ms": round(shap_ms, 3) if not np.isnan(shap_ms) else None,
            "LIME_Latency_ms": round(lime_ms, 2),
            "Meets_F1_Optimal_gt96.5": bool(f1_pct > 96.5),
            "Meets_SHAP_Optimal_lt150ms": (bool(shap_ms < 150.0) if not np.isnan(shap_ms) else None),
            "Meets_RAM_Optimal_lt15MB": bool(model_mb < 15.0 and peak_ram_mb < 15.0),
        })

    edge_df = pd.DataFrame(rows)
    edge_df.to_csv(TABLES_DIR / "table12_edge_profiling_and_targets.csv", index=False)

    # Figure 10: Edge Latency & Model Footprint
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=300)
    axes[0].barh(edge_df["Model"], edge_df["Inference_Latency_ms"], color="#3182ce", edgecolor="#1a365d")
    axes[0].set_xlim(0, float(edge_df["Inference_Latency_ms"].max()) * 1.25)
    axes[0].set_xlabel("Single-Sample Inference Latency (ms)")
    axes[0].set_title("(a) Edge Inference Latency (lower is faster)", fontweight="bold")
    for i, v in enumerate(edge_df["Inference_Latency_ms"]):
        axes[0].text(v + 0.02, i, f"{v:.3f} ms", va="center", fontsize=8.5)

    tree_df = edge_df.dropna(subset=["SHAP_Latency_ms"])
    axes[1].barh(tree_df["Model"], tree_df["SHAP_Latency_ms"], color="#38a169", edgecolor="#22543d", label="TreeSHAP Latency")
    axes[1].axvline(150.0, color="#2f855a", linestyle="--", label="Optimal Target (<150 ms)")
    axes[1].set_xlabel("SHAP Explanation Latency per Instance (ms)")
    axes[1].set_title("(b) TreeSHAP Latency vs. Table 5.1 Optimal Target (<150 ms)", fontweight="bold")
    for i, v in enumerate(tree_df["SHAP_Latency_ms"]):
        axes[1].text(v + 0.2, i, f"{v:.2f} ms", va="center", fontsize=8.5)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig10_edge_profiling_latency_footprint.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {"edge_df": edge_df}
