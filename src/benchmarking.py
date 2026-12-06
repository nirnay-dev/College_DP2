"""Stage 2: Leakage-controlled Nested Stratified CV benchmarking, Bootstrap CIs, and Calibration."""

import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import (
    FEATURE_NAMES,
    FIGURES_DIR,
    N_CLASSES,
    RANDOM_STATE,
    TABLES_DIR,
    TARGET_NAME,
    get_model_specs,
)


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multi-class Brier score (mean squared error across one-hot probability vectors)."""
    y_onehot = np.eye(N_CLASSES)[y_true]
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        in_bin = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if i == 0:
            in_bin = (confidences >= bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if np.any(in_bin):
            ece += (np.sum(in_bin) / n) * abs(np.mean(accuracies[in_bin]) - np.mean(confidences[in_bin]))
    return float(ece)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric_fn, n_boot: int = 1000) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval on OOF predictions."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    scores = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[b] = metric_fn(y_true[idx], y_pred[idx])
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def run_nested_cv_benchmark(df: pd.DataFrame) -> dict:
    """Run 5x3 Nested Stratified CV across all models with OOF calibration & CIs."""
    X = df[FEATURE_NAMES].values
    y = df[TARGET_NAME].values

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE + 1)

    model_specs = get_model_specs()
    results_rows = []
    oof_store = {}

    for name, (estimator, param_grid) in model_specs.items():
        oof_preds = np.zeros(len(y), dtype=int)
        oof_probs = np.zeros((len(y), N_CLASSES), dtype=float)
        best_params_list = []

        for train_idx, test_idx in outer_cv.split(X, y):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gs = GridSearchCV(
                    clone(estimator),
                    param_grid=param_grid,
                    cv=inner_cv,
                    scoring="f1_macro",
                    n_jobs=1,
                )
                gs.fit(X[train_idx], y[train_idx])
                best_est = gs.best_estimator_
                best_params_list.append(gs.best_params_)
                oof_preds[test_idx] = best_est.predict(X[test_idx])
                oof_probs[test_idx] = best_est.predict_proba(X[test_idx])

        acc = accuracy_score(y, oof_preds)
        bal_acc = balanced_accuracy_score(y, oof_preds)
        prec_m = precision_score(y, oof_preds, average="macro", zero_division=0)
        rec_m = recall_score(y, oof_preds, average="macro", zero_division=0)
        f1_m = f1_score(y, oof_preds, average="macro", zero_division=0)
        f1_w = f1_score(y, oof_preds, average="weighted", zero_division=0)
        auc_ovr = roc_auc_score(y, oof_probs, multi_class="ovr", average="macro")
        ll = log_loss(y, oof_probs)
        brier = multiclass_brier_score(y, oof_probs)
        ece = expected_calibration_error(y, oof_probs)

        acc_lo, acc_hi = bootstrap_ci(y, oof_preds, accuracy_score)
        f1_lo, f1_hi = bootstrap_ci(y, oof_preds, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0))

        oof_store[name] = {
            "preds": oof_preds,
            "probs": oof_probs,
            "best_params_per_fold": best_params_list,
        }
        results_rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Accuracy_95CI": f"[{acc_lo:.4f}, {acc_hi:.4f}]",
            "Balanced_Acc": round(bal_acc, 4),
            "Macro_Precision": round(prec_m, 4),
            "Macro_Recall": round(rec_m, 4),
            "Macro_F1": round(f1_m, 4),
            "Macro_F1_95CI": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
            "Weighted_F1": round(f1_w, 4),
            "ROC_AUC_OvR": round(auc_ovr, 4),
            "Log_Loss": round(ll, 4),
            "Brier_Score": round(brier, 4),
            "ECE_10bin": round(ece, 4),
        })

    bench_df = pd.DataFrame(results_rows).sort_values(by=["Macro_F1", "Log_Loss"], ascending=[False, True])
    bench_df.to_csv(TABLES_DIR / "table4_nested_cv_benchmark.csv", index=False)

    # Calibration comparison (Uncalibrated vs. Sigmoid vs. Isotonic) for top models
    cal_models = ["XGBoost", "Random Forest", "LightGBM", "SVM (RBF)", "MLP"]
    cal_rows = []
    cal_curves = {}
    for m_name in cal_models:
        base_est, grid = model_specs[m_name]
        # Uncalibrated OOF already computed
        probs_uncal = oof_store[m_name]["probs"]
        cal_rows.append({
            "Model": m_name,
            "Calibration": "Uncalibrated",
            "Log_Loss": round(log_loss(y, probs_uncal), 4),
            "Brier_Score": round(multiclass_brier_score(y, probs_uncal), 4),
            "ECE_10bin": round(expected_calibration_error(y, probs_uncal), 4),
        })
        if m_name == "XGBoost":
            cal_curves["XGBoost (Uncalibrated)"] = probs_uncal

        for method in ["sigmoid", "isotonic"]:
            oof_cal_probs = np.zeros((len(y), N_CLASSES), dtype=float)
            for train_idx, test_idx in outer_cv.split(X, y):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gs = GridSearchCV(clone(base_est), grid, cv=inner_cv, scoring="f1_macro", n_jobs=1)
                    gs.fit(X[train_idx], y[train_idx])
                    cal_clf = CalibratedClassifierCV(gs.best_estimator_, method=method, cv=3)
                    cal_clf.fit(X[train_idx], y[train_idx])
                    oof_cal_probs[test_idx] = cal_clf.predict_proba(X[test_idx])
            cal_rows.append({
                "Model": m_name,
                "Calibration": method.capitalize(),
                "Log_Loss": round(log_loss(y, oof_cal_probs), 4),
                "Brier_Score": round(multiclass_brier_score(y, oof_cal_probs), 4),
                "ECE_10bin": round(expected_calibration_error(y, oof_cal_probs), 4),
            })
            if m_name == "XGBoost":
                cal_curves[f"XGBoost ({method.capitalize()})"] = oof_cal_probs

    pd.DataFrame(cal_rows).to_csv(TABLES_DIR / "table5_calibration_comparison.csv", index=False)

    # Figure 2: Benchmark comparison (Macro-F1 + Log Loss + ECE)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)
    plot_df = bench_df.sort_values("Macro_F1", ascending=True)

    axes[0].barh(plot_df["Model"], plot_df["Macro_F1"] * 100, color="#2b6cb0", edgecolor="#1a365d")
    axes[0].axvline(92.0, color="#dd6b20", linestyle="--", linewidth=1.2, label="Min Target (92.0%)")
    axes[0].axvline(96.5, color="#2f855a", linestyle="--", linewidth=1.2, label="Optimal Target (96.5%)")
    axes[0].set_xlim(85, 101)
    axes[0].set_xlabel("Macro-F1 (%)")
    axes[0].set_title("(a) Nested CV Macro-F1", fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    for idx, val in enumerate(plot_df["Macro_F1"] * 100):
        axes[0].text(val - 0.3, idx, f"{val:.2f}%", va="center", ha="right", color="white", fontsize=8, fontweight="bold")

    axes[1].barh(plot_df["Model"], plot_df["Log_Loss"], color="#805ad5", edgecolor="#44337a")
    axes[1].set_xlabel("Multi-Class Log Loss (lower is better)")
    axes[1].set_title("(b) Probabilistic Log Loss", fontweight="bold")
    for idx, val in enumerate(plot_df["Log_Loss"]):
        axes[1].text(val + 0.005, idx, f"{val:.4f}", va="center", fontsize=8)

    axes[2].barh(plot_df["Model"], plot_df["ECE_10bin"], color="#38a169", edgecolor="#22543d")
    axes[2].set_xlabel("Expected Calibration Error (ECE)")
    axes[2].set_title("(c) Calibration Error (10-bin ECE)", fontweight="bold")
    for idx, val in enumerate(plot_df["ECE_10bin"]):
        axes[2].text(val + 0.002, idx, f"{val:.4f}", va="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_model_benchmark_comparison.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 3: Confusion matrices (LR vs XGBoost) + Reliability curves
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    for ax, m_name, title in [
        (axes[0], "Logistic Regression", "(a) Baseline: Logistic Regression CM"),
        (axes[1], "XGBoost", "(b) Proposed Ensemble: XGBoost CM"),
    ]:
        cm = confusion_matrix(y, oof_store[m_name]["preds"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_xlabel("Predicted Stress Level")
        ax.set_ylabel("True Stress Level")
        ax.set_title(title, fontweight="bold")

    # Reliability diagram (one-vs-rest micro/top-confidence style: max predicted prob vs accuracy, plus class 4 OvR)
    ax_cal = axes[2]
    ax_cal.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    for label, probs in cal_curves.items():
        # Class 4 (High Stress) OvR reliability
        prob_pos = probs[:, 4]
        frac_pos, mean_pred = calibration_curve((y == 4).astype(int), prob_pos, n_bins=8, strategy="uniform")
        ax_cal.plot(mean_pred, frac_pos, marker="o", label=label)
    ax_cal.set_xlabel("Mean Predicted Probability (High Stress Class 4)")
    ax_cal.set_ylabel("Observed Fraction of Positives")
    ax_cal.set_title("(c) Probability Calibration Curve (Class 4)", fontweight="bold")
    ax_cal.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_confusion_matrices_and_calibration.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {"benchmark_df": bench_df, "oof_store": oof_store}
