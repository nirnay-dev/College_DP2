"""Stage 3: Sensor noise injection and MCAR missingness + imputation stress testing."""

import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.config import FEATURE_NAMES, FIGURES_DIR, RANDOM_STATE, TABLES_DIR, TARGET_NAME, get_model_specs


def _default_models_for_stress_test():
    """Return fixed tuned-reasonable estimators for reproducible stress testing."""
    specs = get_model_specs()
    chosen = {}
    for name in ["Logistic Regression", "LDA", "SVM (RBF)", "Random Forest", "Extra Trees", "XGBoost", "LightGBM", "MLP"]:
        chosen[name] = specs[name][0]
    return chosen


def run_robustness_suite(df: pd.DataFrame) -> dict:
    """Evaluate Gaussian sensor noise and MCAR missingness with Median/KNN/Iterative imputation."""
    X = df[FEATURE_NAMES].values.astype(float)
    y = df[TARGET_NAME].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = _default_models_for_stress_test()

    # 1. Gaussian Sensor Noise Injection (alpha * feature_std on test fold only)
    noise_levels = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    noise_seeds = [0, 1, 2, 3, 4]
    noise_rows = []

    for alpha in noise_levels:
        per_model_acc = {m: [] for m in models}
        per_model_f1 = {m: [] for m in models}

        for fold_idx, (tr, te) in enumerate(cv.split(X, y)):
            feat_std = np.std(X[tr], axis=0, ddof=0)
            for m_name, est in models.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf = clone(est).fit(X[tr], y[tr])
                for seed in noise_seeds:
                    if alpha == 0.0 and seed > 0:
                        continue
                    rng = np.random.default_rng(RANDOM_STATE + fold_idx * 100 + seed)
                    X_te_noisy = X[te] + rng.normal(0.0, alpha * feat_std, size=X[te].shape)
                    preds = clf.predict(X_te_noisy)
                    per_model_acc[m_name].append(accuracy_score(y[te], preds))
                    per_model_f1[m_name].append(f1_score(y[te], preds, average="macro", zero_division=0))

        for m_name in models:
            noise_rows.append({
                "Noise_Alpha_Std": alpha,
                "Model": m_name,
                "Accuracy_Mean": round(float(np.mean(per_model_acc[m_name])), 4),
                "Accuracy_Std": round(float(np.std(per_model_acc[m_name])), 4),
                "Macro_F1_Mean": round(float(np.mean(per_model_f1[m_name])), 4),
                "Macro_F1_Std": round(float(np.std(per_model_f1[m_name])), 4),
            })

    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(TABLES_DIR / "table6_noise_robustness.csv", index=False)

    # 2. MCAR Missingness + Imputation Benchmark (Median vs KNN vs Iterative)
    miss_rates = [0.0, 0.10, 0.25, 0.40, 0.50]
    imputers = {
        "Median": SimpleImputer(strategy="median"),
        "KNN (k=5)": KNNImputer(n_neighbors=5),
        "Iterative (MICE)": IterativeImputer(random_state=RANDOM_STATE, max_iter=20),
    }
    key_models = ["Logistic Regression", "SVM (RBF)", "Random Forest", "XGBoost", "LightGBM", "MLP"]
    miss_rows = []

    for rate in miss_rates:
        for imp_name, imp_template in imputers.items():
            scores_acc = {m: [] for m in key_models}
            scores_f1 = {m: [] for m in key_models}

            for fold_idx, (tr, te) in enumerate(cv.split(X, y)):
                imp = clone(imp_template)
                imp.fit(X[tr])

                trained = {}
                for m_name in key_models:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        trained[m_name] = clone(models[m_name]).fit(X[tr], y[tr])

                seeds = [0] if rate == 0.0 else [0, 1, 2]
                for seed in seeds:
                    rng = np.random.default_rng(RANDOM_STATE + fold_idx * 50 + seed)
                    X_te_miss = X[te].copy()
                    if rate > 0.0:
                        mask = rng.random(X_te_miss.shape) < rate
                        X_te_miss[mask] = np.nan
                    X_te_imp = imp.transform(X_te_miss)
                    for m_name in key_models:
                        preds = trained[m_name].predict(X_te_imp)
                        scores_acc[m_name].append(accuracy_score(y[te], preds))
                        scores_f1[m_name].append(f1_score(y[te], preds, average="macro", zero_division=0))

            for m_name in key_models:
                miss_rows.append({
                    "Missing_Rate": rate,
                    "Imputer": imp_name,
                    "Model": m_name,
                    "Accuracy_Mean": round(float(np.mean(scores_acc[m_name])), 4),
                    "Macro_F1_Mean": round(float(np.mean(scores_f1[m_name])), 4),
                    "Macro_F1_Std": round(float(np.std(scores_f1[m_name])), 4),
                })

    miss_df = pd.DataFrame(miss_rows)
    miss_df.to_csv(TABLES_DIR / "table7_missingness_imputation_robustness.csv", index=False)

    # Figure 4: Noise degradation + Imputation comparison under missingness
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=300)

    for m_name in ["XGBoost", "Random Forest", "LightGBM", "SVM (RBF)", "MLP", "Logistic Regression"]:
        sub = noise_df[noise_df["Model"] == m_name]
        axes[0].plot(sub["Noise_Alpha_Std"], sub["Macro_F1_Mean"] * 100, marker="o", linewidth=2, label=m_name)
    axes[0].set_title("(a) Sensor Noise Stress Test (Gaussian Perturbation)", fontweight="bold")
    axes[0].set_xlabel(r"Noise Level ($\alpha \times \sigma_{\mathrm{feature}}$)")
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].set_ylim(55, 102)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    for imp_name, style in [("Median", "--"), ("KNN (k=5)", "-."), ("Iterative (MICE)", "-")]:
        sub = miss_df[(miss_df["Model"] == "XGBoost") & (miss_df["Imputer"] == imp_name)]
        axes[1].plot(sub["Missing_Rate"] * 100, sub["Macro_F1_Mean"] * 100, marker="s", linestyle=style, linewidth=2, label=f"XGBoost + {imp_name}")
    sub_rf_knn = miss_df[(miss_df["Model"] == "Random Forest") & (miss_df["Imputer"] == "KNN (k=5)")]
    axes[1].plot(sub_rf_knn["Missing_Rate"] * 100, sub_rf_knn["Macro_F1_Mean"] * 100, marker="^", linestyle=":", linewidth=2, label="RF + KNN (k=5)")
    axes[1].set_title("(b) MCAR Sensor Dropout & Imputation Comparison", fontweight="bold")
    axes[1].set_xlabel("Missing Sensor Readings (%)")
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_ylim(60, 102)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_robustness_noise_and_missingness.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {"noise_df": noise_df, "miss_df": miss_df}
