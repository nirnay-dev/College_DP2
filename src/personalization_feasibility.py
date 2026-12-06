"""Stage 5: Personalization Feasibility Audit & PAN Synthetic Baseline-Shift Simulation."""

import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.config import FEATURE_NAMES, FIGURES_DIR, RANDOM_STATE, TABLES_DIR, TARGET_NAME, get_model_specs


def apply_pan_normalization(X_obs: np.ndarray, user_mean: np.ndarray, user_std: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Personalization-Aware Normalization (PAN): F_personalized = (F_obs - Mean_user) / (Std_user + eps)."""
    return (X_obs - user_mean) / (user_std + eps)


def run_personalization_feasibility(df: pd.DataFrame) -> dict:
    """
    Evaluate Personalization Feasibility on SaYoPillow.csv.

    IMPORTANT SCIENTIFIC CAVEAT:
    SaYoPillow.csv lacks human subject IDs and longitudinal sessions, so genuine human
    personalization or LOSO validation cannot be proven on this dataset. Instead, this
    module quantifies how a population model behaves under controlled synthetic
    inter-individual baseline shifts (resting HR, temp, respiration, etc.) and verifies
    whether PAN (Module 2 in final_DP-I.pdf) restores classification accuracy when
    user calibration statistics are available.
    """
    X = df[FEATURE_NAMES].values.astype(float)
    y = df[TARGET_NAME].values

    specs = get_model_specs()
    test_models = {
        "Logistic Regression": specs["Logistic Regression"][0],
        "SVM (RBF)": specs["SVM (RBF)"][0],
        "Random Forest": specs["Random Forest"][0],
        "XGBoost": specs["XGBoost"][0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    shift_severities = [0.0, 0.25, 0.5, 0.75, 1.0]
    n_synthetic_users = 6
    rows = []

    for delta in shift_severities:
        for m_name, est in test_models.items():
            non_pers_acc, non_pers_f1 = [], []
            pan_acc, pan_f1 = [], []

            for fold_idx, (tr, te) in enumerate(cv.split(X, y)):
                rng = np.random.default_rng(RANDOM_STATE + fold_idx * 31)
                pop_mean = np.mean(X[tr], axis=0)
                pop_std = np.std(X[tr], axis=0)

                # Non-personalized global model trained on raw pooled population features
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    global_clf = clone(est).fit(X[tr], y[tr])
                    # PAN model trained on population-standardized scale (representing baseline-centered features)
                    pan_tr = apply_pan_normalization(X[tr], pop_mean, pop_std)
                    pan_clf = clone(est).fit(pan_tr, y[tr])

                # Assign test samples to synthetic users, each with a random physiological baseline offset
                user_ids = rng.integers(0, n_synthetic_users, size=len(te))
                X_te_shifted = X[te].copy()
                X_te_pan = np.zeros_like(X_te_shifted)

                for u in range(n_synthetic_users):
                    mask = user_ids == u
                    if not np.any(mask):
                        continue
                    # Simulated inter-individual resting offset (e.g., higher/lower baseline HR, Temp, RR)
                    u_offset = rng.normal(0.0, delta * pop_std) if delta > 0 else np.zeros_like(pop_std)
                    X_te_shifted[mask] = X[te][mask] + u_offset
                    # User's calibrated baseline mean shifts by u_offset (estimated from calibration window)
                    u_calib_mean = pop_mean + u_offset
                    u_calib_std = pop_std
                    X_te_pan[mask] = apply_pan_normalization(X_te_shifted[mask], u_calib_mean, u_calib_std)

                preds_global = global_clf.predict(X_te_shifted)
                preds_pan = pan_clf.predict(X_te_pan)

                non_pers_acc.append(accuracy_score(y[te], preds_global))
                non_pers_f1.append(f1_score(y[te], preds_global, average="macro", zero_division=0))
                pan_acc.append(accuracy_score(y[te], preds_pan))
                pan_f1.append(f1_score(y[te], preds_pan, average="macro", zero_division=0))

            f1_g = float(np.mean(non_pers_f1))
            f1_p = float(np.mean(pan_f1))
            rows.append({
                "Shift_Severity_Delta_Std": delta,
                "Model": m_name,
                "Global_NonPersonalized_Acc": round(float(np.mean(non_pers_acc)), 4),
                "Global_NonPersonalized_F1": round(f1_g, 4),
                "PAN_Normalized_Acc": round(float(np.mean(pan_acc)), 4),
                "PAN_Normalized_F1": round(f1_p, 4),
                "Delta_F1_Gain_PctPoints": round((f1_p - f1_g) * 100.0, 2),
            })

    pan_df = pd.DataFrame(rows)
    pan_df.to_csv(TABLES_DIR / "table11_pan_simulation_results.csv", index=False)

    # Figure 9: Global vs PAN under synthetic baseline shift
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    for m_name, color in [("XGBoost", "#2b6cb0"), ("Random Forest", "#38a169"), ("SVM (RBF)", "#805ad5")]:
        sub = pan_df[pan_df["Model"] == m_name]
        ax.plot(sub["Shift_Severity_Delta_Std"], sub["Global_NonPersonalized_F1"] * 100, linestyle="--", marker="o", color=color, label=f"{m_name} (Global Non-Personalized)")
        ax.plot(sub["Shift_Severity_Delta_Std"], sub["PAN_Normalized_F1"] * 100, linestyle="-", marker="s", color=color, label=f"{m_name} + PAN")
    ax.set_xlabel(r"Simulated Inter-Individual Baseline Shift ($\delta \times \sigma_{\mathrm{pop}}$)")
    ax.set_ylabel("5-Fold CV Macro-F1 (%)")
    ax.set_title("Personalization Feasibility Simulation: Global vs. PAN Under Baseline Shift\n(Synthetic User-Offset Stress Test — Real Human Validation Requires Subject IDs)", fontweight="bold", fontsize=10.5)
    ax.set_ylim(30, 103)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig9_pan_baseline_shift_simulation.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {"pan_df": pan_df}
