"""Stage 4: Multi-method XAI (SHAP, LIME, Permutation Importance), stability, and feature ablation."""

import warnings
import lightgbm as lgb
import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
import xgboost as xgb

from src.config import FEATURE_NAMES, FIGURES_DIR, N_CLASSES, RANDOM_STATE, SHORT_LABELS, STRESS_LABELS, TABLES_DIR, TARGET_NAME


def _to_3d_shap(shap_vals, n_samples: int, n_features: int) -> np.ndarray:
    """Normalize SHAP output across versions into shape (n_samples, n_features, n_classes)."""
    if isinstance(shap_vals, list):
        arr = np.stack(shap_vals, axis=-1)
    else:
        arr = np.asarray(shap_vals)
    if arr.shape != (n_samples, n_features, N_CLASSES):
        raise ValueError(f"Unexpected SHAP shape {arr.shape}, expected {(n_samples, n_features, N_CLASSES)}")
    return arr


def run_xai_and_ablation(df: pd.DataFrame) -> dict:
    """Run SHAP, LIME, Permutation Importance, fold stability, and clean/noisy feature ablation."""
    X_df = df[FEATURE_NAMES].copy()
    y = df[TARGET_NAME].values
    readable_cols = [SHORT_LABELS[c] for c in FEATURE_NAMES]

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    xgb_model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rf_model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1)
    lgb_model = lgb.LGBMClassifier(
        objective="multiclass", num_class=N_CLASSES, n_estimators=100, random_state=RANDOM_STATE, verbose=-1, n_jobs=1
    )

    xgb_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)
    lgb_model.fit(X_train, y_train)

    # 1. Global & class-wise SHAP for XGBoost, RF, LightGBM
    xgb_exp = shap.TreeExplainer(xgb_model)
    rf_exp = shap.TreeExplainer(rf_model)
    lgb_exp = shap.TreeExplainer(lgb_model)

    xgb_shap_3d = _to_3d_shap(xgb_exp.shap_values(X_test), len(X_test), len(FEATURE_NAMES))
    rf_shap_3d = _to_3d_shap(rf_exp.shap_values(X_test), len(X_test), len(FEATURE_NAMES))
    lgb_shap_3d = _to_3d_shap(lgb_exp.shap_values(X_test), len(X_test), len(FEATURE_NAMES))

    # Mean |SHAP| per feature & per class
    xgb_global = np.mean(np.abs(xgb_shap_3d), axis=(0, 2))
    rf_global = np.mean(np.abs(rf_shap_3d), axis=(0, 2))
    lgb_global = np.mean(np.abs(lgb_shap_3d), axis=(0, 2))
    xgb_classwise = np.mean(np.abs(xgb_shap_3d), axis=0)  # (n_features, n_classes)

    # Permutation importance on X_test
    perm = permutation_importance(xgb_model, X_test, y_test, n_repeats=30, random_state=RANDOM_STATE, scoring="f1_macro")

    imp_df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "Readable_Label": readable_cols,
        "XGB_Mean_Abs_SHAP": np.round(xgb_global, 5),
        "RF_Mean_Abs_SHAP": np.round(rf_global, 5),
        "LGBM_Mean_Abs_SHAP": np.round(lgb_global, 5),
        "XGB_Perm_Importance": np.round(perm.importances_mean, 5),
        "XGB_Perm_Std": np.round(perm.importances_std, 5),
    })
    for c in range(N_CLASSES):
        imp_df[f"XGB_SHAP_Class_{c}"] = np.round(xgb_classwise[:, c], 5)
    imp_df = imp_df.sort_values("XGB_Mean_Abs_SHAP", ascending=False)
    imp_df.to_csv(TABLES_DIR / "table8_xai_feature_importance_comparison.csv", index=False)

    # Cross-model rank agreement
    rho_xgb_rf = float(spearmanr(xgb_global, rf_global).statistic)
    rho_xgb_lgb = float(spearmanr(xgb_global, lgb_global).statistic)
    rho_xgb_perm = float(spearmanr(xgb_global, perm.importances_mean).statistic)

    # 2. Fold-to-fold SHAP rank stability across 5 Stratified CV folds
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_shap_vecs = []
    for tr, te in cv.split(X_df, y):
        m = clone(xgb_model).fit(X_df.iloc[tr], y[tr])
        sv = _to_3d_shap(shap.TreeExplainer(m).shap_values(X_df.iloc[te]), len(te), len(FEATURE_NAMES))
        fold_shap_vecs.append(np.mean(np.abs(sv), axis=(0, 2)))

    pairwise_rhos = []
    for i in range(len(fold_shap_vecs)):
        for j in range(i + 1, len(fold_shap_vecs)):
            pairwise_rhos.append(float(spearmanr(fold_shap_vecs[i], fold_shap_vecs[j]).statistic))
    mean_fold_rho = float(np.mean(pairwise_rhos))
    min_fold_rho = float(np.min(pairwise_rhos))

    # Figure 5: Global + Class-wise SHAP & Cross-Model Comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), dpi=300)
    ord_idx = np.argsort(xgb_global)
    y_pos = np.arange(len(FEATURE_NAMES))
    colors_cls = ["#2b6cb0", "#38a169", "#d69e2e", "#dd6b20", "#c53030"]

    left = np.zeros(len(FEATURE_NAMES))
    for c in range(N_CLASSES):
        vals = xgb_classwise[ord_idx, c]
        axes[0].barh(y_pos, vals, left=left, color=colors_cls[c], label=STRESS_LABELS[c])
        left += vals
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([readable_cols[i] for i in ord_idx])
    axes[0].set_xlabel("Mean |SHAP Value| (Class-Aggregated)")
    axes[0].set_title("(a) XGBoost Class-Wise SHAP Feature Attribution", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")

    # Normalized importance comparison across XGBoost SHAP, RF SHAP, LightGBM SHAP
    norm = lambda v: v / np.sum(v) if np.sum(v) > 0 else v
    w = 0.25
    axes[1].barh(y_pos - w, norm(xgb_global)[ord_idx] * 100, height=w, color="#2b6cb0", label=f"XGBoost SHAP")
    axes[1].barh(y_pos, norm(rf_global)[ord_idx] * 100, height=w, color="#38a169", label=f"RF SHAP (ρ={rho_xgb_rf:.2f})")
    axes[1].barh(y_pos + w, norm(lgb_global)[ord_idx] * 100, height=w, color="#805ad5", label=f"LGBM SHAP (ρ={rho_xgb_lgb:.2f})")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([readable_cols[i] for i in ord_idx])
    axes[1].set_xlabel("Normalized Attribution Share (%)")
    axes[1].set_title(f"(b) Cross-Model SHAP Agreement (5-Fold Stability ρ={mean_fold_rho:.3f})", fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_shap_global_and_classwise.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 6: Class 4 Beeswarm + Local Waterfall for a High-Stress instance
    X_test_readable = X_test.copy()
    X_test_readable.columns = readable_cols
    high_stress_positions = np.where(y_test == 4)[0]
    sample_pos = int(high_stress_positions[0])

    fig = plt.figure(figsize=(9.5, 10.5), dpi=300)
    plt.subplot(2, 1, 1)
    shap.summary_plot(xgb_shap_3d[:, :, 4], X_test_readable, show=False, plot_size=None)
    plt.title("(a) SHAP Beeswarm — High Stress (Class 4)", fontweight="bold", pad=10)

    plt.subplot(2, 1, 2)
    base_val = xgb_exp.expected_value[4] if isinstance(xgb_exp.expected_value, (list, np.ndarray)) else xgb_exp.expected_value
    exp_obj = shap.Explanation(
        values=xgb_shap_3d[sample_pos, :, 4],
        base_values=float(base_val),
        data=X_test_readable.iloc[sample_pos].values,
        feature_names=readable_cols,
    )
    shap.plots.waterfall(exp_obj, show=False)
    plt.title(f"(b) Local SHAP Waterfall (Test Sample #{sample_pos}, True=4)", fontweight="bold", pad=12)

    plt.subplots_adjust(hspace=0.45)
    fig.savefig(FIGURES_DIR / "fig6_shap_beeswarm_and_waterfall.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # 3. LIME Local Explanations on 3 representative test samples (Class 1, Class 2/3 borderline, Class 4)
    lime_exp = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=readable_cols,
        class_names=[STRESS_LABELS[i] for i in range(N_CLASSES)],
        mode="classification",
        random_state=RANDOM_STATE,
    )
    rep_indices = []
    for target_cls in [1, 2, 4]:
        idx_candidates = np.where(y_test == target_cls)[0]
        rep_indices.append(int(idx_candidates[0]))

    lime_rows = []
    lime_plot_data = None
    for rank_i, pos in enumerate(rep_indices):
        inst = X_test.iloc[pos].values
        pred_cls = int(xgb_model.predict(X_test.iloc[[pos]])[0])
        pred_prob = float(np.max(xgb_model.predict_proba(X_test.iloc[[pos]])[0]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exp = lime_exp.explain_instance(inst, lambda arr: xgb_model.predict_proba(pd.DataFrame(arr, columns=FEATURE_NAMES)), num_features=8, labels=(pred_cls,))
        rules = exp.as_list(label=pred_cls)
        if rank_i == 2:
            lime_plot_data = (pos, pred_cls, pred_prob, rules)
        top_drivers = "; ".join([f"{feat_rule} ({wt:+.3f})" for feat_rule, wt in rules[:3]])
        lime_rows.append({
            "Test_Index": pos,
            "True_Class": int(y_test[pos]),
            "Predicted_Class": pred_cls,
            "Confidence": round(pred_prob, 4),
            "Top_3_LIME_Drivers": top_drivers,
            "Natural_Language_Alert": f"Predicted {STRESS_LABELS[pred_cls]} (p={pred_prob:.2f}) driven primarily by: {rules[0][0]} and {rules[1][0]}.",
        })
    pd.DataFrame(lime_rows).to_csv(TABLES_DIR / "table9_lime_local_explanations.csv", index=False)

    # Figure 7: Fold-to-fold SHAP stability & LIME local bar chart
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=300)
    fold_mat = np.array(fold_shap_vecs)
    fold_means = fold_mat.mean(axis=0)[ord_idx]
    fold_stds = fold_mat.std(axis=0)[ord_idx]
    axes[0].barh(y_pos, fold_means, xerr=fold_stds, color="#2c7a7b", capsize=4, edgecolor="#234e52")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([readable_cols[i] for i in ord_idx])
    axes[0].set_xlabel("Mean |SHAP| ± SD across 5 CV Folds")
    axes[0].set_title(f"(a) SHAP Attribution Stability (Mean Pairwise ρ={mean_fold_rho:.3f})", fontweight="bold")

    pos, pred_cls, pred_prob, rules = lime_plot_data
    rules_rev = list(reversed(rules))
    r_labels = [r[0] for r in rules_rev]
    r_vals = [r[1] for r in rules_rev]
    r_colors = ["#c53030" if v > 0 else "#2b6cb0" for v in r_vals]
    axes[1].barh(range(len(r_labels)), r_vals, color=r_colors)
    axes[1].set_yticks(range(len(r_labels)))
    axes[1].set_yticklabels(r_labels, fontsize=8.5)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("LIME Local Linear Weight")
    axes[1].set_title(f"(b) LIME Local Explanation (Sample #{pos}, Pred={STRESS_LABELS[pred_cls]})", fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_xai_stability_and_lime.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # 4. Feature Ablation (Single-feature, LOFO, Top-k Clean vs. Noisy alpha=0.5)
    ablation_rows = []
    ranked_feats = imp_df["Feature"].tolist()

    def eval_subset(feat_subset, noise_alpha=0.0):
        accs, f1s = [], []
        X_sub = df[feat_subset].values.astype(float)
        for fold_i, (tr, te) in enumerate(cv.split(X_sub, y)):
            m = clone(xgb_model).fit(X_sub[tr], y[tr])
            X_te_eval = X_sub[te].copy()
            if noise_alpha > 0.0:
                rng = np.random.default_rng(RANDOM_STATE + fold_i)
                feat_std = np.std(X_sub[tr], axis=0, ddof=0)
                X_te_eval = X_te_eval + rng.normal(0.0, noise_alpha * feat_std, size=X_te_eval.shape)
            p = m.predict(X_te_eval)
            accs.append(accuracy_score(y[te], p))
            f1s.append(f1_score(y[te], p, average="macro", zero_division=0))
        return float(np.mean(accs)), float(np.mean(f1s))

    # Single feature
    for feat in ranked_feats:
        acc_c, f1_c = eval_subset([feat], 0.0)
        acc_n, f1_n = eval_subset([feat], 0.5)
        ablation_rows.append({
            "Experiment": "Single Feature Only",
            "Feature_Set": SHORT_LABELS[feat],
            "Num_Features": 1,
            "Clean_Accuracy": round(acc_c, 4),
            "Clean_Macro_F1": round(f1_c, 4),
            "Noisy_a0.5_Accuracy": round(acc_n, 4),
            "Noisy_a0.5_Macro_F1": round(f1_n, 4),
        })

    # Leave-one-feature-out (LOFO)
    for feat in ranked_feats:
        sub = [f for f in FEATURE_NAMES if f != feat]
        acc_c, f1_c = eval_subset(sub, 0.0)
        acc_n, f1_n = eval_subset(sub, 0.5)
        ablation_rows.append({
            "Experiment": "Leave-One-Out (LOFO)",
            "Feature_Set": f"All except {SHORT_LABELS[feat]}",
            "Num_Features": len(sub),
            "Clean_Accuracy": round(acc_c, 4),
            "Clean_Macro_F1": round(f1_c, 4),
            "Noisy_a0.5_Accuracy": round(acc_n, 4),
            "Noisy_a0.5_Macro_F1": round(f1_n, 4),
        })

    # Progressive Top-k
    for k in [1, 2, 3, 4, 6, 8]:
        sub = ranked_feats[:k]
        acc_c, f1_c = eval_subset(sub, 0.0)
        acc_n, f1_n = eval_subset(sub, 0.5)
        ablation_rows.append({
            "Experiment": "Top-k Progressive",
            "Feature_Set": f"Top-{k} SHAP features",
            "Num_Features": k,
            "Clean_Accuracy": round(acc_c, 4),
            "Clean_Macro_F1": round(f1_c, 4),
            "Noisy_a0.5_Accuracy": round(acc_n, 4),
            "Noisy_a0.5_Macro_F1": round(f1_n, 4),
        })

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(TABLES_DIR / "table10_feature_ablation.csv", index=False)

    # Figure 8: Top-k Ablation Clean vs Noisy (shows multi-sensor redundancy protects against noise!)
    topk_df = ablation_df[ablation_df["Experiment"] == "Top-k Progressive"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    ax.plot(topk_df["Num_Features"], topk_df["Clean_Macro_F1"] * 100, marker="o", linewidth=2.2, color="#2b6cb0", label="Clean Data (α = 0.0)")
    ax.plot(topk_df["Num_Features"], topk_df["Noisy_a0.5_Macro_F1"] * 100, marker="s", linewidth=2.2, color="#c53030", label="Sensor Noise (α = 0.5σ)")
    ax.set_xticks([1, 2, 3, 4, 6, 8])
    ax.set_xlabel("Number of Top SHAP Features Included (k)")
    ax.set_ylabel("5-Fold CV Macro-F1 (%)")
    ax.set_title("Feature Ablation: Clean Redundancy vs. Multi-Sensor Noise Resilience", fontweight="bold")
    ax.set_ylim(45, 103)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig8_feature_ablation_clean_vs_noisy.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {
        "imp_df": imp_df,
        "ablation_df": ablation_df,
        "rho_xgb_rf": rho_xgb_rf,
        "rho_xgb_lgb": rho_xgb_lgb,
        "rho_xgb_perm": rho_xgb_perm,
        "mean_fold_rho": mean_fold_rho,
        "min_fold_rho": min_fold_rho,
    }
