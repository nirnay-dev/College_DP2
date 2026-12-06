"""Stage 1: Dataset loading, provenance checks, EDA, and structural audit."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DATA_PATH,
    FEATURE_NAMES,
    FIGURES_DIR,
    RAW_COLUMN_POSITIONS,
    SHORT_LABELS,
    STRESS_LABELS,
    TABLES_DIR,
    TARGET_NAME,
)


def load_sayopillow() -> pd.DataFrame:
    """Load SaYoPillow.csv with disambiguated column names (fixing duplicate 'sr')."""
    df = pd.read_csv(DATA_PATH)
    if df.shape[1] != len(RAW_COLUMN_POSITIONS):
        raise ValueError(f"Expected {len(RAW_COLUMN_POSITIONS)} columns, got {df.shape[1]}")
    df.columns = RAW_COLUMN_POSITIONS
    df[TARGET_NAME] = df[TARGET_NAME].astype(int)
    return df


def compute_vif(X: pd.DataFrame) -> pd.Series:
    """Compute Variance Inflation Factor for each numeric feature."""
    from sklearn.linear_model import LinearRegression

    vifs = {}
    for col in X.columns:
        other_cols = [c for c in X.columns if c != col]
        r2 = LinearRegression().fit(X[other_cols], X[col]).score(X[other_cols], X[col])
        vifs[col] = float("inf") if r2 >= 0.999999 else 1.0 / (1.0 - r2)
    return pd.Series(vifs)


def run_data_audit(df: pd.DataFrame) -> dict:
    """Audit dataset integrity, class balance, collinearity, and interval separability."""
    raw_header = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
    n_rows, n_cols = df.shape
    n_missing = int(df.isnull().sum().sum())
    n_exact_dups = int(df.duplicated().sum())
    n_feature_dups = int(df[FEATURE_NAMES].duplicated().sum())
    class_counts = df[TARGET_NAME].value_counts().sort_index().to_dict()

    audit_rows = [
        {"Metric": "Total Instances", "Value": str(n_rows)},
        {"Metric": "Total Columns", "Value": str(n_cols)},
        {"Metric": "Raw CSV Header Names", "Value": ", ".join(raw_header)},
        {"Metric": "Duplicate Header Detected", "Value": "Yes ('sr' appears at col 0 and col 6 -> snoring_rate & sleep_hours)"},
        {"Metric": "Missing Values (Total)", "Value": str(n_missing)},
        {"Metric": "Exact Duplicate Rows", "Value": str(n_exact_dups)},
        {"Metric": "Feature-Space Duplicate Rows", "Value": str(n_feature_dups)},
        {"Metric": "Class Distribution (sl 0..4)", "Value": str(class_counts)},
        {"Metric": "Human Subject IDs Present", "Value": "No (literature-derived synthetic/derived dataset)"},
        {"Metric": "Timestamps / Longitudinal Order", "Value": "No"},
    ]
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(TABLES_DIR / "table1_dataset_audit.csv", index=False)

    # Feature statistics + Pearson/Spearman correlations + VIF
    stats = df[FEATURE_NAMES].describe().T[["min", "25%", "50%", "mean", "75%", "max", "std"]]
    stats["pearson_r_with_sl"] = [df[c].corr(df[TARGET_NAME], method="pearson") for c in FEATURE_NAMES]
    stats["spearman_rho_with_sl"] = [df[c].corr(df[TARGET_NAME], method="spearman") for c in FEATURE_NAMES]
    stats["VIF"] = compute_vif(df[FEATURE_NAMES])
    stats.index.name = "feature"
    stats.reset_index().to_csv(TABLES_DIR / "table2_feature_statistics.csv", index=False)

    # Class-wise min/max range table (exposes piecewise-disjoint class intervals)
    range_rows = []
    for feat in FEATURE_NAMES:
        row = {"feature": feat}
        for cls in sorted(df[TARGET_NAME].unique()):
            sub = df.loc[df[TARGET_NAME] == cls, feat]
            row[f"class_{cls}_min"] = round(float(sub.min()), 4)
            row[f"class_{cls}_max"] = round(float(sub.max()), 4)
        range_rows.append(row)
    pd.DataFrame(range_rows).to_csv(TABLES_DIR / "table3_class_feature_ranges.csv", index=False)

    # EDA Figure: Class distribution + Correlation Heatmap + Key Feature Distributions
    fig = plt.figure(figsize=(15, 10), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1.2], hspace=0.35, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    counts = df[TARGET_NAME].value_counts().sort_index()
    bars = ax1.bar([STRESS_LABELS[i] for i in counts.index], counts.values, color="#3b7dd8", edgecolor="#1e3a5f")
    ax1.set_title("(a) Class Distribution (Balanced, N=630)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Sample Count")
    ax1.set_ylim(0, 155)
    ax1.tick_params(axis="x", rotation=20, labelsize=8.5)
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{int(b.get_height())}", ha="center", fontsize=9)

    ax2 = fig.add_subplot(gs[0, 1])
    corr_df = df.rename(columns={**SHORT_LABELS, TARGET_NAME: "Stress (sl)"})
    corr = corr_df.corr(method="pearson")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax2, annot_kws={"size": 7.5})
    ax2.set_title("(b) Feature & Target Pearson Correlation Matrix", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="x", rotation=35, labelsize=8)
    ax2.tick_params(axis="y", labelsize=8)

    ax3 = fig.add_subplot(gs[1, :])
    z_df = (df[FEATURE_NAMES] - df[FEATURE_NAMES].mean()) / df[FEATURE_NAMES].std()
    z_df[TARGET_NAME] = df[TARGET_NAME]
    melted = z_df.melt(id_vars=TARGET_NAME, var_name="Feature", value_name="Z-Score")
    melted["Feature"] = melted["Feature"].map(SHORT_LABELS)
    sns.boxplot(data=melted, x="Feature", y="Z-Score", hue=TARGET_NAME, palette="viridis", ax=ax3, fliersize=2)
    ax3.set_title("(c) Standardized Feature Distributions Across Stress Classes (0–4)", fontsize=11, fontweight="bold")
    ax3.tick_params(axis="x", rotation=20, labelsize=8.5)
    ax3.legend(title="Stress Level", ncol=5, loc="upper right", fontsize=8, title_fontsize=8)

    fig.savefig(FIGURES_DIR / "fig1_eda_correlation_heatmap.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "class_counts": class_counts,
        "max_vif": float(stats["VIF"].replace([np.inf], np.nan).max()),
        "corr_with_sl": stats["pearson_r_with_sl"].to_dict(),
    }
