"""Configuration, feature definitions, and model registries for SaYoPillow stress pipeline."""

from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import lightgbm as lgb
import xgboost as xgb

RANDOM_STATE = 42
N_CLASSES = 5

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "SaYoPillow.csv"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# Positional mapping fixes the duplicate 'sr' header in SaYoPillow.csv
RAW_COLUMN_POSITIONS = [
    "snoring_rate",
    "respiration_rate",
    "body_temp_f",
    "limb_movement",
    "blood_oxygen_spo2",
    "eye_movement_rem",
    "sleep_hours",
    "heart_rate",
    "stress_level",
]

FEATURE_NAMES = RAW_COLUMN_POSITIONS[:-1]
TARGET_NAME = "stress_level"

SHORT_LABELS = {
    "snoring_rate": "Snoring (sr)",
    "respiration_rate": "Respiration (rr)",
    "body_temp_f": "Body Temp (t)",
    "limb_movement": "Limb Mov (lm)",
    "blood_oxygen_spo2": "SpO2 (bo)",
    "eye_movement_rem": "REM (rem)",
    "sleep_hours": "Sleep Hrs (sr.1)",
    "heart_rate": "Heart Rate (hr)",
}

STRESS_LABELS = {
    0: "Low/Normal (0)",
    1: "Medium-Low (1)",
    2: "Medium (2)",
    3: "Medium-High (3)",
    4: "High (4)",
}


def ensure_output_dirs() -> None:
    """Create output directories for tables and figures."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def get_model_specs():
    """Return dictionary of model pipelines/estimators and inner-CV hyperparameter grids."""
    return {
        "Logistic Regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "LDA": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis()),
            ]),
            {"clf__solver": ["svd"]},
        ),
        "SVM (RBF)": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
            ]),
            {"clf__C": [0.5, 1.0, 10.0], "clf__gamma": ["scale", 0.1]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {"n_estimators": [100, 200], "max_depth": [None, 6, 10]},
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {"n_estimators": [100, 200], "max_depth": [None, 6, 10]},
        ),
        "XGBoost": (
            xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=N_CLASSES,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {"n_estimators": [50, 100], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
        ),
        "LightGBM": (
            lgb.LGBMClassifier(
                objective="multiclass",
                num_class=N_CLASSES,
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=1,
            ),
            {"n_estimators": [50, 100], "max_depth": [3, 6], "learning_rate": [0.05, 0.1]},
        ),
        "MLP": (
            Pipeline([
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=800,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]),
            {"clf__alpha": [0.0001, 0.01]},
        ),
    }
