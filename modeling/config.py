"""Central configuration for Phase 2 modeling.

Importing this only lists the yearly Vektis files in ``data/`` (to derive the
year range) and reads ``data/column_translations.json`` through
``vektis_schema``; it touches neither the database nor the artifacts.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

RANDOM_STATE: int = 42
N_SPLITS: int = 5

# Fewer folds than N_SPLITS: the curve refits every model at every size.
LEARNING_CURVE_SPLITS: int = 3

# Log-spaced — the curve is most informative in the small-data regime.
LEARNING_CURVE_SIZES: tuple[int, ...] = (
    2_000, 5_000, 10_000, 20_000, 40_000, 80_000, 150_000,
)

ROOT: Path = Path(__file__).resolve().parent.parent
DB_PATH: Path = ROOT / "identifier.db"
DATA_DIR: Path = ROOT / "data"

if str(ROOT) not in sys.path:  # vektis_schema sits at the repository root
    sys.path.insert(0, str(ROOT))
import vektis_schema  # noqa: E402

ARTIFACTS: Path = ROOT / "artifacts"
MODELS_DIR: Path = ARTIFACTS / "models"
PARAMS_DIR: Path = ARTIFACTS / "params"
METRICS_DIR: Path = ARTIFACTS / "metrics"
PREDICTIONS_DIR: Path = ARTIFACTS / "predictions"
LEARNING_CURVES_DIR: Path = ARTIFACTS / "learning_curves"
TIMINGS_DIR: Path = ARTIFACTS / "timings"
SHAP_DIR: Path = ARTIFACTS / "shap"

_ALL_DIRS = (
    ARTIFACTS, MODELS_DIR, PARAMS_DIR, METRICS_DIR,
    PREDICTIONS_DIR, LEARNING_CURVES_DIR, TIMINGS_DIR, SHAP_DIR,
)


def ensure_dirs() -> None:
    """Create the artifact directory tree if it does not yet exist."""
    for d in _ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


# Used when no yearly files are present (fresh clone before the first fetch,
# tests): the thesis panel.
DEFAULT_YEARS: tuple[int, int] = (2011, 2023)

# The test window is always the most recent TEST_WINDOW observed years, so the
# split rolls forward as Vektis publishes new years.
TEST_WINDOW: int = 3


def observed_years(data_dir: Path = DATA_DIR) -> tuple[int, int]:
    """(first, last) year of the yearly Vektis files in *data_dir*."""
    years = set()
    for p in data_dir.glob("*_postcode3*.csv"):
        m = re.match(r"(\d{4})_postcode3", p.name)
        if m:
            years.add(int(m.group(1)))
    return (min(years), max(years)) if years else DEFAULT_YEARS


def split_years(first: int, last: int, window: int = TEST_WINDOW) -> tuple[range, range]:
    """Temporal hold-out: (train, test) year ranges, never a random split."""
    test = range(last - window + 1, last + 1)
    train = range(first, test.start)
    if len(train) < 2:
        raise ValueError(f"Too few training years for {first}-{last} with a "
                         f"{window}-year test window")
    return train, test


FIRST_YEAR, LAST_YEAR = observed_years()
TRAIN_YEARS, TEST_YEARS = split_years(FIRST_YEAR, LAST_YEAR)


def year_span(years: range) -> str:
    """``range(2011, 2022)`` -> ``'2011–2021'`` for labels."""
    return f"{years.start}–{years.stop - 1}"


# Mirrors COST_COLUMNS in dashboard/data.py; both come from vektis_schema.
# Uses the mental-health roll-up rather than its sub-components, to avoid
# double counting.
COST_CATEGORIES: dict[str, str] = vektis_schema.real_cost_categories()

COST_COLUMNS: list[str] = list(COST_CATEGORIES.values())

TARGET_TOTAL: str = "total"


def _target_key(cost_col: str) -> str:
    """``costs_pharmacy_real`` -> ``pharmacy``."""
    return cost_col[len("costs_"):-len("_real")]


# target key -> (display label, cost columns summed into the numerator)
TARGETS: dict[str, tuple[str, list[str]]] = {
    TARGET_TOTAL: ("Total (all categories)", COST_COLUMNS),
    **{
        _target_key(col): (label, [col])
        for label, col in COST_CATEGORIES.items()
    },
}

TARGET_LABELS: dict[str, str] = {k: v[0] for k, v in TARGETS.items()}

# Structural features only — no cost columns, no lags, so no target leakage.
CATEGORICAL_FEATURES: list[str] = [
    "age_group",       # 19 ordered 5-year bands
    "gender",          # M / V
    "postal_code_3",   # ~800 levels
    # gementee_code dropped: redundant with postal_code_3 (~€1 RMSE either
    # way); kept in META_COLUMNS for dashboard filtering.
]

NUMERIC_FEATURES: list[str] = [
    "year",
    "insured_years",       # population exposure, also the sample weight
    "number_of_insured",
    "latitude",
    "longitude",
]

FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Carried alongside every prediction/SHAP artifact for disaggregated
# evaluation and dashboard filtering. Not model inputs.
META_COLUMNS: list[str] = [
    "year", "postal_code_3", "gementee", "gementee_code", "age_group", "gender",
]

# Target-encoded for linear and tree models alike; ordinal codes turned out
# to be nearly useless to the trees.
HIGH_CARD_FEATURES: list[str] = ["postal_code_3"]
LOW_CARD_FEATURES: list[str] = ["age_group", "gender"]

WEIGHT_COLUMN: str = "insured_years"

UNKNOWN_CATEGORY: str = "UNKNOWN"

# Ordered by tier; drives training and dashboard ordering.
MODEL_KEYS: list[str] = [
    "linear", "ridge", "lasso",          # tier 1
    "ridge_ag",                          # tier 1, age x gender interactions
    "random_forest", "gbm", "xgboost",   # tier 2
    "lightgbm", "catboost",              # tier 3
    "stacked",                           # tier 4
]

MODEL_LABELS: dict[str, str] = {
    "linear": "Linear Regression",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "ridge_ag": "Ridge (age x gender)",
    "random_forest": "Random Forest",
    "gbm": "Gradient Boosting",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "stacked": "Stacked Ensemble",
}

# model key -> encoder family (see encoders.py)
MODEL_ENCODER: dict[str, str] = {
    "linear": "linear",
    "ridge": "linear",
    "lasso": "linear",
    "ridge_ag": "linear_interact",
    "random_forest": "tree",
    "gbm": "tree",
    "xgboost": "tree",
    "lightgbm": "tree",
    "catboost": "catboost",
}

# Kept compact: tuning runs once on the total target and the best params are
# reused to refit per-category. Plain 'linear' has nothing to tune.
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "ridge":         {"alpha": [0.1, 1.0, 10.0, 100.0]},
    "ridge_ag":      {"alpha": [0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0]},
    "lasso":         {"alpha": [0.001, 0.01, 0.1, 1.0]},
    "random_forest": {
        "n_estimators": [200, 400],
        "max_depth": [16, None],
        "min_samples_leaf": [5, 20],
        "max_features": ["sqrt", 0.5],
    },
    "gbm": {
        "n_estimators": [200, 400],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
    },
    "xgboost": {
        "n_estimators": [400, 800],
        "learning_rate": [0.05, 0.1],
        "max_depth": [6, 8],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },
    "lightgbm": {
        "num_leaves": [31, 63, 127],
        "learning_rate": [0.05, 0.1],
        "n_estimators": [400, 800],
        "feature_fraction": [0.8, 1.0],
    },
    "catboost": {
        "depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1],
        "iterations": [400, 800],
        "l2_leaf_reg": [3, 5],
    },
}

# Chosen by OOF meta-CV on the total target (METHODOLOGY_PHASE2.md §7.4).
# Random Forest adds the only non-boosting perspective; GBM and Ridge added
# nothing beyond noise.
STACK_BASE_LEARNERS: list[str] = ["xgboost", "lightgbm", "catboost", "random_forest"]

# MAPE is undefined near zero actuals; only score rows at/above this floor.
MAPE_FLOOR_EUR: float = 1.0

# SHAP is pre-computed offline by shap_compute.py and only read by the
# dashboard — never recomputed in a callback.
#
# Tier 1 is interpretable through its coefficients; the tier-4 stack is out of
# scope, since its meta-model sees base predictions rather than the original
# features, so there is no unified attribution to give.
SHAP_MODELS: list[str] = ["random_forest", "xgboost", "lightgbm", "catboost"]

# The headline RQ2 target; the feature set is shared across all 24 anyway.
SHAP_TARGET: str = TARGET_TOTAL

# The same held-out rows feed every model, so chart 6.3 compares like with
# like. mean(|SHAP|) is stable at this size.
SHAP_SAMPLE_SIZE: int = 20_000
