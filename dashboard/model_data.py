"""Artifact access, filter handling and labels for the model results dashboard.

Reads only what `modeling` persisted under `artifacts/`; nothing is trained or
recomputed from the database. Missing files are tolerated so the app still
boots without artifacts.
"""

import json
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from dashboard.geo import OFFICIAL_NAMES
from modeling import config
from modeling.tier4_stacking import STACK_KEY



def _artifact_test_years() -> list[int]:
    """Test years of the trained models, read from a prediction file.

    The configured split moves as soon as a new Vektis year lands in data/,
    but artifacts/ keeps the split they were trained on until the models are
    retrained, and the pages must describe what is on screen.
    """
    files = sorted(config.PREDICTIONS_DIR.glob("*.parquet"))
    if not files:
        return list(config.TEST_YEARS)
    with duckdb.connect() as con:
        years = con.execute(f"SELECT DISTINCT year FROM read_parquet('{files[0]}') "
                            "ORDER BY 1").fetchall()
    return [int(y) for (y,) in years] or list(config.TEST_YEARS)


YEARS = _artifact_test_years()
TEST_YEARS = range(YEARS[0], YEARS[-1] + 1)
TRAIN_YEARS = range(config.FIRST_YEAR, YEARS[0])
# True when the models predate the newest Vektis data (retrain to refresh).
STALE = list(TEST_YEARS) != list(config.TEST_YEARS)
TOTAL = config.TARGET_TOTAL
MODEL_LABELS = config.MODEL_LABELS
TARGET_LABELS = config.TARGET_LABELS
# "Total" first, then the cost categories.
TARGETS = [TOTAL] + [k for k in config.TARGETS if k != TOTAL]
GENDER_LABELS = {"M": "Male", "V": "Female"}
TIERS = {
    "linear": "Tier 1 · linear", "ridge": "Tier 1 · linear", "lasso": "Tier 1 · linear",
    "ridge_ag": "Tier 1 · linear", "random_forest": "Tier 2 · tree ensemble",
    "gbm": "Tier 2 · tree ensemble", "xgboost": "Tier 2 · tree ensemble",
    "lightgbm": "Tier 3 · boosting", "catboost": "Tier 3 · boosting",
    STACK_KEY: "Tier 4 · stack",
}
# key -> (label, decimals, lower is better)
METRICS = {
    "r2":   ("R²", 3, False),
    "rmse": ("RMSE (€)", 0, True),
    "mae":  ("MAE (€)", 0, True),
    "mape": ("MAPE (%)", 1, True),
}
METRIC_OPTIONS = [{"label": v[0], "value": k} for k, v in METRICS.items()]
SHAP_LABELS = {
    "age_group": "Age band", "gender": "Gender", "postal_code_3": "Postcode area (PC3)",
    "year": "Year", "insured_years": "Insured years (exposure)",
    "number_of_insured": "Insured headcount", "latitude": "Latitude", "longitude": "Longitude",
}


def fmt_metric(metric: str, value: float) -> str:
    """Display form of a metric value."""
    if pd.isna(value):
        return "—"
    _, digits, _ = METRICS[metric]
    text = f"{value:,.{digits}f}"
    return {"rmse": f"€{text}", "mae": f"€{text}", "mape": f"{text}%"}.get(metric, text)


def best_of(values: pd.Series, metric: str):
    """Index of the best value of *metric*."""
    return values.idxmin() if METRICS[metric][2] else values.idxmax()


# Artifacts

def _parquet(path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _json(path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


@lru_cache(maxsize=None)
def overall() -> pd.DataFrame:
    """Per-(model, target) metrics on the full test set."""
    return _parquet(config.METRICS_DIR / "overall.parquet")


@lru_cache(maxsize=None)
def intervals() -> dict:
    """Bootstrap confidence intervals of the total target."""
    return _json(config.METRICS_DIR / "bootstrap_ci.json")


@lru_cache(maxsize=None)
def timings() -> pd.DataFrame:
    """Computational-cost records, one row per model."""
    return pd.DataFrame([r for r in (_json(config.TIMINGS_DIR / f"{k}.json")
                                     for k in config.MODEL_KEYS) if r])


@lru_cache(maxsize=None)
def params(model: str) -> dict:
    """Tuned hyperparameters and CV score of *model*."""
    return _json(config.PARAMS_DIR / f"{model}.json")


@lru_cache(maxsize=None)
def learning_curve(model: str) -> pd.DataFrame:
    """Saved train/CV learning curve of *model* (empty if missing)."""
    return _parquet(config.LEARNING_CURVES_DIR / f"{model}.parquet")


@lru_cache(maxsize=None)
def shap_matrix(model: str) -> pd.DataFrame:
    """Pre-computed per-instance SHAP matrix of *model* (empty if missing)."""
    return _parquet(config.SHAP_DIR / f"{model}.parquet")


def shap_models() -> list:
    """In-scope SHAP models (Tier 2-3) that actually have a saved matrix."""
    return [m for m in config.SHAP_MODELS if not shap_matrix(m).empty]


def shap_model(f: dict):
    """The selected model if it is in SHAP scope, else a default, else None."""
    models = shap_models()
    if not models:
        return None
    return f["model"] if f.get("model") in models else models[0]


def filter_shap(df: pd.DataFrame, f: dict) -> pd.DataFrame:
    """Slice a SHAP matrix to the active region, age and year filters.

    Cost category is ignored on purpose: the matrices explain the single total
    cost-rate target.
    """
    if df.empty:
        return df
    df = df[df["year"].astype(int).between(f["year_min"], f["year_max"])]
    if f.get("regions"):
        df = df[df["gementee"].isin(f["regions"])]
    if f.get("age_groups"):
        df = df[df["age_group"].isin(f["age_groups"])]
    return df


def mean_abs_shap(df: pd.DataFrame) -> pd.Series:
    """Population-weighted mean(|SHAP|) per feature, descending."""
    w = df["weight"].to_numpy(dtype=float)
    total = w.sum()
    out = {k: float((np.abs(df[f"shap_{k}"].to_numpy(dtype=float)) * w).sum() / total)
           if total > 0 else float("nan") for k in config.FEATURES}
    return pd.Series(out).sort_values(ascending=False)


# Predictions

def _path(model: str):
    return config.PREDICTIONS_DIR / f"{model}.parquet"


@lru_cache(maxsize=256)
def _cached(sql: str) -> pd.DataFrame:
    with duckdb.connect() as con:
        return con.execute(sql).fetchdf()


def query(sql: str) -> pd.DataFrame:
    """Result of *sql*, cached for the life of the process."""
    return _cached(sql).copy()


def _quote(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def _in(values) -> str:
    return "(" + ", ".join(_quote(v) for v in values) + ")"


def build_where(f: dict, targets=None) -> str:
    """SQL WHERE clause for the filter state; *targets* replaces its cost category."""
    clauses = [f"year BETWEEN {int(f['year_min'])} AND {int(f['year_max'])}",
               f"target IN {_in([f['target']] if targets is None else targets)}"]
    if f.get("regions"):
        clauses.append(f"gementee IN {_in(f['regions'])}")
    if f.get("age_groups"):
        clauses.append(f"age_group IN {_in(f['age_groups'])}")
    return " AND ".join(clauses)


def _source(models) -> str:
    """Table expression over the prediction files of *models*, with a model column."""
    files = ", ".join(_quote(_path(m)) for m in models if _path(m).exists())
    return (r"(SELECT *, regexp_extract(filename, '([^/\\]+)\.parquet$', 1) AS model "
            f"FROM read_parquet([{files}], filename = true))")


def rows(f: dict, model: str = None) -> pd.DataFrame:
    """Row-level test predictions of one model under the filters."""
    model = model or f["model"]
    if not _path(model).exists():
        return pd.DataFrame()
    return query(f"""
        SELECT year, postal_code_3, gementee, age_group, gender,
               y_true::DOUBLE AS y_true, y_pred::DOUBLE AS y_pred, weight::DOUBLE AS weight
        FROM {_source([model])} WHERE {build_where(f)}
        ORDER BY year, postal_code_3, age_group, gender
    """)


def metrics(f: dict, by=(), models=None, targets=None, limit=None) -> pd.DataFrame:
    """Population-weighted metrics per group of *by*.

    The formulas of `modeling.metrics.weighted_metrics`, evaluated in SQL so all
    models can be sliced at once. Adds ``n``, ``exposure``, the weighted mean
    ``actual`` and ``predicted`` rate and the squared-error sum ``sse``.
    """
    models = [m for m in (models or available_models()) if _path(m).exists()]
    if not models:
        return pd.DataFrame()
    keys = list(by)
    select = "".join(f"{k}, " for k in keys)
    group = f"GROUP BY {', '.join(keys)} ORDER BY {', '.join(keys)}" if keys else ""
    floor = f"abs(y) >= {config.MAPE_FLOOR_EUR}"
    df = query(f"""
        SELECT {select} count(*) AS n, sum(w) AS exposure,
               sum(w * y) / sum(w) AS actual, sum(w * p) / sum(w) AS predicted,
               sum(w * (y - p) * (y - p)) AS sse, sum(w * abs(y - p)) AS sae,
               sum(w * y * y) - sum(w * y) * sum(w * y) / sum(w) AS sst,
               sum(w * abs((y - p) / y)) FILTER ({floor}) AS ape,
               sum(w) FILTER ({floor}) AS ape_w
        FROM (SELECT *, y_true::DOUBLE AS y, y_pred::DOUBLE AS p, weight::DOUBLE AS w
              FROM {_source(models)} WHERE {build_where(f, targets)})
        {group} {f"LIMIT {int(limit)}" if limit else ""}
    """)
    df = df[df["n"] > 0].copy()
    df["r2"] = np.where(df["sst"] > 0, 1 - df["sse"] / df["sst"].where(df["sst"] > 0), np.nan)
    df["rmse"] = np.sqrt(df["sse"] / df["exposure"])
    df["mae"] = df["sae"] / df["exposure"]
    df["mape"] = df["ape"] / df["ape_w"] * 100
    # Signed residual as in modeling.per_year: positive means under-prediction.
    df["bias"] = df["actual"] - df["predicted"]
    df["bias_pct"] = (df["bias"] / df["actual"].where(df["actual"] > 0)) * 100
    return df.drop(columns=["sst", "sae", "ape", "ape_w"])


def by_model(f: dict, targets=None) -> pd.DataFrame:
    """Metrics per model, indexed by model in tier order."""
    df = metrics(f, by=["model"], targets=targets)
    if df.empty:
        return df
    df = df.set_index("model")
    return df.reindex([m for m in config.MODEL_KEYS if m in df.index])


def available_models() -> list:
    """Models that have an overall-metrics row, in tier order."""
    present = set() if overall().empty else set(overall()["model"])
    return [m for m in config.MODEL_KEYS if m in present] or list(config.MODEL_KEYS)


def ready() -> bool:
    """True when the metrics and at least one prediction file exist."""
    return not overall().empty and any(_path(m).exists() for m in available_models())


def _dimensions() -> tuple:
    """Age bands and gemeenten present in the test predictions."""
    if not ready():
        return [], {}, {}
    model = next(m for m in available_models() if _path(m).exists())
    src = _source([model])
    ages = query(f"SELECT DISTINCT age_group FROM {src} WHERE age_group IS NOT NULL ORDER BY 1")
    reg = query(f"SELECT DISTINCT gementee, gementee_code FROM {src} WHERE gementee IS NOT NULL")
    names = {r.gementee: OFFICIAL_NAMES.get(r.gementee_code, r.gementee)
             for r in reg.itertuples()}
    return (ages["age_group"].tolist(), names,
            {r.gementee_code: r.gementee for r in reg.itertuples()})


AGE_GROUPS, REGION_NAME, REGION_BY_CODE = _dimensions()
REGION_OPTIONS = [{"label": REGION_NAME[r], "value": r}
                  for r in sorted(REGION_NAME, key=REGION_NAME.get)]

DEFAULT_FILTERS = {
    "model": available_models()[-1], "target": TOTAL, "year_min": YEARS[0],
    "year_max": YEARS[-1], "regions": [], "age_groups": [],
}


def segment_label(dim: str, value) -> str:
    """Display name of a segment."""
    if dim == "target":
        return TARGET_LABELS.get(value, value)
    if dim == "gementee":
        return REGION_NAME.get(value, value)
    if dim == "gender":
        return GENDER_LABELS.get(value, value)
    return str(value)


# Data explorer

EXPLORER_DIMS = {
    "model": "Model", "target": "Cost category", "year": "Year", "age_group": "Age group",
    "gender": "Gender", "gementee": "Gemeente",
}


def explorer(f: dict, dims: list, limit: int) -> pd.DataFrame:
    """Metrics of the filtered test predictions, grouped by *dims*, at most *limit* rows.

    Without Model or Cost category among *dims*, the filter's own is used.
    """
    dims = [k for k in EXPLORER_DIMS if k in dims]
    df = metrics(f, by=dims, models=None if "model" in dims else [f["model"]],
                 targets=TARGETS if "target" in dims else None, limit=limit)
    if df.empty:
        return df
    if "model" in df:
        df["model"] = df["model"].map(MODEL_LABELS)
    for dim in ("target", "gender", "gementee"):
        if dim in df:
            df[dim] = [segment_label(dim, v) if pd.notna(v) else "Unknown" for v in df[dim]]
    cols = {**EXPLORER_DIMS, "n": "Cells", "exposure": "Insured years",
            "actual": "Actual €/insured year", "predicted": "Predicted €/insured year",
            "bias_pct": "Mean residual (%)", "r2": "R²", "rmse": "RMSE (€)", "mae": "MAE (€)",
            "mape": "MAPE (%)"}
    return df[[c for c in cols if c in df]].rename(columns=cols)
