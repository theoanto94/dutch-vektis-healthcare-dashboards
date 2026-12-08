"""Database access, filter handling and labels for the EDA dashboard."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from dashboard.geo import OFFICIAL_NAMES

ROOT    = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "identifier.db"

# Display label → DuckDB column
COST_CATEGORIES = {
    "Total (all categories)":             "ALL",
    "Medical specialist care":            "costs_medical_specialist_care_real",
    "Pharmacy":                           "costs_pharmacy_real",
    "GP — registration fee":              "costs_gp_registration_fee_real",
    "GP — consultation":                  "costs_gp_consultation_real",
    "GP — multidisciplinary care":        "costs_gp_multidisciplinary_care_real",
    "GP — other":                         "costs_gp_other_real",
    "Medical aids":                       "costs_medical_aids_real",
    "Dental care":                        "costs_dental_care_real",
    "Physiotherapy":                      "costs_physiotherapy_real",
    "Paramedical (other)":                "costs_paramedical_other_real",
    "Patient transport — seated":         "costs_patient_transport_seated_real",
    "Patient transport — ambulance":      "costs_patient_transport_ambulance_real",
    "Maternity care":                     "costs_maternity_care_real",
    "Obstetric care":                     "costs_obstetric_care_real",
    "Cross-border care":                  "costs_cross_border_care_real",
    "Primary care support":               "costs_primary_care_support_real",
    "Geriatric rehabilitation":           "costs_geriatric_rehabilitation_real",
    "Primary care residence":             "costs_primary_care_residence_real",
    "Nursing care":                       "costs_nursing_care_real",
    "Medical care (specific patients)":   "costs_medical_care_specific_patients_real",
    "Integrated birth care":              "costs_integrated_birth_care_real",
    "Mental health (total)":              "costs_mental_health_total_real",
    "Other":                              "costs_other_real",
}
CATEGORY_LABELS = {col: label for label, col in COST_CATEGORIES.items()}
COST_COLUMNS = [c for c in COST_CATEGORIES.values() if c != "ALL"]
TOTAL_EXPR   = " + ".join(f"COALESCE({c}, 0)" for c in COST_COLUMNS)
GENDER_LABELS = {"V": "Female", "M": "Male"}


def _con() -> duckdb.DuckDBPyConnection:
    """Open a read-only connection."""
    return duckdb.connect(str(DB_PATH), read_only=True)


@lru_cache(maxsize=512)
def _cached(sql: str) -> pd.DataFrame:
    with _con() as con:
        return con.execute(sql).fetchdf()


def query(sql: str) -> pd.DataFrame:
    """Result of *sql*, cached for the life of the process.

    The app never writes to the database, so restart it after rebuilding
    `identifier.db` or re-running the forecast.
    """
    return _cached(sql).copy()


def _forecast_available() -> bool:
    """True when `claims_forecast` and the `claims_extended` view have rows.

    Any failure degrades to actuals-only, ending the slider at the last actual
    year.
    """
    try:
        with _con() as con:
            tables = {r[0] for r in con.execute(
                "SELECT table_name FROM information_schema.tables"
            ).fetchall()}
            if not {"claims_forecast", "claims_extended"} <= tables:
                return False
            return con.execute("SELECT count(*) FROM claims_forecast").fetchone()[0] > 0
    except Exception:
        return False


HAS_FORECAST = _forecast_available()
CLAIMS_TABLE = "claims_extended" if HAS_FORECAST else "claims"


YEARS = query(f"SELECT DISTINCT year FROM {CLAIMS_TABLE} ORDER BY year")["year"].tolist()
ACTUAL_MAX_YEAR = int(query("SELECT max(year) AS y FROM claims")["y"].iloc[0])
AGE_GROUPS = query(
    "SELECT DISTINCT age_group FROM claims WHERE age_group IS NOT NULL ORDER BY age_group"
)["age_group"].tolist()


_lookup = query("SELECT DISTINCT gementee, gementee_code FROM claims WHERE gementee IS NOT NULL")
# Filters use the stored name; only the display is the official one.
GEMEENTE_NAME = {r.gementee: OFFICIAL_NAMES.get(r.gementee_code, r.gementee)
                 for r in _lookup.itertuples()}
GEMEENTE_BY_CODE = {r.gementee_code: r.gementee for r in _lookup.itertuples()}
GEMENTEES = sorted(GEMEENTE_NAME, key=lambda g: GEMEENTE_NAME[g])
GEMEENTE_OPTIONS = [{"label": GEMEENTE_NAME[g], "value": g} for g in GEMENTEES]


# Filter state

DEFAULT_FILTERS = {
    "year_min": YEARS[0], "year_max": YEARS[-1], "gender": "ALL",
    "age_groups": [], "category": "ALL", "gementees": [],
}


def _quote(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def build_where(f: dict, extra: Optional[list] = None) -> str:
    """SQL WHERE clause for the shared filter state, plus any *extra* clauses."""
    clauses = [f"year BETWEEN {int(f['year_min'])} AND {int(f['year_max'])}"]
    if f.get("gender") and f["gender"] != "ALL":
        clauses.append(f"gender = {_quote(f['gender'])}")
    if f.get("age_groups"):
        bands = ", ".join(_quote(a) for a in f["age_groups"])
        clauses.append(f"age_group IN ({bands})")
    if f.get("gementees"):
        names = ", ".join(_quote(g) for g in f["gementees"])
        clauses.append(f"gementee IN ({names})")
    if extra:
        clauses.extend(extra)
    return " AND ".join(clauses)


def cost_expr(category: str) -> str:
    """SQL expression for the selected cost category (all categories summed for 'ALL')."""
    return TOTAL_EXPR if category == "ALL" else f"COALESCE({category}, 0)"


def rate_expr(category: str) -> str:
    """SQL expression for the real cost per insured year of *category*."""
    return f"SUM({cost_expr(category)}) / NULLIF(SUM(insured_years), 0)"


def category_label(category: str) -> str:
    """Human-readable label of a cost column."""
    return CATEGORY_LABELS.get(category, category)


# Projection helpers — years past ACTUAL_MAX_YEAR are model-projected.

def shows_projection(f: dict) -> bool:
    """True when the active year range reaches into projected years."""
    return HAS_FORECAST and f["year_max"] > ACTUAL_MAX_YEAR


def is_projected(year: int) -> bool:
    """True when *year* is model-projected rather than observed."""
    return HAS_FORECAST and year > ACTUAL_MAX_YEAR


def headline_year(f: dict) -> int:
    """Year the single-year figures report: the last actual year in the range.

    Falls back to the last year when the range holds only projected years.
    """
    if f["year_min"] <= ACTUAL_MAX_YEAR:
        return min(f["year_max"], ACTUAL_MAX_YEAR)
    return f["year_max"]


def at_year(f: dict, year: int, **overrides) -> dict:
    """Filter state *f* narrowed to a single *year*, with *overrides*."""
    return {**f, "year_min": year, "year_max": year, **overrides}


# Shared queries

def yearly(f: dict) -> pd.DataFrame:
    """Total cost, insured years and cost rate per year for the selected category."""
    return query(f"""
        SELECT year,
               SUM({cost_expr(f['category'])}) AS total_real,
               SUM(insured_years)              AS insured_years,
               {rate_expr(f['category'])}      AS cost_rate
        FROM {CLAIMS_TABLE}
        WHERE {build_where(f)}
        GROUP BY year ORDER BY year
    """)


def category_rates(f: dict) -> pd.DataFrame:
    """Cost rate of every category (columns) per year (rows)."""
    cols = ", ".join(f"SUM(COALESCE({c}, 0)) / NULLIF(SUM(insured_years), 0) AS {c}"
                     for c in COST_COLUMNS)
    return query(f"""
        SELECT year, {cols} FROM {CLAIMS_TABLE}
        WHERE {build_where(f)} GROUP BY year ORDER BY year
    """)


def age_rates(f: dict) -> pd.DataFrame:
    """Cost rate, total cost and insured years per age band, pooled over the range."""
    return query(f"""
        SELECT age_group, {rate_expr(f['category'])} AS cost_rate,
               SUM({cost_expr(f['category'])}) AS total, SUM(insured_years) AS insured_years
        FROM {CLAIMS_TABLE}
        WHERE {build_where(f)} AND age_group IS NOT NULL
        GROUP BY age_group ORDER BY age_group
    """)


def gemeente_rates(f: dict) -> pd.DataFrame:
    """Cost rate, insured years and insured persons per gemeente, pooled over the range."""
    df = query(f"""
        SELECT gementee, gementee_code, {rate_expr(f['category'])} AS cost_rate,
               SUM(insured_years) AS insured_years, SUM(number_of_insured) AS n_insured
        FROM {CLAIMS_TABLE}
        WHERE {build_where(f)} AND gementee IS NOT NULL
        GROUP BY gementee, gementee_code
        HAVING SUM(insured_years) > 0
        ORDER BY gementee_code
    """).dropna(subset=["cost_rate"])
    df["name"] = df["gementee"].map(GEMEENTE_NAME)
    return df


def case_mix_index(f: dict) -> pd.DataFrame:
    """Observed cost over the cost expected from age and sex, per gemeente (NL = 100).

    Indirect standardisation: the expected cost applies the national age × sex
    rates to the gemeente's own insured years.
    """
    nat = {**f, "gementees": []}
    cost = cost_expr(f["category"])
    df = query(f"""
        WITH cell AS (
            SELECT gementee, age_group, gender, SUM({cost}) AS c, SUM(insured_years) AS iy
            FROM {CLAIMS_TABLE} WHERE {build_where(nat)} GROUP BY ALL
        ), nat AS (
            SELECT age_group, gender, SUM(c) / NULLIF(SUM(iy), 0) AS r FROM cell GROUP BY ALL
        )
        SELECT gementee, 100 * SUM(c) / NULLIF(SUM(r * iy), 0) AS idx
        FROM cell JOIN nat USING (age_group, gender)
        WHERE gementee IS NOT NULL
        GROUP BY gementee
    """)
    return df.dropna(subset=["idx"])


# Data explorer

EXPLORER_DIMS = {
    "year": "Year", "age_group": "Age group", "gender": "Gender",
    "gementee": "Gemeente", "category": "Care category",
}


def explorer(f: dict, dims: list, limit: int) -> pd.DataFrame:
    """Aggregate the filtered slice by *dims*, at most *limit* rows."""
    dims = [d for d in EXPLORER_DIMS if d in dims]
    keys = [d for d in dims if d != "category"]
    select = "".join(f"{k}, " for k in keys)
    if "category" in dims:
        cols = COST_COLUMNS if f["category"] == "ALL" else [f["category"]]
        sums = ", ".join(f"SUM(COALESCE({c}, 0))" for c in cols)
        inner = f"""
            SELECT {select}unnest([{', '.join(_quote(c) for c in cols)}]) AS category,
                   unnest([{sums}]) AS total_real, SUM(insured_years) AS insured_years
        """
    else:
        inner = f"""
            SELECT {select}SUM({cost_expr(f['category'])}) AS total_real,
                   SUM(insured_years) AS insured_years
        """
    group = f"GROUP BY {', '.join(keys)}" if keys else ""
    order = f"ORDER BY {', '.join(dims)}" if dims else ""
    df = query(f"""
        SELECT *, total_real / NULLIF(insured_years, 0) AS cost_rate
        FROM ({inner} FROM {CLAIMS_TABLE} WHERE {build_where(f)} {group})
        {order} LIMIT {int(limit)}
    """)
    if "category" in df:
        df["category"] = df["category"].map(CATEGORY_LABELS)
    if "gender" in df:
        df["gender"] = df["gender"].map(GENDER_LABELS)
    if "gementee" in df:
        df["gementee"] = df["gementee"].map(GEMEENTE_NAME).fillna("Unknown")
    if "year" in df and HAS_FORECAST:
        df.insert(list(df.columns).index("year") + 1, "status",
                  df["year"].map(lambda y: "Projected" if is_projected(y) else "Actual"))
    return df.rename(columns={
        **EXPLORER_DIMS, "status": "Status", "total_real": "Total real cost (€2020)",
        "insured_years": "Insured years", "cost_rate": "€ per insured year",
    })
