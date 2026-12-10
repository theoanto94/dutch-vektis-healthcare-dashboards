"""Recursive projection to 2030 and the DuckDB objects the dashboard reads.

The base year is the newest actual year (``FORECAST_BASE_YEAR``, 2023 with
the thesis data). Refits the deployed config (pinned in config.py, with the
reasoning there) on every transition through the base year, then rolls
forward year by year from the base-year actuals — each year's predicted total rate becomes the next year's lag.
Exposure follows the CBS age x sex population forecast (population.py), so
the age mix ages; rates are clipped at zero.

Only the total rate is modelled. Per-category costs on projected rows are
allocated by each cell's base-year shares, so composition is held constant and the
dashboard's "Total" reproduces the modelled total exactly.

Writes claims_forecast (one row per base-year cell x forecast year, mirroring the
claims column set with NULLs where the forecast produces nothing) and the
claims_extended view over both, flagged by is_projected.

    uv run python -m modeling.temporal.forecast                 # deployed config
    uv run python -m modeling.temporal.forecast --model lightgbm --treatment no_covid
"""

from __future__ import annotations

import argparse
import json

import duckdb
import joblib
import numpy as np
import pandas as pd

from .. import config as base
from . import config as tcfg
from .data import (
    build_panel,
    entity_index,
    load_train,
    prepare_X,
    rates_for_year,
    train_medians,
)
from .experiments import _Persistence, fit
from .population import exposure_factor

# Copied unchanged from each cell's base-year row.
_CARRIED = ["gender", "postal_code_3", "age_group",
            "gementee", "gementee_code", "latitude", "longitude"]


def load_winner() -> tuple[str, str] | None:
    """The experiment accuracy leader from winner.json, if experiments ran."""
    if not tcfg.WINNER_PATH.exists():
        return None
    rec = json.loads(tcfg.WINNER_PATH.read_text())
    return rec["model"], rec["treatment"]


def refit(model_key: str, treatment: str):
    """Refit on all transitions through the base year -> (estimator, lat_med, lon_med).

    Persistence needs no fit, so nothing is persisted for it.
    """
    if model_key == "persistence":
        lat_med, lon_med = train_medians(build_panel(), tcfg.FORECAST_BASE_YEAR)
        return _Persistence(), lat_med, lon_med

    ds = load_train(treatment, train_end=tcfg.FORECAST_BASE_YEAR)
    print(f"Refitting {model_key} / {treatment} on {len(ds.X_train):,} rows "
          f"(years {sorted(int(y) for y in ds.meta_train['year'].unique())})...")
    est, seconds = fit(model_key, ds)
    tcfg.ensure_dirs()
    joblib.dump(est, tcfg.final_model_path(model_key, treatment))
    print(f"  fitted in {seconds:,.1f}s -> {tcfg.final_model_path(model_key, treatment)}")
    return est, ds.lat_med, ds.lon_med


def build_forecast(estimator, lat_med: float, lon_med: float,
                   scenario: str = tcfg.EXPOSURE_SCENARIO) -> pd.DataFrame:
    """Roll the refit winner forward to 2030 under an exposure *scenario*.

    Every base-year row is a base cell — with a single t-1 lag the seed is the
    base year itself, so nothing drops out for incomplete history. Each cell's
    insured_years and number_of_insured are multiplied by its scenario factor
    (population.exposure_factor); every other input is carried from the base year,
    ``year`` is set to the forecast year and the lag is last year's prediction.
    """
    panel = build_panel()
    base_rows = panel[panel["year"] == tcfg.FORECAST_BASE_YEAR].copy()
    ent = entity_index(base_rows)
    history = rates_for_year(panel, tcfg.FORECAST_BASE_YEAR).reindex(ent)
    assert not history.isnull().any(), "Missing base-year seed rates"
    print(f"Forecast base: {len(base_rows):,} {tcfg.FORECAST_BASE_YEAR} cells, "
          f"exposure scenario {scenario!r}")

    iy_base = base_rows[base.WEIGHT_COLUMN].to_numpy(dtype=float)
    n_ins_base = base_rows["number_of_insured"].to_numpy(dtype=float)

    out: list[pd.DataFrame] = []
    for h in tcfg.FORECAST_YEARS:
        factor = exposure_factor(base_rows, h, scenario)
        work = base_rows.copy()
        work["year"] = h
        work["insured_years"] = iy_base * factor
        work["number_of_insured"] = np.round(n_ins_base * factor)
        work[tcfg.LAG_COL] = history.reindex(ent).to_numpy()

        X_h = prepare_X(work, lat_med, lon_med)
        rates = np.clip(estimator.predict(X_h), 0.0, None)
        history = pd.Series(rates, index=ent)

        year_df = work[_CARRIED].copy()
        year_df["year"] = h
        year_df["insured_years"] = work["insured_years"].to_numpy()
        year_df["number_of_insured"] = work["number_of_insured"].to_numpy()
        year_df["rate_total"] = rates
        out.append(year_df)

        national = float(np.average(rates, weights=work["insured_years"]))
        print(f"  {h}: national total rate €{national:,.0f} per insured-year")

    return pd.concat(out, ignore_index=True)


def allocate_categories(fc: pd.DataFrame) -> pd.DataFrame:
    """Split each projected total into the cost categories by base-year shares.

    Cells whose base-year total is zero or missing take the national shares. Shares
    sum to one, so sum(costs_<c>_real) == rate_total * insured_years per row.
    """
    panel = build_panel()
    rows_base = panel[panel["year"] == tcfg.FORECAST_BASE_YEAR]
    # Negative cells are one-off corrections/refunds in the Vektis data (e.g. in
    # 2024); carried as shares they would repeat every projected year, so they
    # count as zero. Shares still sum to one, so totals are unaffected.
    costs_base = np.clip(rows_base[base.COST_COLUMNS].to_numpy(dtype=float), 0.0, None)
    totals = costs_base.sum(axis=1)

    national = costs_base.sum(axis=0) / totals.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = costs_base / totals[:, None]
    degenerate = ~np.isfinite(shares).all(axis=1) | (totals <= 0)
    shares[degenerate] = national
    n_fallback = int(degenerate.sum())
    if n_fallback:
        print(f"  category shares: {n_fallback:,} cells fell back to national base-year shares")
    share_df = pd.DataFrame(shares, columns=base.COST_COLUMNS,
                            index=entity_index(rows_base))

    cell_shares = share_df.reindex(entity_index(fc)).to_numpy()
    assert np.isfinite(cell_shares).all(), "Unmatched forecast cell in base-year shares"
    total_costs = (fc["rate_total"] * fc["insured_years"]).to_numpy()

    fc = fc.copy()
    fc[base.COST_COLUMNS] = np.round(cell_shares * total_costs[:, None], 2)
    return fc


def _national_rate(panel: pd.DataFrame, year: int) -> float:
    rows = panel[panel["year"] == year]
    return float(np.average(rows["rate_total"], weights=rows[base.WEIGHT_COLUMN]))


def projected_cagr(fc: pd.DataFrame) -> float:
    """Compound annual growth from the actual base-year rate to the projected 2030."""
    rate_base = _national_rate(build_panel(), tcfg.FORECAST_BASE_YEAR)
    last_year = max(tcfg.FORECAST_YEARS)
    last = fc[fc["year"] == last_year]
    rate_last = float(np.average(last["rate_total"], weights=last["insured_years"]))
    return (rate_last / rate_base) ** (1.0 / (last_year - tcfg.FORECAST_BASE_YEAR)) - 1.0


def realized_cagr() -> float:
    """Compound annual growth of the actual national rate, first to base year."""
    panel = build_panel()
    first, last = int(panel["year"].min()), tcfg.FORECAST_BASE_YEAR
    return (_national_rate(panel, last) / _national_rate(panel, first)) ** (1.0 / (last - first)) - 1.0


def realized_cagr_fixed_basket() -> float | None:
    """Fixed-basket CAGR from modeling.coverage_audit, if it ran on this panel."""
    path = base.ARTIFACTS / "coverage" / "growth.json"
    if not path.exists():
        return None
    growth = json.loads(path.read_text())
    if growth.get("standard_year") != tcfg.FORECAST_BASE_YEAR:
        return None  # stale: audited a different year range
    return float(growth["baskets"]["fixed_basket"]["crude_cagr"])


def _paths(fc: pd.DataFrame) -> dict:
    """National rate, insured-years and total real cost (€bn) per year."""
    g = fc.assign(_cost=fc["rate_total"] * fc["insured_years"]).groupby("year")
    return {
        "national_rate_by_year": {int(y): round(float(v), 2) for y, v in
                                  (g["_cost"].sum() / g["insured_years"].sum()).items()},
        "insured_years_m_by_year": {int(y): round(float(v) / 1e6, 4) for y, v in
                                    g["insured_years"].sum().items()},
        "total_cost_bn_by_year": {int(y): round(float(v) / 1e9, 3) for y, v in
                                  g["_cost"].sum().items()},
    }


def summarize(fc: pd.DataFrame, model_key: str, treatment: str) -> dict:
    """The deployed national paths and the CAGR diagnostic."""
    cagr, real, fixed = projected_cagr(fc), realized_cagr(), realized_cagr_fixed_basket()
    first = int(build_panel()["year"].min())
    fixed_txt = f" (fixed basket {fixed:+.2%})" if fixed is not None else ""
    print(f"\nProjected {tcfg.FORECAST_BASE_YEAR}-{max(tcfg.FORECAST_YEARS)} CAGR: "
          f"{cagr:+.2%}; realized {first}-{tcfg.FORECAST_BASE_YEAR}: {real:+.2%}{fixed_txt} "
          "— reported diagnostic, not a selection rule")
    return {
        "model": model_key,
        "treatment": treatment,
        "exposure_scenario": tcfg.EXPOSURE_SCENARIO,
        "base_year": tcfg.FORECAST_BASE_YEAR,
        **_paths(fc),
        "projected_cagr": round(float(cagr), 5),
        "realized_cagr": round(float(real), 5),
        "realized_cagr_fixed_basket": None if fixed is None else round(fixed, 5),
    }


def write_db(fc: pd.DataFrame) -> None:
    """Create ``claims_forecast`` and the ``claims_extended`` view.

    Opens the database for writing, so the dashboards must be stopped first.
    """
    try:
        con = duckdb.connect(str(base.DB_PATH))
    except duckdb.IOException as exc:
        raise SystemExit(
            f"Could not open {base.DB_PATH} for writing ({exc}).\n"
            "Stop any running dashboards (app.py / app_models.py) and retry."
        ) from exc
    try:
        schema = con.execute("DESCRIBE claims").fetchall()
        select_cols = ", ".join(
            f'CAST("{name}" AS {ctype}) AS "{name}"' if name in fc.columns
            else f'CAST(NULL AS {ctype}) AS "{name}"'
            for name, ctype, *_ in schema
        )
        con.register("fc_df", fc)
        con.execute(
            f"CREATE OR REPLACE TABLE {tcfg.FORECAST_TABLE} AS "
            f"SELECT {select_cols} FROM fc_df"
        )
        con.execute(
            f"CREATE OR REPLACE VIEW {tcfg.EXTENDED_VIEW} AS "
            f"SELECT *, FALSE AS is_projected FROM claims "
            f"UNION ALL BY NAME "
            f"SELECT *, TRUE AS is_projected FROM {tcfg.FORECAST_TABLE}"
        )

        n_rows, n_cells, n_years = con.execute(
            f"SELECT count(*), count(DISTINCT (postal_code_3, age_group, gender)), "
            f"count(DISTINCT year) FROM {tcfg.FORECAST_TABLE}"
        ).fetchone()
        assert n_rows == n_cells * n_years == len(fc), "Forecast grain not unique"
        yr_min, yr_max = con.execute(
            f"SELECT min(year), max(year) FROM {tcfg.FORECAST_TABLE}").fetchone()
        assert (yr_min, yr_max) == (min(tcfg.FORECAST_YEARS), max(tcfg.FORECAST_YEARS))
        neg = con.execute(
            "SELECT count(*) FROM " + tcfg.FORECAST_TABLE + " WHERE "
            + " OR ".join(f"{c} < 0" for c in base.COST_COLUMNS)
        ).fetchone()[0]
        assert neg == 0, f"{neg} forecast rows carry negative costs"
        n_claims = con.execute("SELECT count(*) FROM claims").fetchone()[0]
        n_view = con.execute(f"SELECT count(*) FROM {tcfg.EXTENDED_VIEW}").fetchone()[0]
        assert n_view == n_claims + n_rows, "View row count mismatch"
        print(f"Wrote {tcfg.FORECAST_TABLE}: {n_rows:,} rows "
              f"({n_cells:,} cells x {n_years} years) + view {tcfg.EXTENDED_VIEW} "
              f"({n_view:,} rows).")
    finally:
        con.close()


def main(model_key: str | None = None, treatment: str | None = None) -> None:
    """Refit the deployed config, project to 2030, allocate, write the DB."""
    if model_key is None:
        model_key, treatment = tcfg.DEPLOYED_MODEL, tcfg.DEPLOYED_TREATMENT
    print(f"Projection config: {model_key} / {treatment} (deployed)")
    leader = load_winner()
    if leader is not None and leader != (model_key, treatment):
        print(f"  note: experiment accuracy leader is {leader[0]} / {leader[1]} — "
              "deployment overrides it on trend plausibility (see config.py)")

    estimator, lat_med, lon_med = refit(model_key, treatment)
    fc = build_forecast(estimator, lat_med, lon_med, tcfg.EXPOSURE_SCENARIO)
    fc = allocate_categories(fc)

    tcfg.ensure_dirs()
    fc.to_parquet(tcfg.FORECAST_PATH, index=False)
    summary = summarize(fc, model_key, treatment)
    tcfg.FORECAST_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {tcfg.FORECAST_PATH} and {tcfg.FORECAST_SUMMARY_PATH}")

    write_db(fc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tcfg.TEMPORAL_MODELS, default=None)
    parser.add_argument("--treatment", choices=list(tcfg.TREATMENTS) + ["none"],
                        default=None)
    args = parser.parse_args()
    if (args.model is None) != (args.treatment is None):
        parser.error("--model and --treatment must be given together")
    main(args.model, args.treatment)
