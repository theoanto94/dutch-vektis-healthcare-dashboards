# Dutch Vektis Healthcare Dashboards

![Explore section: KPI cards, key findings and the 2011-2030 cost trajectory](docs/dashboard-explore.jpg)

![Models section: test metrics, key findings and the improvement over linear regression](docs/dashboard-models.jpg)

One interactive [Plotly Dash](https://dash.plotly.com/) dashboard for exploring
and modelling Dutch health-insurance costs, built on the
[Vektis Open Data](https://www.vektis.nl/open-data) at the
**3-digit postal code × age band × gender × year** level (2011 to the newest
published year, currently 2024; 23 care categories, costs deflated to 2020
euros). Run it with
`uv run python app.py` (port 8050). The sidebar has two sections, each with its
own filter bar:

| Section | Paths | What it is for |
|---|---|---|
| **Explore** | `/`, `/temporal`, … | Overview, temporal trends, demographics, geography (choropleth by gemeente, PC3 map), gemeente profile benchmarked against the Netherlands, data explorer with export. Optionally extends to **2030** with a projection. |
| **Models** | `/models/...` | Compare 9 models plus a stacked ensemble: metrics, prediction diagnostics, segmented performance, learning curves, **SHAP** feature attributions, model card. |

Behind them sits a complete, reproducible pipeline: DuckDB database build,
model tuning/training/stacking, TreeSHAP, and a lag-based projection to 2030.
One command (`pipeline.py`) fetches any new Vektis year and rebuilds
everything.

> This project grew out of a Master's thesis on healthcare cost analysis and
> prediction with machine learning. The thesis repository
> ([theoanto94/thesis](https://github.com/theoanto94/thesis)) is kept as it was;
> this repository is the dashboard-focused, standalone continuation.

## What you can look at

### EDA explorer
- **Temporal trends** – real cost per insured-year, total cost, care-category
  mix, year-on-year growth, category growth over any year range.
- **Demographics** – age band × year heatmap, gender comparison, age-cost
  gradient, share of total cost by age.
- **Geographic** – choropleth by gemeente, postal-code scatter map,
  top/bottom-10 gemeenten, dispersion of municipal cost rates.
- **Gemeente profile** – one municipality against the national picture.
- **Data explorer** – aggregate the filtered panel your way and export it.
- Global filters (years, gender, age group, care category, gemeente) apply
  across all views. Projected years (after the newest actual year, up to
  2030) are drawn distinctly.

### Models section
- **Model comparison** – R², RMSE, MAE, MAPE with bootstrap uncertainty, plus
  training time and memory per model.
- **Prediction diagnostics** – actual vs predicted, residuals vs fitted,
  residual distribution.
- **Segmented performance** – errors by cost category, region, age group, and
  which model wins in each segment.
- **Learning curves** – train vs CV error by training-set size.
- **SHAP** – beeswarm, mean \|SHAP\| importance, cross-model comparison and
  dependence plots, sliceable by region, age group and year from pre-computed
  matrices (nothing is recomputed in callbacks).

### Models
Linear, Ridge, Lasso and **Ridge-AG** (Ridge on joint age × gender one-hots,
a "fair" linear baseline) · Random Forest, GBM, XGBoost · LightGBM, CatBoost ·
a **stacked ensemble** (XGBoost + LightGBM + CatBoost + Random Forest, Ridge
meta-learner on out-of-fold predictions).

The split rolls with the data: models are evaluated once on the **three most
recent Vektis years** and trained on every year before them (a temporal
hold-out; all cross-validation stays inside the training years). With data
through 2024 that is train **2011–2021**, test **2022–2024**; the thesis used
2011–2020 / 2021–2023. The target is the real cost rate per insured-year
across 24 targets (total + 23 categories).

The Models section labels its years from the trained artifacts, not from the
data. After a new Vektis year arrives it keeps showing the split the models
were trained on, with a note that a retrain is due, until the pipeline runs
without `--skip-models`.

## Quick start

### 1. Prerequisites
- [uv](https://docs.astral.sh/uv/) (`brew install uv` on macOS); Python 3.9 is
  pinned in `.python-version` and installed by `uv` if needed.
- macOS only: `brew install libomp` (XGBoost/LightGBM need the OpenMP runtime).
- Disk: about 5 GB if you run the whole modelling pipeline (`artifacts/` is
  ~3 GB, mostly trained models).

```bash
git clone https://github.com/theoanto94/dutch-vektis-healthcare-dashboards.git
cd dutch-vektis-healthcare-dashboards
uv sync
```

### 2. Fetch the data and build everything
```bash
uv run python pipeline.py                 # full run; model training takes hours
uv run python pipeline.py --skip-models   # data + projection only (minutes), reuses trained models
```
On a fresh clone, run it once **without** `--skip-models`: the projection
reuses the tuned model parameters from `artifacts/params/`, and
`--skip-models` stops with a message if they are missing.

The pipeline:

1. **Fetches** the yearly *postcode3* files from
   <https://www.vektis.nl/open-data>: all of them on a fresh clone, then only
   years that are new or that Vektis re-published as a corrected `_versieN`.
   They are saved as `data/<year>_postcode3.csv` (untracked; what was fetched
   is recorded in `data/vektis_manifest.json`). If the CBS health CPI in
   `data/cpi_price_index_health_cbs.csv` doesn't cover a year yet, it is
   refreshed from CBS StatLine.
2. **Checks every header** against the translation map in `vektis_schema.py`.
   When Vektis adds or renames a column, it asks you (in the terminal) whether
   the column is a renamed existing one, a new cost category, a new
   mental-health component, or should be ignored. The answer is saved in
   `data/column_translations.json` (commit it), so each column is asked
   once. Without a terminal, for example in CI, the run stops and lists the
   columns instead.
3. **Builds** `identifier.db`. It translates the Dutch headers
   non-destructively to `*_postcode3_en.csv`, deflates to 2020 euros, and adds
   municipalities.
4. **Trains the models** for the Models section (`modeling.run_all`,
   bootstrap CIs, per-year metrics, descriptives, SHAP). `--skip-models`
   leaves `artifacts/` as it is.
5. **Projects to 2030** from the newest actual year: coverage audit, then
   `modeling.temporal.run_all`. Last comes `modeling.temporal.evaluate_extra`,
   which compares the projection models with the Models-section predictions
   row by row. It is skipped while those models predate the newest data.

Rerunning with nothing new on the Vektis site says *already up to date* and
stops; after a failure it resumes at the failed stage. `--offline` skips the
download and uses what is in `data/`, and `--force` reruns every stage. **Stop
the dashboard first** (DuckDB write lock). `uv run python fetch_vektis.py
--dry-run` lists what Vektis offers without downloading.

The small lookup files (CPI index, postcode lookup, gemeente codes, GeoJSON,
CBS population extract) are included in `data/`.

### 3. Run the dashboard
```bash
uv run python app.py        # http://127.0.0.1:8050
```

### 4. Running stages by hand
`pipeline.py` runs these for you; they still work on their own:
```bash
uv run python preprocessing.py build-from 'data/*_postcode3.csv'   # translate + build the DB
uv run python -m modeling.run_all        # tune -> train -> stack -> evaluate   (hours)
uv run python -m modeling.shap_compute   # TreeSHAP matrices for the SHAP page
uv run python -m modeling.temporal.run_all   # experiments + projection to 2030
```
Tuned parameters are cached, so stages can be re-run individually
(`modeling.tune`, `modeling.train`, `modeling.tier4_stacking`,
`modeling.evaluate`); each accepts model keys to work on a subset, e.g.
`uv run python -m modeling.train ridge_ag`. The Models section **only reads
`artifacts/`; it never trains**, so its pages stay empty until the models have
been trained.

The projection runs lag-based forecasting experiments (persistence, Ridge,
LightGBM, XGBoost, with and without the COVID years), refits the deployed
configuration through the newest actual year and projects every year up to
2030, growing each cell's exposure by CBS age × sex population forecasts. It
writes `claims_forecast` and a `claims_extended` view into `identifier.db`;
the dashboard picks the projected years up automatically. Only the total
rate is modelled. Each cell's projected total is split over the care
categories by its base-year shares, and negative base-year amounts
(one-off corrections in the Vektis data) count as zero there.

## Conventions that matter
- Every cost rate uses `insured_years` (persons weighted by enrolled fraction
  of the year) as the denominator, never the headcount:
  `cost_rate_real = costs_X_real / insured_years`, and across cells
  `Σ costs / Σ insured_years`.
- Costs are deflated to **2020 euros** with the CBS Health CPI (`060000`).
- The cost columns that sum into the target are never used as features.
- All randomness is driven by `RANDOM_STATE = 42` in `modeling/config.py`.

## Repository layout
```
app.py                    the dashboard (port 8050): Explore pages + hosts the Models section
dashboard/                data access, theme, charts, layout shell; model_pages.py = Models section
assets/                   dashboard stylesheet
pipeline.py               one command: fetch -> header check -> build -> models -> projection
fetch_vektis.py           Vektis discovery/download, unknown-column prompt, CBS CPI refresh
vektis_schema.py          Dutch -> English headers and cost categories (one source of truth)
preprocessing.py          header translation + DuckDB build
eda_analysis.py           Marimo exploration notebook
modeling/                 config, encoders, tiers 1-4, tuning, evaluation, SHAP,
                          bootstrap CIs, audits
modeling/temporal/        projection track (newest actual year -> 2030)
data/                     lookups, CBS extracts, column_translations.json
                          (yearly Vektis files are downloaded here, untracked)
tests/                    pytest suite (synthetic data)
```

## Development
```bash
uv run pytest             # synthetic data, no database needed
uv run ruff check .       # rule set pinned in pyproject.toml
```

## When Vektis publishes a new year
Run `uv run python pipeline.py`. Every year range follows from the files in
`data/`: the test window (last three years), the temporal experiments, and
the projection base year. Nothing needs editing. Only the projection end
(2030, `PROJECTION_END` in `modeling/temporal/config.py`) is fixed.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Library not loaded: @rpath/libomp.dylib` | `brew install libomp` |
| `Could not set lock on file "identifier.db"` | Another dashboard or notebook holds the database; stop it. |
| Models section pages are empty | `artifacts/` is missing; run `uv run python pipeline.py` without `--skip-models`. |
| Models section says the models predate the newest data | A new Vektis year was added with `--skip-models`; run `uv run python pipeline.py` to retrain. |
| `--skip-models` stops: no tuned parameters | First run on this machine; run the pipeline once without `--skip-models`. |
| Pipeline stops listing untranslated Vektis columns | It ran without a terminal; run it interactively once to answer, or edit `data/column_translations.json`. |
| Choropleth cannot load GeoJSON | `data/gemeente_2023.geojson` is missing; it is downloaded from cartomap on first run if the network is available. |
| EDA dashboard stops at the newest actual year | The projection has not been run; run `uv run python pipeline.py`. |
| Old numbers after a rebuild | Results are cached; restart the app. |

## Data sources and credits
- [Vektis Open Data](https://www.vektis.nl/open-data) – claims by postcode3.
  Check Vektis's terms of use before redistributing the raw files.
- CBS StatLine – Health CPI (`060000`,
  [83131ENG](https://opendata.cbs.nl/statline/#/CBS/en/dataset/83131ENG/table)), population
  ([7461BEV](https://www.cbs.nl/nl-nl/cijfers/detail/7461BEV)) and forecast
  ([86041NED](https://www.cbs.nl/nl-nl/cijfers/detail/86041NED)), *Gebieden in
  Nederland 2023*.
- [cartomap](https://cartomap.github.io/nl/) – gemeente boundaries (GeoJSON).
- Regression metric set after Orji & Ukwandu (2024).
