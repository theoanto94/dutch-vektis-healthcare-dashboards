# Dutch Vektis Healthcare Dashboards

![Explore section: KPI cards, key findings and the 2011-2030 cost trajectory](docs/dashboard-explore.jpg)

![Models section: test metrics, key findings and the improvement over linear regression](docs/dashboard-models.jpg)

One interactive [Plotly Dash](https://dash.plotly.com/) dashboard for exploring
and modelling Dutch health-insurance costs, built on the
[Vektis Open Data](https://www.vektis.nl/open-data) at the
**3-digit postal code × age band × gender × year** level (2011–2023, 23 care
categories, costs deflated to 2020 euros). Run it with
`uv run python app.py` (port 8050). The sidebar has two sections, each with its
own filter bar:

| Section | Paths | What it is for |
|---|---|---|
| **Explore** | `/`, `/temporal`, … | Overview, temporal trends, demographics, geography (choropleth by gemeente, PC3 map), gemeente profile benchmarked against the Netherlands, data explorer with export. Optionally extends to **2030** with a projection. |
| **Models** | `/models/...` | Compare 9 models plus a stacked ensemble: metrics, prediction diagnostics, segmented performance, learning curves, **SHAP** feature attributions, model card. |

Behind them sits a complete, reproducible pipeline: DuckDB database build,
model tuning/training/stacking, TreeSHAP, and a lag-based 2024–2030 projection.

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
  across all views. Projected years (2024–2030) are drawn distinctly.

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

Models are trained on **2011–2020** and evaluated once on the held-out
**2021–2023** (a temporal hold-out; all cross-validation stays inside the
training years). The target is the real cost rate per insured-year across 24
targets (total + 23 categories).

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

### 2. Get the Vektis data
The 13 yearly claims files (~20 MB each) are **not stored in this repository**.
The small lookup files (CPI index, postcode lookup, gemeente codes, GeoJSON,
CBS population extract) are included in `data/`.

1. Download the *postcode3* CSV for each year 2011–2023 from
   <https://www.vektis.nl/open-data>.
2. Save them in `data/` as `<year>_postcode3.csv` (e.g. `2019_postcode3.csv`).
3. Build the database. This translates the Dutch headers to English
   (non-destructively, originals are untouched) and creates `identifier.db`:

```bash
uv run python preprocessing.py build-from 'data/*_postcode3.csv'
```

If you already have English-header files named `<year>_postcode3_en.csv`, run
`uv run python preprocessing.py` instead. The build takes a few minutes.

### 3. Run the dashboard
```bash
uv run python app.py        # http://127.0.0.1:8050
```

### 4. (Optional) Train the models for the Models section
```bash
uv run python -m modeling.run_all        # tune -> train -> stack -> evaluate   (hours)
uv run python -m modeling.shap_compute   # TreeSHAP matrices for the SHAP page
```
Then open the **Models** section of the dashboard (`/models`).
Tuned parameters are cached, so stages can be re-run individually
(`modeling.tune`, `modeling.train`, `modeling.tier4_stacking`,
`modeling.evaluate`); each accepts model keys to work on a subset, e.g.
`uv run python -m modeling.train ridge_ag`. The Models section **only reads
`artifacts/`; it never trains**, so its pages stay empty until the pipeline has
run.

### 5. (Optional) 2024–2030 projection
```bash
uv run python -m modeling.temporal.run_all
```
Runs lag-based forecasting experiments (persistence, Ridge, LightGBM, XGBoost,
with and without the COVID years), refits the deployed configuration and
projects 2024–2030, growing each cell's exposure by CBS age × sex population
forecasts. It writes `claims_forecast` and a `claims_extended` view into
`identifier.db`; the EDA dashboard then picks the projected years up
automatically. **Stop the dashboard first** (DuckDB write lock).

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
preprocessing.py          header translation + DuckDB build
eda_analysis.py           Marimo exploration notebook
modeling/                 config, encoders, tiers 1-4, tuning, evaluation, SHAP,
                          bootstrap CIs, audits
modeling/temporal/        2024-2030 projection track
data/                     lookups + CBS extract (yearly Vektis files go here, untracked)
tests/                    pytest suite (synthetic data)
```

## Development
```bash
uv run pytest             # synthetic data, no database needed
uv run ruff check .       # rule set pinned in pyproject.toml
```

## Adding a newer Vektis year
Download the new postcode3 CSV, save it as `data/<year>_postcode3.csv`, run
`uv run python preprocessing.py translate 'data/*_postcode3.csv'` and read the
warnings: unknown columns are left as-is, never dropped, and need an entry in
`TRANSLATION_MAP` (and `COST_CATEGORIES` for a new cost category). The CPI file
in `data/` must also cover the new year. Rebuild the database afterwards.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Library not loaded: @rpath/libomp.dylib` | `brew install libomp` |
| `Could not set lock on file "identifier.db"` | Another dashboard or notebook holds the database; stop it. |
| Models section pages are empty | `artifacts/` is missing; run `modeling.run_all` (and `modeling.shap_compute`). |
| Choropleth cannot load GeoJSON | `data/gemeente_2023.geojson` is missing; it is downloaded from cartomap on first run if the network is available. |
| EDA dashboard stops at 2023 | The projection has not been run (step 5). |
| Old numbers after a rebuild | Results are cached; restart the app. |

## Data sources and credits
- [Vektis Open Data](https://www.vektis.nl/open-data) – claims by postcode3.
  Check Vektis's terms of use before redistributing the raw files.
- CBS StatLine – Health CPI (`060000`), population
  ([7461BEV](https://www.cbs.nl/nl-nl/cijfers/detail/7461BEV)) and forecast
  ([86041NED](https://www.cbs.nl/nl-nl/cijfers/detail/86041NED)), *Gebieden in
  Nederland 2023*.
- [cartomap](https://cartomap.github.io/nl/) – gemeente boundaries (GeoJSON).
- Regression metric set after Orji & Ukwandu (2024).
