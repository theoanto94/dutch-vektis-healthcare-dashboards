"""Models section of the dashboard: model comparison, diagnostics and explainability.

Pages, filter bar and callbacks of the model results, hosted by `app.py` under
``/models``. It only reads the artifacts the `modeling` package persisted and
never trains anything at runtime. Its callbacks are registered with
`dash.callback` when this module is imported. Component ids that the EDA pages
also use carry an ``m`` prefix (``model-filter-store``, ``mkpi-strip``,
``minsights``, ``mx-*``, ``mf-reset``, ``mshare``) so the two sections never
clash.
"""

from urllib.parse import parse_qs, urlencode

import pandas as pd
from dash import Input, Output, State, callback, ctx, dcc, html
from dash.exceptions import PreventUpdate

from dashboard import model_data as d, shell
from dashboard.model_charts import CHARTS, comparison, dependence_features, plateau
from dashboard.shell import data_table, labelled, panel, row, tile
from dashboard.theme import fmt_eur, fmt_num
from modeling import config

ROOT = "/models"
FILTER_STORE = "model-filter-store"
EXPORT_ROW_LIMIT  = 200_000
PREVIEW_ROW_LIMIT = 2_000

PAGES = {
    ROOT: ("Overview", "bi-grid-1x2",
           "How well the cost rate can be predicted, and where it goes wrong"),
    f"{ROOT}/comparison": ("Model comparison", "bi-trophy",
                           "Accuracy, certainty and training cost of every model"),
    f"{ROOT}/diagnostics": ("Prediction diagnostics", "bi-bullseye",
                            "How the selected model's predictions line up with reality"),
    f"{ROOT}/segments": ("Segmented performance", "bi-layers",
                         "Performance by age, region and cost category"),
    f"{ROOT}/learning": ("Learning curves", "bi-graph-up",
                         "Whether more data would help"),
    f"{ROOT}/shap": ("SHAP explainability", "bi-lightbulb",
                     "What drives the predictions of the tree models"),
    f"{ROOT}/model": ("Model card", "bi-card-text",
                      "One model in detail, against a benchmark"),
    f"{ROOT}/data": ("Data explorer", "bi-table",
                     "Aggregate test performance your way and export it"),
}

# Page-local selectors: name -> (store id, initial value)
SELECTORS = {
    "cmp_metric": ("cmp-metric-store", "rmse"),
    "seg_dim": ("seg-dim-store", "age_group"),
    "seg_metric": ("seg-metric-store", "rmse"),
    "dep_feature": ("dep-feature-store", None),
    "dep_color": ("dep-color-store", None),
    "bench": ("bench-store", "linear"),
}

# From the artifacts, not the config: see model_data._artifact_test_years.
TRAIN_SPAN = config.year_span(d.TRAIN_YEARS)
TEST_SPAN = config.year_span(d.TEST_YEARS)

FOOTER = (f"Models trained on {TRAIN_SPAN}, tested on {TEST_SPAN}. Cost rates in constant 2020 euros "
          "per insured year, weighted by insured years. Source: Vektis · CBS.")


def is_models(path: str) -> bool:
    """Whether *path* belongs to this section."""
    return bool(path) and (path == ROOT or path.startswith(ROOT + "/"))


# Components

def graph_card(chart_id: str, extra=None) -> html.Div:
    """Card of one of this section's charts."""
    return shell.graph_card(CHARTS, chart_id, extra)


def selector(name: str, options: list, value, width: str) -> dcc.Dropdown:
    """Page-local dropdown that remembers its value in a store."""
    return dcc.Dropdown(id=f"sel-{name}", options=options, value=value, clearable=False,
                        searchable=False, maxHeight=380, style={"width": width})


def notice(text: str) -> html.Div:
    """Information line above the charts."""
    return html.Div([shell.icon("bi-info-circle"), html.Span(text)], className="notice")


# Layout

def filter_bar() -> html.Div:
    """Top bar holding the model filters."""
    return html.Div([
        labelled("Model", dcc.Dropdown(
            id="f-model", value=d.DEFAULT_FILTERS["model"], clearable=False, maxHeight=380,
            options=[{"label": d.MODEL_LABELS[m], "value": m} for m in d.available_models()])),
        labelled("Cost category", dcc.Dropdown(
            id="f-target", value=d.TOTAL, clearable=False, maxHeight=380,
            options=[{"label": d.TARGET_LABELS[k], "value": k} for k in d.TARGETS])),
        labelled("Test years", dcc.RangeSlider(
            id="f-years", min=d.YEARS[0], max=d.YEARS[-1], step=1,
            value=[d.YEARS[0], d.YEARS[-1]], marks={y: str(y) for y in d.YEARS},
            allow_direct_input=False)),
        labelled("Age group", dcc.Dropdown(
            id="f-ages", value=[], multi=True, placeholder="All ages", maxHeight=380,
            options=d.AGE_GROUPS)),
        labelled("Region / gemeente", dcc.Dropdown(
            id="f-regions", value=[], multi=True, placeholder="All gemeenten", maxHeight=380,
            options=d.REGION_OPTIONS)),
        shell.filter_actions("m"),
    ], className="filterbar filterbar-models")


ABOUT = [
    ("Task", "Predict the real cost rate (constant 2020 euros per insured year) of every "
             f"postcode area × age band × gender × year cell, for total cost and "
             f"{len(config.COST_COLUMNS)} categories."),
    ("Split", f"Models are trained and tuned on {TRAIN_SPAN} only, with K-fold cross-validation. "
              f"{TEST_SPAN} is a temporal hold-out, so every test figure is a forecast. "
              f"Each retraining holds out the latest {config.TEST_WINDOW} Vektis years"
              + (f" (now {config.year_span(config.TEST_YEARS)}; these models predate "
                 "that, rerun pipeline.py to retrain)." if d.STALE else ".")),
    ("Weighting", "All metrics weight cells by insured years."),
    ("R², RMSE, MAE", "Share of variance explained, and the error in euros; RMSE penalises large "
                      "errors more."),
    ("MAPE", f"Mean percentage error over cells with an actual of at least "
             f"€{config.MAPE_FLOOR_EUR:.0f}, as it is undefined near zero."),
    ("Mean residual", "Actual minus predicted: a positive value means the model under-predicts."),
    ("Stacked ensemble", "Ridge regression on the out-of-fold predictions of XGBoost, LightGBM, "
                         "CatBoost and Random Forest."),
    ("SHAP", "Exact TreeSHAP of the total cost rate, computed offline on a shared held-out "
             "sample. Linear models are read from their coefficients; the stack sees base "
             "predictions rather than features, so it has no SHAP values."),
    ("Sources", "Vektis postcode-3 healthcare claims · CBS. Metric set follows Orji & Ukwandu "
                "(2024)."),
]


def page_overview(f: dict, sel: dict) -> list:
    """Layout of the overview page."""
    insights = panel("Key findings", "Computed from the current filters",
                     html.Div(id="minsights"))
    return [
        html.Div(id="mkpi-strip"),
        row((insights, 5), (graph_card("chart-m-o-gain"), 7)),
        row((graph_card("chart-m-o-level"), 6), (graph_card("chart-m-o-drift"), 6)),
        row((graph_card("chart-m-o-share"), 6), (graph_card("chart-m-o-category"), 6)),
    ]


def page_comparison(f: dict, sel: dict) -> list:
    """Layout of Tab 1 (model comparison)."""
    return [
        notice("Cards 1.1 and 1.2 score the full test set for the selected cost category; the "
               "year, age and region filters apply on the other pages."),
        row((panel("Test metrics", "Best value per column highlighted; selected model in bold",
                   html.Div(id="table-1-1"), num="1.1"), 7),
            (graph_card("chart-m-1-2", selector("cmp_metric", d.METRIC_OPTIONS,
                                                sel["cmp_metric"], "136px")), 5)),
        row((graph_card("chart-m-1-4"), 6), (graph_card("chart-m-1-5"), 6)),
        row((panel("Computational cost", "In the style of Orji & Ukwandu (2024), Table 7",
                   html.Div(id="table-1-3"), num="1.3"), 12)),
    ]


def page_diagnostics(f: dict, sel: dict) -> list:
    """Layout of Tab 2 (prediction diagnostics)."""
    return [
        html.Div(id="mkpi-strip"),
        row((graph_card("chart-m-2-1"), 12)),
        row((graph_card("chart-m-2-3"), 6), (graph_card("chart-m-2-4"), 6)),
        row((graph_card("chart-m-2-5"), 6), (graph_card("chart-m-2-6"), 6)),
    ]


def page_segments(f: dict, sel: dict) -> list:
    """Layout of Tab 3 (segmented performance)."""
    return [
        html.Div(id="mkpi-strip"),
        row((panel("Segmented metrics", "Every model under the current filters",
                   html.Div(id="table-3-1"), num="3.1"), 12)),
        html.Div([
            html.Span("Segment by"),
            selector("seg_dim", [{"label": "Age group", "value": "age_group"},
                                 {"label": "Region (gemeente)", "value": "gementee"},
                                 {"label": "Cost category", "value": "target"}],
                     sel["seg_dim"], "200px"),
            html.Span("Metric"),
            selector("seg_metric", d.METRIC_OPTIONS, sel["seg_metric"], "136px"),
            html.Span("Applies to cards 3.2 to 3.4.", className="hint"),
        ], className="inline-control"),
        row((graph_card("chart-m-3-2"), 6), (graph_card("chart-m-3-3"), 6)),
        row((graph_card("chart-m-3-4"), 12)),
        row((graph_card("chart-m-3-5"), 12)),
    ]


def page_learning(f: dict, sel: dict) -> list:
    """Layout of Tab 4 (learning curves)."""
    return [row((graph_card("chart-m-5-1"), 12)),
            html.Div(id="note-5-2"),
            row((graph_card("chart-m-5-3"), 12))]


def page_shap(f: dict, sel: dict) -> list:
    """Layout of Tab 5 (SHAP), from the pre-computed matrices only."""
    model = d.shap_model(f)
    if model is None:
        return [notice("No SHAP artifacts found. Run `uv run python -m modeling.shap_compute` "
                       "first.")]
    feature, color = dependence_features({**f, **sel})
    options = [{"label": d.SHAP_LABELS[k], "value": k}
               for k in d.mean_abs_shap(d.shap_matrix(model)).index]
    controls = html.Div([
        html.Span("Feature", className="hint"),
        selector("dep_feature", options, feature, "170px"),
        html.Span("colour by", className="hint"),
        selector("dep_color", [{"label": "None", "value": "none"}] + options, color, "170px"),
    ], className="card-actions card-controls")
    return [
        html.Div(id="note-shap"),
        row((graph_card("chart-m-6-1"), 7), (graph_card("chart-m-6-2"), 5)),
        row((graph_card("chart-m-6-3"), 12)),
        row((graph_card("chart-m-6-4", controls), 12)),
        row((graph_card("chart-m-6-5"), 5), (graph_card("chart-m-6-6"), 7)),
    ]


def page_model(f: dict, sel: dict) -> list:
    """Layout of the model card."""
    return [
        html.Div([html.Span("Benchmark"), selector(
            "bench", [{"label": d.MODEL_LABELS[m], "value": m} for m in d.available_models()],
            sel["bench"], "220px"),
            html.Span("The model itself is the one in the filter bar.", className="hint")],
            className="inline-control"),
        html.Div(id="model-tiles"),
        row((graph_card("chart-m-7-1"), 6), (graph_card("chart-m-7-2"), 6)),
        row((panel("Configuration", f"Chosen by grid search with K-fold CV on {TRAIN_SPAN}",
                   html.Div(id="table-7-3"), num="7.3"), 4),
            (panel("Metrics per cost category", "Full test set; rank among all models by RMSE",
                   html.Div(id="table-7-4"), num="7.4"), 8)),
    ]


def page_data(f: dict, sel: dict) -> list:
    """Layout of the data explorer."""
    return [shell.explorer_panel(d.EXPLORER_DIMS, ["model"], prefix="mx")]


BUILDERS = {ROOT: page_overview, f"{ROOT}/comparison": page_comparison,
            f"{ROOT}/diagnostics": page_diagnostics, f"{ROOT}/segments": page_segments,
            f"{ROOT}/learning": page_learning, f"{ROOT}/shap": page_shap,
            f"{ROOT}/model": page_model, f"{ROOT}/data": page_data}


def body(path: str, f: dict, sel: dict):
    """Body of the model page at *path*; *sel* holds the page-local selections."""
    if not d.ready():
        return notice("No model artifacts found. Run `uv run python -m modeling.train`, "
                      "`-m modeling.tier4_stacking`, then `-m modeling.evaluate` first.")
    return BUILDERS.get(path, page_overview)(f or d.DEFAULT_FILTERS, sel)


def head(path: str, f: dict) -> list:
    """Page title and the filters in force."""
    name, _, text = PAGES.get(path, PAGES[ROOT])
    total_only = path in (f"{ROOT}/shap", f"{ROOT}/learning")
    chips = [d.MODEL_LABELS[f["model"]],
             d.TARGET_LABELS[d.TOTAL if total_only else f["target"]]]
    if path not in (f"{ROOT}/comparison", f"{ROOT}/learning"):
        chips.append(f"{f['year_min']}–{f['year_max']}" if f["year_min"] != f["year_max"]
                     else str(f["year_min"]))
        if f["age_groups"]:
            chips.append("Age " + shell.listed(sorted(f["age_groups"]), "bands"))
        if f["regions"]:
            chips.append(shell.listed([d.REGION_NAME[r] for r in f["regions"]], "gemeenten"))
    return shell.title_bar(name, text, chips)


def _register_selector(name: str, store: str) -> None:
    """Remember the value of the page-local dropdown *name*."""
    @callback(Output(store, "data"), Input(f"sel-{name}", "value"))
    def remember(value):
        return value


for _name, (_store, _) in SELECTORS.items():
    _register_selector(_name, _store)


# Shared filter state

def filters_to_query(f: dict) -> str:
    """Query string of a shared link."""
    q = [("model", f["model"]), ("target", f["target"]), ("from", f["year_min"]),
         ("to", f["year_max"])]
    q += [("age", a) for a in f["age_groups"]]
    q += [("region", c) for c, g in d.REGION_BY_CODE.items() if g in f["regions"]]
    return urlencode(q)


def filters_from_query(search: str) -> dict:
    """Filter values in a shared link; anything unknown is ignored."""
    q = parse_qs((search or "").lstrip("?"))
    out = dict(d.DEFAULT_FILTERS)
    if q.get("model", [""])[0] in d.available_models():
        out["model"] = q["model"][0]
    if q.get("target", [""])[0] in d.TARGETS:
        out["target"] = q["target"][0]
    try:
        lo, hi = int(q["from"][0]), int(q["to"][0])
        if d.YEARS[0] <= lo <= hi <= d.YEARS[-1]:
            out.update(year_min=lo, year_max=hi)
    except (KeyError, ValueError):
        pass
    out["age_groups"] = [a for a in q.get("age", []) if a in d.AGE_GROUPS]
    out["regions"] = [d.REGION_BY_CODE[c] for c in q.get("region", []) if c in d.REGION_BY_CODE]
    return out


@callback(
    Output("f-model", "value"), Output("f-target", "value"), Output("f-years", "value"),
    Output("f-regions", "value"), Output("f-ages", "value"),
    Input("url", "search"), Input("mf-reset", "n_clicks"), State("url", "pathname"),
)
def set_filters(search, _reset, path):
    """Write the filter controls from a shared link or the reset button."""
    if ctx.triggered_id == "mf-reset":
        f = d.DEFAULT_FILTERS
    elif search and is_models(path):
        f = filters_from_query(search)
    else:
        raise PreventUpdate
    return (f["model"], f["target"], [f["year_min"], f["year_max"]], f["regions"],
            f["age_groups"])


@callback(
    Output(FILTER_STORE, "data"),
    Input("f-model", "value"), Input("f-target", "value"), Input("f-years", "value"),
    Input("f-regions", "value"), Input("f-ages", "value"),
)
def update_filter_store(model, target, years, regions, ages):
    """Collect the filter controls into the model filter store."""
    years = years or [d.YEARS[0], d.YEARS[-1]]
    f = {"model": model, "target": target, "year_min": years[0], "year_max": years[1],
         "regions": regions or [], "age_groups": ages or []}
    return {**f, "query": filters_to_query(f)}


@callback(Output("f-target", "disabled"), Output("f-target", "className"),
          Input("url", "pathname"))
def toggle_target_filter(path):
    """Grey out the cost category where only the total is explained."""
    off = path in (f"{ROOT}/shap", f"{ROOT}/learning")
    return off, "opacity-50" if off else ""


# KPI strip and findings

def rank_of(df: pd.DataFrame, model: str, metric: str) -> str:
    """Rank of *model* among all on *metric*."""
    s = df[metric].dropna()
    if model not in s.index:
        return "not scored"
    place = int(s.rank(method="min", ascending=d.METRICS[metric][2])[model])
    return f"rank {place} of {len(s)}"


@callback(Output("mkpi-strip", "children"), Input(FILTER_STORE, "data"))
def kpi_strip(f):
    """KPI tiles of the selected model under the active filters."""
    if not f:
        raise PreventUpdate
    df = d.by_model(f)
    if df.empty or f["model"] not in df.index:
        return html.Div("No predictions for the current filters.", className="panel hint")
    r = df.loc[f["model"]]
    tiles = []
    for metric, (label, _, _) in d.METRICS.items():
        best = d.best_of(df[metric].dropna(), metric) if df[metric].notna().any() else None
        sub = rank_of(df, f["model"], metric)
        if best is not None and best != f["model"]:
            sub += f" · best {d.fmt_metric(metric, df.loc[best, metric])}"
        tiles.append(tile(label.split(" (")[0], d.fmt_metric(metric, r[metric]), sub))
    word = "under-predicts" if r["bias"] > 0 else "over-predicts"
    tiles.append(tile("Mean residual",
                      f"{r['bias_pct']:+.1f}%" if pd.notna(r["bias_pct"]) else "—",
                      f"{word} by {fmt_eur(abs(r['bias']))}"))
    return html.Div(tiles, className="tiles")


@callback(Output("minsights", "children"), Input(FILTER_STORE, "data"))
def insights(f):
    """Plain-language findings computed from the active filters."""
    if not f:
        raise PreventUpdate
    return shell.findings_list(findings(f))


def findings(f: dict) -> list:
    """(icon, headline, sentence) of each finding the filters allow."""
    out = []
    df = d.by_model(f)
    name = d.MODEL_LABELS[f["model"]]
    if df.empty or f["model"] not in df.index:
        return out
    rmse = df["rmse"].dropna().sort_values()
    if len(rmse) > 1:
        best, second = rmse.index[0], rmse.index[1]
        out.append(("bi-trophy", f"{d.MODEL_LABELS[best]} has the lowest RMSE",
                    f"{fmt_eur(rmse.iloc[0])}, ahead of {d.MODEL_LABELS[second]} at "
                    f"{fmt_eur(rmse.iloc[1])}."))
        if "linear" in rmse.index and rmse["linear"] > 0 and f["model"] != "linear":
            gain = (1 - rmse[f["model"]] / rmse["linear"]) * 100
            word = "lower" if gain >= 0 else "higher"
            out.append(("bi-graph-down-arrow", f"{abs(gain):.0f}% {word} error than linear",
                        f"{name} reaches {fmt_eur(rmse[f['model']])} where linear regression "
                        f"reaches {fmt_eur(rmse['linear'])}."))
    yr = d.metrics(f, by=["year"], models=[f["model"]]).dropna(subset=["bias_pct"])
    if not yr.empty:
        a, b = yr.iloc[0], yr.iloc[-1]
        def level(r):
            return f"{abs(r['bias_pct']):.1f}% {'below' if r['bias'] > 0 else 'above'}"
        text = f"{name} predicts {level(b)} the actual level in {b['year']:.0f}"
        text += f", after {level(a)} in {a['year']:.0f}." if len(yr) > 1 else "."
        out.append(("bi-arrow-down-up", "Level of the predictions", text))
    if not f["age_groups"]:
        ages = d.metrics(f, by=["age_group"], models=[f["model"]])
        old = ages["age_group"] >= "75-79"
        if ages["sse"].sum() > 0 and old.any():
            err = ages.loc[old, "sse"].sum() / ages["sse"].sum() * 100
            pop = ages.loc[old, "exposure"].sum() / ages["exposure"].sum() * 100
            out.append(("bi-people", f"{err:.0f}% of squared error at age 75+",
                        f"This group makes up {pop:.0f}% of insured years."))
    cats = d.metrics(f, by=["target"], models=[f["model"]], targets=d.TARGETS)
    cats = cats[(cats["target"] != d.TOTAL) & cats["r2"].notna()].sort_values("r2")
    if len(cats) > 1:
        lo, hi = cats.iloc[0], cats.iloc[-1]
        out.append(("bi-pie-chart", "Easiest and hardest category",
                    f"{d.TARGET_LABELS[hi['target']]} is the most predictable (R² "
                    f"{hi['r2']:.2f}), {d.TARGET_LABELS[lo['target']]} the least "
                    f"({lo['r2']:.2f})."))
    model = d.shap_model(f)
    if model:
        s = d.mean_abs_shap(d.shap_matrix(model))
        out.append(("bi-lightbulb", f"{d.SHAP_LABELS[s.index[0]]} drives the total cost rate",
                    f"In {d.MODEL_LABELS[model]} it moves the prediction by {fmt_eur(s.iloc[0])} "
                    f"on average, against {fmt_eur(s.iloc[1])} for "
                    f"{d.SHAP_LABELS[s.index[1]].lower()}."))
    return out


# Tables

DECIMALS = {v[0]: v[1] for v in d.METRICS.values()}


def metric_table(df: pd.DataFrame, f: dict, extra: dict = None):
    """Metrics per model, best value per column highlighted, selected model bold."""
    if df.empty:
        return html.Div("No data for the current filters.", className="hint")
    show = df[[*d.METRICS, *(extra or {})]].rename(
        columns={**{k: v[0] for k, v in d.METRICS.items()}, **(extra or {})})
    show.insert(0, "Model", [d.MODEL_LABELS[m] for m in df.index])
    styles = [{"if": {"filter_query": f'{{Model}} = "{d.MODEL_LABELS[f["model"]]}"'},
               "fontWeight": "700"}]
    for k, (label, _, _) in d.METRICS.items():
        if df[k].notna().any():
            best = d.MODEL_LABELS[d.best_of(df[k].dropna(), k)]
            styles.append({"if": {"filter_query": f'{{Model}} = "{best}"', "column_id": label},
                           "backgroundColor": "var(--accent-wash)", "color": "var(--accent-ink)",
                           "fontWeight": "700"})
    return data_table(show, decimals=DECIMALS, style_data_conditional=styles)


@callback(Output("table-1-1", "children"), Input(FILTER_STORE, "data"))
def table_1_1(f):
    """1.1 Test metrics per model on the full test set."""
    if not f:
        raise PreventUpdate
    return metric_table(comparison(f), f)


@callback(Output("table-1-3", "children"), Input(FILTER_STORE, "data"))
def table_1_3(f):
    """1.3 Computational cost per model."""
    tm = d.timings()
    if tm.empty:
        return html.Div("No timing records.", className="hint")
    cols = {"model": "Model", "train_seconds_total": "Train time (s, all targets)",
            "train_seconds_per_target": "Train time (s/target)",
            "peak_python_memory_mb": "Peak Python memory (MB)", "model_size_mb": "Model size (MB)"}
    show = tm[[c for c in cols if c in tm]].rename(columns=cols)
    show["Model"] = show["Model"].map(d.MODEL_LABELS)
    return data_table(show, decimals={c: 1 for c in show.columns if c.endswith("(MB)")})


@callback(Output("table-3-1", "children"), Input(FILTER_STORE, "data"))
def table_3_1(f):
    """3.1 Metrics per model under the active filters."""
    if not f:
        raise PreventUpdate
    return metric_table(d.by_model(f), f, {"n": "Cells"})


# Learning curves and SHAP notes

@callback(Output("note-5-2", "children"), Input(FILTER_STORE, "data"))
def note_5_2(f):
    """5.2 Plateau check of the selected model's learning curve."""
    if not f:
        raise PreventUpdate
    if f["model"] == d.STACK_KEY:
        return notice("5.2 · The stacked meta-model has no learning curve of its own; shown are "
                      "the CV curves of its base learners. Select a base model for its full "
                      "train-vs-CV curve.")
    text, done = plateau(f["model"])
    if text is None:
        return None
    return html.Div([shell.icon("bi-check-circle-fill" if done else "bi-arrow-up-right-circle"),
                     html.Span("5.2 · " + text)],
                    className="notice notice-good" if done else "notice")


@callback(Output("note-shap", "children"), Input(FILTER_STORE, "data"))
def note_shap(f):
    """Scope of the SHAP page."""
    model = d.shap_model(f) if f else None
    if model is None:
        raise PreventUpdate
    text = (f"SHAP explains the total real cost rate, so the cost-category filter is off here. "
            f"Exact TreeSHAP on a shared {len(d.shap_matrix(model)):,}-instance held-out sample.")
    out = [notice(text)]
    if f["model"] != model:
        out.append(notice(f"SHAP covers Random Forest, XGBoost, LightGBM and CatBoost. "
                          f"{d.MODEL_LABELS[f['model']]} is out of scope, so "
                          f"{d.MODEL_LABELS[model]} is shown."))
    return out


# Model card

@callback(Output("model-tiles", "children"), Input(FILTER_STORE, "data"))
def model_tiles(f):
    """Headline figures of the selected model."""
    if not f:
        raise PreventUpdate
    p, ov = d.params(f["model"]), comparison({**f, "target": d.TOTAL})
    tm = d.timings()
    tm = tm[tm["model"] == f["model"]] if not tm.empty else tm
    cv = p.get("cv_rmse")
    tiles = [tile("Family", d.TIERS[f["model"]], "Ridge on base learners" if
                  f["model"] == d.STACK_KEY else f"{p.get('n_candidates', 0)} candidates tuned")]
    tiles.append(tile("CV RMSE", fmt_eur(cv) if cv else "—",
                      f"total cost, {TRAIN_SPAN} folds" if cv else "not recorded for this model"))
    if f["model"] in ov.index:
        r = ov.loc[f["model"]]
        tiles.append(tile("Test RMSE", fmt_eur(r["rmse"]),
                          f"total cost, {TEST_SPAN} · {rank_of(ov, f['model'], 'rmse')}"))
        tiles.append(tile("Test R²", f"{r['r2']:.3f}",
                          f"total cost · {rank_of(ov, f['model'], 'r2')}"))
    if not tm.empty:
        r = tm.iloc[0]
        tiles.append(tile("Training time", f"{fmt_num(r['train_seconds_total'])} s",
                          f"all targets · {r['model_size_mb']:,.1f} MB on disk"))
    return html.Div(tiles, className="tiles")


@callback(Output("table-7-3", "children"), Input(FILTER_STORE, "data"))
def table_7_3(f):
    """7.3 Configuration of the selected model."""
    if not f:
        raise PreventUpdate
    p = d.params(f["model"])
    items = [(k, "none" if v is None else v) for k, v in p.get("best_params", {}).items()]
    if f["model"] == d.STACK_KEY:
        items = [("base learner", d.MODEL_LABELS[m]) for m in p.get("base_learners", [])]
        items.append(("meta-learner", str(p.get("meta_learner", "")).capitalize()))
    if p.get("tune_seconds"):
        items.append(("tuning time (s)", f"{p['tune_seconds']:,.0f}"))
    if not items:
        return html.Div("This model has no hyperparameters to tune.", className="hint")
    # Text, as values mix numbers and words.
    return data_table(pd.DataFrame([(k, str(v)) for k, v in items],
                                   columns=["Setting", "Value"]), sort_action="none")


@callback(Output("table-7-4", "children"), Input(FILTER_STORE, "data"))
def table_7_4(f):
    """7.4 Full-test-set metrics of the selected model per cost category."""
    if not f:
        raise PreventUpdate
    ov = d.overall().copy()
    ov["rank"] = ov.groupby("target")["rmse"].rank(method="min")
    ov = ov[ov["model"] == f["model"]].set_index("target").reindex(d.TARGETS).reset_index()
    show = ov[["target", *d.METRICS, "rank"]].rename(
        columns={"target": "Cost category", "rank": "Rank",
                 **{k: v[0] for k, v in d.METRICS.items()}})
    show["Cost category"] = show["Cost category"].map(d.TARGET_LABELS)
    return data_table(show, decimals={**DECIMALS, "RMSE (€)": 1, "MAE (€)": 1, "Rank": 0},
                      page_size=12)


# Data explorer

EXPLORER_DECIMALS = {"R²": 3, "Cells": 0, "Insured years": 0}


@callback(Output("mx-table", "children"), Input(FILTER_STORE, "data"),
          Input("mx-dims", "value"))
def explorer_table(f, dims):
    """Preview of the aggregated test performance."""
    if not f:
        raise PreventUpdate
    df = d.explorer(f, dims or [], PREVIEW_ROW_LIMIT + 1)
    if df.empty:
        return html.Div("No data for the current filters.", className="hint")
    capped = len(df) > PREVIEW_ROW_LIMIT
    text = (f"Showing the first {PREVIEW_ROW_LIMIT:,} rows; the export holds up to "
            f"{EXPORT_ROW_LIMIT:,}." if capped else f"{len(df):,} rows")
    if "model" not in (dims or []):
        text += f" · {d.MODEL_LABELS[f['model']]}"
    return [html.Div(text, className="hint mb-2"),
            data_table(df.head(PREVIEW_ROW_LIMIT).round(4), decimals=EXPLORER_DECIMALS)]


@callback(Output("download", "data", allow_duplicate=True), Input("mx-export", "n_clicks"),
          State(FILTER_STORE, "data"), State("mx-dims", "value"),
          prevent_initial_call=True)
def export_explorer(n, f, dims):
    """Download the aggregated test performance."""
    if not n or not f:
        raise PreventUpdate
    df = d.explorer(f, dims or [], EXPORT_ROW_LIMIT)
    return dcc.send_data_frame(df.to_csv, "model_performance.csv", index=False)
