"""
Dutch Healthcare Cost Explorer — Plotly Dash dashboard.

One dashboard with two sidebar sections: *Explore* (the EDA pages, below) and
*Models* (model comparison, diagnostics and SHAP, in `dashboard.model_pages`
under ``/models``). The EDA data comes from `identifier.db` (built by
`preprocessing.py`), the model results from the artifacts of `modeling`. Data
access, styling and charts live in the `dashboard` package; this module holds
the EDA layout and callbacks and hosts both sections.
Run with: `uv run python app.py` then open http://127.0.0.1:8050
"""

from urllib.parse import parse_qs, urlencode

import pandas as pd
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from dashboard import data as d, model_charts, model_pages, shell
from dashboard.charts import CHARTS
from dashboard.registry import Registry
from dashboard.shell import data_table, labelled, panel, row, tile
from dashboard.theme import fmt_eur, fmt_num, sparkline

EXPORT_ROW_LIMIT  = 200_000
PREVIEW_ROW_LIMIT = 2_000
YEARS_FIRST, YEARS_LAST = d.YEARS[0], d.YEARS[-1]

PAGES = {
    "/": ("Overview", "bi-grid-1x2",
          "The state of Dutch healthcare spending at a glance"),
    "/temporal": ("Temporal trends", "bi-graph-up",
                  "How cost rates, totals and the care mix develop over time"),
    "/demographics": ("Demographics", "bi-people",
                      "How cost varies with age and gender"),
    "/geographic": ("Geographic", "bi-map",
                    "Regional differences by gemeente and postal code area"),
    "/profile": ("Gemeente profile", "bi-geo-alt",
                 "One gemeente benchmarked against the Netherlands"),
    "/data": ("Data explorer", "bi-table",
              "Aggregate the filtered data your way and export it"),
}

DEFAULT_PROFILE = next((g for g in d.GEMENTEES if d.GEMEENTE_NAME[g] == "Amsterdam"),
                       d.GEMENTEES[0])


# Components

def graph_card(chart_id: str, extra=None) -> html.Div:
    """Card of one of this dashboard's charts."""
    return shell.graph_card(CHARTS, chart_id, extra)


def delta(now: float, before: float, versus: str) -> str:
    """Signed change between two values; neutral, as higher cost is not good or bad."""
    if not before:
        return f"no {versus} value to compare"
    pct = (now / before - 1) * 100
    return f"{'▲' if pct >= 0 else '▼'} {abs(pct):.1f}% vs {versus}"


# Layout

def _year_marks() -> dict:
    """Slider marks at the first, last actual and last year."""
    return {y: str(y) for y in (YEARS_FIRST, d.ACTUAL_MAX_YEAR, YEARS_LAST)}


def _presets() -> dict:
    """Year ranges offered as one-click presets."""
    presets = {"All": [YEARS_FIRST, YEARS_LAST]}
    if d.HAS_FORECAST:
        presets["Actual"] = [YEARS_FIRST, d.ACTUAL_MAX_YEAR]
    presets["Last 5"] = [d.ACTUAL_MAX_YEAR - 4, d.ACTUAL_MAX_YEAR]
    if d.HAS_FORECAST:
        presets["Projection"] = [d.ACTUAL_MAX_YEAR, YEARS_LAST]
    return presets


PRESETS = _presets()


def filter_bar() -> html.Div:
    """Persistent top bar holding the global filters."""
    presets = html.Div([
        html.Button(name, id={"type": "preset", "name": name}, className="preset")
        for name in PRESETS
    ], className="presets")
    return html.Div([
        labelled("Year range", dcc.RangeSlider(
            id="f-year", min=YEARS_FIRST, max=YEARS_LAST, step=1,
            value=[YEARS_FIRST, YEARS_LAST], marks=_year_marks(),
            allowCross=False, allow_direct_input=False,
            tooltip={"placement": "bottom", "always_visible": False},
        ), presets),
        labelled("Gender", dcc.Dropdown(
            id="f-gender", value="ALL", clearable=False, searchable=False,
            options=[{"label": "All", "value": "ALL"}, {"label": "Female", "value": "V"},
                     {"label": "Male", "value": "M"}])),
        labelled("Age group", dcc.Dropdown(
            id="f-age", value=[], multi=True, placeholder="All ages", maxHeight=380,
            options=d.AGE_GROUPS)),
        labelled("Care category", dcc.Dropdown(
            id="f-category", value="ALL", clearable=False, maxHeight=380,
            options=[{"label": k, "value": v} for k, v in d.COST_CATEGORIES.items()])),
        labelled("Region / gemeente", dcc.Dropdown(
            id="f-gementee", value=[], multi=True, placeholder="All gemeenten", maxHeight=380,
            options=d.GEMEENTE_OPTIONS)),
        shell.filter_actions(),
    ], className="filterbar")


def about() -> list:
    """Definitions and sources, as (heading, text)."""
    items = [
        ("Cost rate", "Every rate is total real cost divided by insured years: insured persons "
                      "weighted by how long they were enrolled in the year. Averages over "
                      "regions, ages or years weight by insured years."),
        ("Real euros", "All amounts are in constant 2020 euros, deflated with the CBS health "
                       "price index (060000)."),
        ("Total cost", f"The sum of {len(d.COST_COLUMNS)} care categories. The four mental-health components "
                       "reported after 2021 are already inside the mental-health total and are "
                       "not added again."),
        ("Headline year", "Single-year figures report the last actual year in the selected "
                          "range. If the range holds only projected years, the last of those."),
        ("Case-mix index", "Observed cost divided by the cost expected if every age × sex cell "
                           "had the national rate, with the Netherlands at 100. It removes the "
                           "effect of a gemeente's age and sex mix, not of health or income."),
        ("Coverage", "Claims of the insured population per 3-digit postal code, age band and "
                     "gender. Gemeente comes from a postal-code lookup; areas without a match "
                     "count nationally but not in gemeente views."),
    ]
    if d.HAS_FORECAST:
        items.insert(4, ("Projection", f"{d.ACTUAL_MAX_YEAR + 1}–{YEARS_LAST} values are model "
                         "projections, not observations, and are drawn dashed or faded. Exposure "
                         "grows with CBS population factors by age and sex."))
    items.append(("Sources", "Vektis postcode-3 healthcare claims · CBS Gebieden in Nederland "
                  "2023 · CBS CPI · cartomap municipality boundaries"))
    return items


def page_overview() -> list:
    """Layout of the overview page."""
    insights = panel("Key findings", "Computed from the current filters",
                     html.Div(id="insights"))
    return [
        html.Div(id="kpi-strip"),
        row((insights, 5), (graph_card("chart-ov-index"), 7)),
        row((graph_card("chart-ov-cat"), 6), (graph_card("chart-ov-movers"), 6)),
        row((graph_card("chart-ov-age"), 6), (graph_card("chart-ov-regions"), 6)),
    ]


def page_temporal() -> list:
    """Layout of Tab 1 (temporal trends)."""
    return [
        html.Div(id="kpi-strip"),
        row((graph_card("chart-1-1"), 6), (graph_card("chart-1-total"), 6)),
        row((graph_card("chart-1-2"), 12)),
        row((graph_card("chart-1-3"), 6), (graph_card("chart-1-catgrowth"), 6)),
    ]


def page_demographics(age_year: int) -> list:
    """Layout of Tab 2 (demographics), including its year selector."""
    year = dcc.Dropdown(
        id="age-grad-year", value=age_year, clearable=False, searchable=False,
        options=[{"label": f"{y} (proj.)" if d.is_projected(y) else str(y), "value": y}
                 for y in d.YEARS], style={"width": "132px"})
    return [
        html.Div(id="kpi-strip"),
        row((graph_card("chart-2-1"), 12)),
        row((graph_card("chart-2-2"), 6), (graph_card("chart-2-3", extra=year), 6)),
        row((graph_card("chart-2-concentration"), 6), (graph_card("chart-2-5"), 6)),
    ]


def page_geographic() -> list:
    """Layout of Tab 3 (geographic)."""
    table = panel("Top / bottom 10 gemeenten", "By real € per insured year over the filter range",
                  html.Div(id="table-3-3", className="table-scroll"), num="3.3")
    return [
        html.Div(id="kpi-strip"),
        row((graph_card("chart-3-1"), 12)),
        row((graph_card("chart-3-2"), 5), (table, 7)),
        row((graph_card("chart-3-distribution"), 6), (graph_card("chart-3-5"), 6)),
    ]


def page_profile(profile: str) -> list:
    """Layout of the gemeente profile."""
    return [
        html.Div([html.Span("Gemeente"), dcc.Dropdown(
            id="profile-pick", value=profile, options=d.GEMEENTE_OPTIONS, clearable=False,
            maxHeight=380, style={"width": "280px"}),
            html.Span("The region filter does not apply on this page.", className="hint")],
            className="inline-control"),
        html.Div(id="profile-tiles"),
        row((graph_card("chart-4-1"), 6), (graph_card("chart-4-2"), 6)),
        row((graph_card("chart-4-3"), 6), (graph_card("chart-4-4"), 6)),
    ]


def page_data() -> list:
    """Layout of the data explorer."""
    return [shell.explorer_panel(d.EXPLORER_DIMS, ["year"])]


app = shell.create_app(__name__, "Dutch Healthcare Cost Explorer")
server = app.server  # for WSGI deployment

EDA_FOOTER = ("Source: Vektis postcode-3 healthcare claims · CBS Gebieden in Nederland 2023 · "
              "CBS CPI. Amounts in constant 2020 euros.")

app.layout = shell.frame(
    brand=("bi-heart-pulse-fill", "Healthcare Cost", "Explorer · Netherlands"),
    sections={"Explore": PAGES, "Models": model_pages.PAGES},
    filters={"eda": filter_bar(), "models": model_pages.filter_bar()},
    about=[("Explore", about()), ("Models", model_pages.ABOUT)],
    footer=EDA_FOOTER,
    stores={"age-year-store": d.ACTUAL_MAX_YEAR, "profile-store": DEFAULT_PROFILE,
            **dict(model_pages.SELECTORS.values())},
)

shell.wire(
    app, Registry.merge(CHARTS, model_charts.CHARTS),
    {"age_year": "age-year-store", "profile": "profile-store",
     **{name: store for name, (store, _) in model_pages.SELECTORS.items()}},
    shares={"share": "filter-store", "mshare": model_pages.FILTER_STORE},
)


# Shared filter state

def filters_to_query(f: dict) -> str:
    """Query string of a shared link; region codes are short and stable."""
    q = [("from", f["year_min"]), ("to", f["year_max"])]
    if f["gender"] != "ALL":
        q.append(("gender", f["gender"]))
    if f["category"] != "ALL":
        q.append(("category", f["category"]))
    q += [("age", a) for a in f["age_groups"]]
    q += [("region", c) for c, g in d.GEMEENTE_BY_CODE.items() if g in f["gementees"]]
    return urlencode(q)


def filters_from_query(search: str) -> dict:
    """Filter values in a shared link; anything unknown is ignored."""
    q = parse_qs((search or "").lstrip("?"))
    out = dict(d.DEFAULT_FILTERS)
    try:
        lo, hi = int(q["from"][0]), int(q["to"][0])
        if YEARS_FIRST <= lo <= hi <= YEARS_LAST:
            out.update(year_min=lo, year_max=hi)
    except (KeyError, ValueError):
        pass
    if q.get("gender", [""])[0] in d.GENDER_LABELS:
        out["gender"] = q["gender"][0]
    if q.get("category", [""])[0] in d.COST_COLUMNS:
        out["category"] = q["category"][0]
    out["age_groups"] = [a for a in q.get("age", []) if a in d.AGE_GROUPS]
    out["gementees"] = [d.GEMEENTE_BY_CODE[c] for c in q.get("region", [])
                        if c in d.GEMEENTE_BY_CODE]
    return out


@app.callback(
    Output("f-year", "value"), Output("f-gender", "value"), Output("f-age", "value"),
    Output("f-category", "value"), Output("f-gementee", "value"),
    Input("url", "search"), Input("f-reset", "n_clicks"),
    Input({"type": "preset", "name": ALL}, "n_clicks"), State("url", "pathname"),
)
def set_filters(search, _reset, _presets_clicked, path):
    """Write the filter controls from a shared link, a preset or the reset button."""
    trigger = ctx.triggered_id
    if isinstance(trigger, dict):
        return PRESETS[trigger["name"]], no_update, no_update, no_update, no_update
    if trigger == "f-reset":
        f = d.DEFAULT_FILTERS
    elif search and not model_pages.is_models(path):
        f = filters_from_query(search)
    else:
        raise PreventUpdate
    return ([f["year_min"], f["year_max"]], f["gender"], f["age_groups"], f["category"],
            f["gementees"])


@app.callback(
    Output("filter-store", "data"),
    Input("f-year", "value"), Input("f-gender", "value"), Input("f-age", "value"),
    Input("f-category", "value"), Input("f-gementee", "value"),
)
def update_filter_store(years, gender, age_groups, category, gementees):
    """Collect the filter controls into the shared filter store."""
    f = {
        "year_min":   years[0],
        "year_max":   years[1],
        "gender":     gender,
        "age_groups": age_groups or [],
        "category":   category,
        "gementees":  gementees or [],
    }
    return {**f, "query": filters_to_query(f)}


# Pages

@app.callback(
    Output("bar-eda", "style"), Output("bar-models", "style"), Input("url", "pathname"),
)
def toggle_bars(path):
    """Show the filter bar of the section the page belongs to; both stay mounted."""
    hidden = {"display": "none"}
    return (hidden, None) if model_pages.is_models(path) else (None, hidden)


@app.callback(
    Output("page", "children"), Input("url", "pathname"),
    State("age-year-store", "data"), State("profile-store", "data"),
    State(model_pages.FILTER_STORE, "data"),
    *[State(store, "data") for store, _ in model_pages.SELECTORS.values()],
)
def show_page(path, age_year, profile, model_filters, *selected):
    """Body of the page at *path*."""
    if model_pages.is_models(path):
        body = model_pages.body(path, model_filters, dict(zip(model_pages.SELECTORS, selected)))
    elif path == "/temporal":
        body = page_temporal()
    elif path == "/demographics":
        body = page_demographics(age_year)
    elif path == "/geographic":
        body = page_geographic()
    elif path == "/profile":
        body = page_profile(profile)
    elif path == "/data":
        body = page_data()
    else:
        body = page_overview()
    # Without a key of its own a page can be drawn with the previous page's elements.
    return html.Div(body, key=path)


@app.callback(Output("page-head", "children"), Output("footer", "children"),
              Input("url", "pathname"), Input("filter-store", "data"),
              Input(model_pages.FILTER_STORE, "data"))
def page_head(path, f, model_filters):
    """Page title, the filters in force and the footer of the section."""
    if model_pages.is_models(path):
        if not model_filters:
            raise PreventUpdate
        return model_pages.head(path, model_filters), model_pages.FOOTER
    if not f:
        raise PreventUpdate
    name, _, text = PAGES.get(path, PAGES["/"])
    chips = [f"{f['year_min']}–{f['year_max']}" if f["year_min"] != f["year_max"]
             else str(f["year_min"])]
    if f["gender"] != "ALL":
        chips.append(d.GENDER_LABELS[f["gender"]])
    if f["age_groups"]:
        chips.append("Age " + shell.listed(sorted(f["age_groups"]), "bands"))
    if f["category"] != "ALL":
        chips.append(d.category_label(f["category"]))
    if f["gementees"] and path != "/profile":
        chips.append(shell.listed([d.GEMEENTE_NAME[g] for g in f["gementees"]], "gemeenten"))
    highlight = None
    if d.shows_projection(f):
        highlight = f"Projected from {max(f['year_min'], d.ACTUAL_MAX_YEAR + 1)}"
    return shell.title_bar(name, text, chips, highlight), EDA_FOOTER


@app.callback(Output("age-year-store", "data"), Input("age-grad-year", "value"))
def store_age_year(year):
    """Remember the year picked for cards 2.3 and 2.5."""
    return year


@app.callback(Output("profile-store", "data"), Input("profile-pick", "value"))
def store_profile(profile):
    """Remember the profiled gemeente."""
    return profile


@app.callback(
    Output("profile-store", "data", allow_duplicate=True), Output("url", "pathname"),
    Input("chart-3-1", "clickData"), prevent_initial_call=True,
)
def open_profile(click):
    """Open the profile of the gemeente clicked on the map."""
    code = click["points"][0].get("location") if click else None
    if code not in d.GEMEENTE_BY_CODE:
        raise PreventUpdate
    return d.GEMEENTE_BY_CODE[code], "/profile"


# KPI strip and findings

@app.callback(Output("kpi-strip", "children"), Input("filter-store", "data"),
              Input("theme-store", "data"))
def kpi_strip(f, theme):
    """KPI tiles for the headline year of the active filters."""
    if not f:
        raise PreventUpdate
    f = {**f, "theme": theme}
    hy = d.headline_year(f)
    ys = d.yearly(f).dropna(subset=["cost_rate"]).set_index("year")
    if hy not in ys.index:
        return html.Div("No data for the current filters.", className="panel hint")
    # The year before the range still serves as the comparison.
    prev = d.yearly(d.at_year(f, hy - 1)).dropna(subset=["cost_rate"])
    prev = prev.iloc[0] if not prev.empty else {}
    now = ys.loc[hy]
    badge = f"{hy} proj." if d.is_projected(hy) else str(hy)
    n_actual = sum(not d.is_projected(y) for y in ys.index)
    tiles = []
    for label, col, fmt in (
        ("Cost per insured year", "cost_rate", fmt_eur),
        ("Total real cost", "total_real", fmt_eur),
        ("Insured years", "insured_years", fmt_num),
    ):
        spark = sparkline(ys[col].tolist(), f, n_actual) if len(ys) > 1 else None
        tiles.append(tile(label, fmt(now[col]), delta(now[col], prev.get(col), hy - 1),
                          spark, badge))

    cats = d.category_rates(d.at_year(f, hy)).iloc[0][d.COST_COLUMNS].astype(float).fillna(0)
    if cats.sum() > 0:
        tiles.append(tile("Largest category", d.category_label(cats.idxmax()),
                          f"{cats.max() / cats.sum() * 100:.1f}% of all care cost", badge=badge))
    last = int(ys.index[-1])
    first = int(ys.index[0])
    if d.is_projected(last) and not d.is_projected(hy):
        n = last - hy
        tiles.append(tile("Projected cost rate", fmt_eur(ys["cost_rate"].iloc[-1]),
                          growth_text(now["cost_rate"], ys["cost_rate"].iloc[-1], n, hy),
                          badge=f"{last} proj."))
    elif last > first:
        tiles.append(tile("Growth over range",
                          growth_total(ys["cost_rate"].iloc[0], ys["cost_rate"].iloc[-1]),
                          growth_text(ys["cost_rate"].iloc[0], ys["cost_rate"].iloc[-1],
                                      last - first, first),
                          badge=f"{first}–{last}"))
    return html.Div(tiles, className="tiles")


def growth_total(a: float, b: float) -> str:
    """Total % change from *a* to *b*."""
    return f"{(b / a - 1) * 100:+.1f}%" if a else "—"


def growth_text(a: float, b: float, years: int, since: int) -> str:
    """Average annual growth from *a* to *b* over *years*."""
    if not a or b <= 0 or not years:
        return "no base value to compare"
    return f"{((b / a) ** (1 / years) - 1) * 100:+.1f}% a year since {since}"


@app.callback(Output("insights", "children"), Input("filter-store", "data"))
def insights(f):
    """Plain-language findings computed from the active filters."""
    if not f:
        raise PreventUpdate
    return shell.findings_list(findings(f))


def findings(f: dict) -> list:
    """(icon, headline, sentence) of each finding the filters allow."""
    out = []
    hy = d.headline_year(f)
    fy = d.at_year(f, hy)
    proj = ", projected" if d.is_projected(hy) else ""
    subject = "Cost" if f["category"] == "ALL" else d.category_label(f["category"]) + " cost"
    ys = d.yearly(f).dropna(subset=["cost_rate"]).set_index("year")["cost_rate"]
    ys = ys[ys.index <= hy]
    if len(ys) > 1 and ys.iloc[0] > 0 and ys.iloc[-1] > 0:
        first = int(ys.index[0])
        verb = "rose" if ys.iloc[-1] >= ys.iloc[0] else "fell"
        out.append(("bi-graph-up", f"{growth_total(ys.iloc[0], ys.iloc[-1])} since {first}",
                    f"{subject} per insured year {verb} from {fmt_eur(ys.iloc[0])} to "
                    f"{fmt_eur(ys.iloc[-1])} in {hy}{proj} "
                    f"({growth_text(ys.iloc[0], ys.iloc[-1], hy - first, first)})."))
        yoy = ys.pct_change().dropna() * 100
        if len(yoy) > 1:
            text = f"The largest rise was {yoy.max():+.1f}% in {yoy.idxmax()}"
            text += (f"; the largest fall was {yoy.min():+.1f}% in {yoy.idxmin()}."
                     if yoy.min() < 0 else "; no year in the range saw a fall.")
            out.append(("bi-activity", "Sharpest swings", text))
    cats = d.category_rates(fy)
    if not cats.empty:
        s = cats.iloc[0][d.COST_COLUMNS].astype(float).fillna(0).sort_values(ascending=False)
        if s.sum() > 0:
            share = s / s.sum() * 100
            if f["category"] == "ALL":
                out.append(("bi-pie-chart", f"{share.iloc[:3].sum():.0f}% in three categories",
                            f"{d.category_label(s.index[0])} alone takes {share.iloc[0]:.0f}%, "
                            f"followed by {d.category_label(s.index[1])} "
                            f"({share.iloc[1]:.0f}%) and {d.category_label(s.index[2])} "
                            f"({share.iloc[2]:.0f}%) in {hy}{proj}."))
            else:
                out.append(("bi-pie-chart", f"{share[f['category']]:.1f}% of all care cost",
                            f"{d.category_label(f['category'])} ranks "
                            f"{list(s.index).index(f['category']) + 1} of {len(s)} categories "
                            f"in {hy}{proj}."))
    if not f["age_groups"]:
        ages = d.age_rates(fy)
        old = ages["age_group"] >= "65-69"
        if not ages.empty and ages["total"].sum() > 0:
            cost_share = ages.loc[old, "total"].sum() / ages["total"].sum() * 100
            pop_share = ages.loc[old, "insured_years"].sum() / ages["insured_years"].sum() * 100
            out.append(("bi-people", f"{cost_share:.0f}% of cost at age 65+",
                        f"This group makes up {pop_share:.0f}% of insured years "
                        f"in {hy}{proj}."))
    reg = d.gemeente_rates(fy)
    if len(reg) > 2 and reg["cost_rate"].min() > 0:
        hi, lo = reg.loc[reg["cost_rate"].idxmax()], reg.loc[reg["cost_rate"].idxmin()]
        out.append(("bi-map", f"{hi['cost_rate'] / lo['cost_rate']:.1f}× regional spread",
                    f"{hi['name']} is highest at {fmt_eur(hi['cost_rate'])} per insured year "
                    f"and {lo['name']} lowest at {fmt_eur(lo['cost_rate'])} in {hy}{proj}, "
                    f"before adjusting for age."))
    if d.shows_projection(f) and not d.is_projected(hy):
        end = d.yearly(d.at_year(f, f["year_max"]))
        if not end.empty and not ys.empty and ys.iloc[-1] > 0:
            rate = float(end["cost_rate"].iloc[0] or 0)
            out.append(("bi-stars", f"{fmt_eur(rate)} projected for {f['year_max']}",
                        f"The model projects {growth_total(ys.iloc[-1], rate)} from {hy}, "
                        f"with total cost at {fmt_eur(end['total_real'].iloc[0])}."))
    return out


# Geographic table

@app.callback(Output("table-3-3", "children"), Input("filter-store", "data"))
def table_3_3(f):
    """3.3 Top and bottom 10 gemeenten by real cost rate."""
    if not f:
        raise PreventUpdate
    df = d.gemeente_rates(f)
    if df.empty:
        return html.Div("No data for the current filters.", className="hint")
    df = df.sort_values("cost_rate", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1
    top = df.head(10).assign(Group="Highest")
    # With fewer than 20 gemeenten the two lists would share rows.
    bottom = df.iloc[10:].tail(10).iloc[::-1].assign(Group="Lowest")
    both = [t for t in (top, bottom) if not t.empty]
    table = pd.concat(both, ignore_index=True)
    table["cost_rate"] = table["cost_rate"].round(0)
    table["insured_years"] = table["insured_years"].round(2)
    table = table[["Group", "Rank", "name", "gementee_code", "cost_rate", "insured_years",
                   "n_insured"]].rename(columns={
                       "name": "Gemeente", "gementee_code": "Code",
                       "cost_rate": "€ / insured year", "insured_years": "Insured years",
                       "n_insured": "Insured persons"})
    caption = None
    if d.shows_projection(f):
        lo = max(f["year_min"], d.ACTUAL_MAX_YEAR + 1)
        caption = html.Div(f"Averages include projected years {lo}–{f['year_max']}.",
                           className="hint mb-2")
    return [caption, data_table(table, page_action="none", style_data_conditional=[
        {"if": {"filter_query": '{Group} = "Highest"', "column_id": "Group"},
         "boxShadow": "inset 3px 0 0 var(--neg)"},
        {"if": {"filter_query": '{Group} = "Lowest"', "column_id": "Group"},
         "boxShadow": "inset 3px 0 0 var(--pos)"},
    ])]


# Gemeente profile

@app.callback(Output("profile-tiles", "children"), Input("filter-store", "data"),
              Input("profile-store", "data"), Input("theme-store", "data"))
def profile_tiles(f, profile, theme):
    """Headline figures of the profiled gemeente."""
    if not f or not profile:
        raise PreventUpdate
    f = {**f, "theme": theme, "gementees": []}
    hy = d.headline_year(f)
    ys = d.yearly({**f, "gementees": [profile]}).dropna(subset=["cost_rate"]).set_index("year")
    nat = d.yearly(d.at_year(f, hy))
    if hy not in ys.index or nat.empty:
        return html.Div("No data for the current filters.", className="panel hint")
    now = ys.loc[hy]
    badge = f"{hy} proj." if d.is_projected(hy) else str(hy)
    rates = d.gemeente_rates(d.at_year(f, hy))
    rank = int((rates["cost_rate"] > now["cost_rate"]).sum()) + 1
    idx = d.case_mix_index(d.at_year(f, hy)).set_index("gementee")["idx"]
    n_actual = sum(not d.is_projected(y) for y in ys.index)
    spark = sparkline(ys["cost_rate"].tolist(), f, n_actual) if len(ys) > 1 else None
    tiles = [
        tile("Cost per insured year", fmt_eur(now["cost_rate"]),
             delta(now["cost_rate"], nat["cost_rate"].iloc[0], "NL"), spark, badge),
        tile("Case-mix index", f"{idx[profile]:.0f}" if profile in idx else "—",
             "Netherlands = 100, adjusted for age and sex", badge=badge),
        tile("Rank", f"{rank} of {len(rates)}", "1 = highest cost", badge=badge),
        tile("Total real cost", fmt_eur(now["total_real"]),
             d.category_label(f["category"]), badge=badge),
        tile("Insured years", fmt_num(now["insured_years"]),
             f"{now['insured_years'] / nat['insured_years'].iloc[0] * 100:.2f}% of national",
             badge=badge),
    ]
    return html.Div(tiles, className="tiles")


# Data explorer

@app.callback(Output("x-table", "children"), Input("filter-store", "data"),
              Input("x-dims", "value"))
def explorer_table(f, dims):
    """Preview of the aggregated slice."""
    if not f:
        raise PreventUpdate
    df = d.explorer(f, dims or [], PREVIEW_ROW_LIMIT + 1)
    if df.empty:
        return html.Div("No data for the current filters.", className="hint")
    capped = len(df) > PREVIEW_ROW_LIMIT
    df = df.head(PREVIEW_ROW_LIMIT).round(
        {"Total real cost (€2020)": 0, "Insured years": 0, "€ per insured year": 2})
    text = (f"Showing the first {PREVIEW_ROW_LIMIT:,} rows; the export holds up to "
            f"{EXPORT_ROW_LIMIT:,}." if capped else f"{len(df):,} rows")
    return [html.Div(text, className="hint mb-2"), data_table(df)]


@app.callback(Output("download", "data", allow_duplicate=True), Input("x-export", "n_clicks"),
              State("filter-store", "data"), State("x-dims", "value"),
              prevent_initial_call=True)
def export_explorer(n, f, dims):
    """Download the aggregated slice."""
    if not n or not f:
        raise PreventUpdate
    df = d.explorer(f, dims or [], EXPORT_ROW_LIMIT)
    return dcc.send_data_frame(df.to_csv, "healthcare_costs.csv", index=False)


if __name__ == "__main__":
    # debug stays off: its Werkzeug console would be exposed when the app is shared.
    app.run(debug=False, port=8050)
