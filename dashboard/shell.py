"""Shared frame of both dashboards: layout, cards and the callbacks they need.

`create_app` builds the Dash app, `frame` its layout (sidebar, filter bar, page
area, expanded view, methodology panel) and `wire` the callbacks that do not
depend on the dashboard's content.
"""

import dash_bootstrap_components as dbc
from dash import ALL, Dash, Input, Output, State, ctx, dash_table, dcc, html
from dash.exceptions import PreventUpdate

from dashboard.registry import Registry
from dashboard.theme import FONT


# Components

def icon(name: str) -> html.I:
    """Bootstrap icon."""
    return html.I(className=f"bi {name}", **{"aria-hidden": "true"})


def labelled(label: str, control, extra=None) -> html.Div:
    """Filter control under a small label, with an optional element beside it."""
    return html.Div([html.Div([html.Span(label), extra], className="f-label"), control],
                    className="f-field")


def graph_card(registry: Registry, chart_id: str, extra=None) -> html.Div:
    """Card of one registered chart, with an expand button."""
    c = registry[chart_id]
    return html.Div([
        html.Div([
            html.Div([
                html.Div([html.Span(c.num, className="card-num") if c.num else None,
                          html.Span(c.title)], className="card-title-row"),
                html.Div(c.subtitle, className="card-sub"),
            ]),
            html.Div([
                extra,
                html.Button(icon("bi-arrows-angle-expand"),
                            id={"type": "expand", "chart": chart_id}, className="icon-btn",
                            title="Expand, view as table or export",
                            **{"aria-label": f"Expand {c.title}"}),
            ], className="card-actions"),
        ], className="card-head"),
        dcc.Loading(
            dcc.Graph(id=chart_id, config={"displayModeBar": False, "responsive": True},
                      style={"height": f"{c.height}px"}),
            type="dot", delay_show=300, overlay_style={"visibility": "visible", "opacity": 0.5},
        ),
    ], className="panel")


def row(*cells) -> dbc.Row:
    """Row of (component, width) cells that stack on small screens."""
    return dbc.Row([dbc.Col(c, xs=12, xl=w) for c, w in cells], className="g-3 mb-3")


def data_table(df, decimals: dict = None, **kwargs) -> dash_table.DataTable:
    """Sortable table in the dashboard's style; *decimals* overrides digits per column."""
    def digits(n):
        return dash_table.Format.Format(group=",", precision=n,
                                        scheme=dash_table.Format.Scheme.fixed)
    columns = []
    for c in df.columns:
        col = {"name": str(c), "id": str(c)}
        if df[c].dtype.kind in "if" and c not in ("Year", "PC3"):
            integral = (df[c].dropna() % 1 == 0).all()
            n = (decimals or {}).get(c, 0 if integral else 2)
            col.update(type="numeric", format=digits(n))
        columns.append(col)
    options = dict(
        sort_action="native", page_size=20,
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "transparent", "color": "var(--ink2)",
                      "fontWeight": "600", "border": "none",
                      "borderBottom": "1px solid var(--axis)", "whiteSpace": "normal"},
        style_cell={"fontFamily": FONT, "fontSize": "13px", "padding": "8px 10px",
                    "backgroundColor": "transparent", "color": "var(--ink)", "border": "none",
                    "borderBottom": "1px solid var(--grid)",
                    "fontVariantNumeric": "tabular-nums"},
        style_cell_conditional=[{"if": {"column_id": str(c)}, "textAlign": "left"}
                                for c in df.columns if df[c].dtype.kind not in "if"],
    )
    return dash_table.DataTable(data=df.to_dict("records"), columns=columns,
                                **{**options, **kwargs})


def tile(label: str, value: str, sub, spark: str = None, badge: str = None) -> html.Div:
    """Stat tile: label, value, context line and an optional sparkline."""
    return html.Div([
        html.Div([html.Span(label), html.Span(badge, className="tag") if badge else None],
                 className="tile-label"),
        html.Div(value, className="tile-value" + (" tile-text" if len(value) > 12 else "")),
        html.Div([html.Span(sub, className="tile-sub"),
                  html.Img(src=spark, className="spark", alt="") if spark else None],
                 className="tile-foot"),
    ], className="panel tile")


def panel(title: str, subtitle: str, body, num: str = "", extra=None) -> html.Div:
    """Card for content that is not a registered chart."""
    return html.Div([
        html.Div([
            html.Div([
                html.Div([html.Span(num, className="card-num") if num else None,
                          html.Span(title)], className="card-title-row"),
                html.Div(subtitle, className="card-sub"),
            ]), extra,
        ], className="card-head"),
        body,
    ], className="panel")


def findings_list(items: list):
    """List of (icon, headline, sentence) findings."""
    if not items:
        return html.Div("No data for the current filters.", className="hint")
    return html.Ul([html.Li([html.Span(icon(i), className="find-icon"),
                             html.Div([html.Strong(h), html.Span(t)])]) for i, h, t in items],
                   className="findings")


def title_bar(name: str, text: str, chips: list, highlight: str = None) -> list:
    """Page title with the filters in force as chips."""
    tags = [html.Span(c, className="chip") for c in chips]
    if highlight:
        tags.append(html.Span([icon("bi-graph-up-arrow"), highlight],
                              className="chip chip-proj"))
    return [html.Div([html.H1(name), html.P(text)]), html.Div(tags, className="chips")]


def listed(values: list, noun: str) -> str:
    """Up to three *values* by name, more as a count of *noun*."""
    return ", ".join(values) if len(values) <= 3 else f"{len(values)} {noun}"


def filter_actions(prefix: str = "") -> html.Div:
    """Reset and share buttons of a filter bar; *prefix* keeps the ids of a second bar apart."""
    return html.Div([
        html.Button([icon("bi-arrow-counterclockwise"), "Reset"], id=f"{prefix}f-reset",
                    className="btn-ghost", title="Clear all filters"),
        html.Button([icon("bi-link-45deg"), "Share"], id=f"{prefix}share",
                    className="btn-ghost", title="Copy a link to this view"),
    ], className="f-actions")


def explorer_panel(dims: dict, value: list, prefix: str = "x") -> html.Div:
    """Group-by control, export button and table area of a data explorer."""
    return html.Div([
        html.Div([
            html.Div([html.Div("Group by", className="f-label"), dbc.Checklist(
                id=f"{prefix}-dims", value=value, inline=True,
                options=[{"label": v, "value": k} for k, v in dims.items()])]),
            html.Button([icon("bi-download"), "Export CSV"], id=f"{prefix}-export",
                        className="btn-solid"),
        ], className="card-head"),
        dcc.Loading(html.Div(id=f"{prefix}-table"), type="dot", delay_show=300),
    ], className="panel")


# Frame

def _sidebar(brand: tuple, sections: dict) -> html.Aside:
    """Brand, page navigation grouped in *sections* and the theme switch."""
    mark, name, sub = brand
    links = []
    for title, pages in sections.items():
        links.append(html.Div(title, className="side-section"))
        links += [dbc.NavLink([icon(ic), html.Span(label)], href=path, active="exact")
                  for path, (label, ic, _) in pages.items()]
    return html.Aside([
        html.Div([html.Div(icon(mark), className="brand-mark"),
                  html.Div([html.Div(name, className="brand-name"),
                            html.Div(sub, className="brand-sub")])], className="brand"),
        dbc.Nav(links, vertical=True, className="side-nav"),
        html.Div([
            html.Button([icon("bi-info-circle"), html.Span("Methodology")],
                        id="about-open", className="side-btn"),
            html.Button([icon("bi-circle-half"), html.Span("Switch theme")],
                        id="theme-toggle", className="side-btn"),
        ], className="side-foot"),
    ], className="sidebar")


_MODAL = [
    dbc.Modal([
        dbc.ModalHeader(dbc.ModalTitle(id="m-title")),
        dbc.ModalBody([
            dcc.Graph(id="m-graph", style={"height": "480px"}, config={
                "displaylogo": False, "displayModeBar": True, "responsive": True,
                "modeBarButtons": [["toImage"]], "toImageButtonOptions": {"scale": 2}}),
            html.Div([html.Span("Data", className="card-title-row"),
                      html.Button([icon("bi-download"), "Export CSV"], id="m-export",
                                  className="btn-solid")], className="card-head mt-3"),
            html.Div(id="m-table"),
        ]),
    ], id="modal", size="xl", is_open=False, scrollable=True),
]


def _about(sections: list) -> dbc.Offcanvas:
    """Panel of definitions: a list of (section, [(heading, text), ...])."""
    body = []
    for title, items in sections:
        body.append(html.H5(title, className="about-section"))
        body += [html.Div([html.H6(h), html.P(p)]) for h, p in items]
    return dbc.Offcanvas(body, id="about", title="Methodology", placement="end",
                         is_open=False, className="about")


def create_app(name: str, title: str) -> Dash:
    """Dash app with the shared stylesheets."""
    return Dash(
        name,
        external_stylesheets=[
            dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP,
            "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap",
        ],
        # Pages are built by a callback, so their controls are not in the initial layout.
        suppress_callback_exceptions=True,
        title=title,
        update_title=None,
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    )


def frame(brand: tuple, sections: dict, filters: dict, about: list, footer: str,
          stores: dict) -> html.Div:
    """Layout of a dashboard.

    *sections* maps a sidebar heading to its pages. *filters* maps a section key to its
    filter bar, wrapped as ``bar-<key>`` so that one can be shown at a time; each bar's
    callbacks fill their own filter store (``filter-store`` and ``model-filter-store``).
    *stores* maps extra store ids to their initial data.
    """
    return html.Div([
        # callback-nav: callbacks may change page without a reload, which would drop the filters.
        dcc.Location(id="url", refresh="callback-nav"),
        dcc.Store(id="filter-store"),
        dcc.Store(id="model-filter-store"),
        dcc.Store(id="theme-store", storage_type="local", data="light"),
        *[dcc.Store(id=k, data=v) for k, v in stores.items()],
        dcc.Store(id="modal-chart"),
        dcc.Download(id="download"),
        _sidebar(brand, sections),
        html.Main([
            # className "bar" is display: contents, so the bar stays sticky in `.main`.
            *[html.Div(bar, id=f"bar-{key}", className="bar") for key, bar in filters.items()],
            html.Div([
                html.Div(id="page-head"),
                html.Div(id="page"),
                html.Footer(footer, id="footer"),
            ], className="content"),
        ], className="main"),
        *_MODAL, _about(about),
        dbc.Toast("Link to this view copied", id="share-toast", is_open=False, duration=2500,
                  icon="success", header="Share", className="share-toast"),
    ], className="shell")


# Callbacks

def wire(app: Dash, registry: Registry, needs: dict, shares: dict) -> None:
    """Create the content-independent callbacks.

    One callback per registered chart, each fed by the filter store its registry
    names (`Chart.filters`), plus the expanded view, exports, theme switch, share
    buttons and methodology panel. *needs* maps the names in `Chart.needs` to
    store ids. *shares* maps each share button id to its filter store, whose
    ``query`` entry is the query string a shared link carries.
    """
    _wire_frame(app, shares)
    for chart_id, c in registry.items():
        _wire_chart(app, registry, chart_id, [needs[n] for n in c.needs], c.needs)

    filter_stores = list(dict.fromkeys(c.filters for c in registry.values()))

    @app.callback(
        Output("modal", "is_open"), Output("modal-chart", "data"),
        Output("m-title", "children"), Output("m-graph", "figure"),
        Output("m-table", "children"), Output("m-export", "disabled"),
        Input({"type": "expand", "chart": ALL}, "n_clicks"),
        State("theme-store", "data"),
        *[State(store, "data") for store in filter_stores],
        *[State(store, "data") for store in needs.values()],
        prevent_initial_call=True,
    )
    def expand(clicks, theme, *stores):
        """Show a chart enlarged, with its data as a table."""
        # Mounting a page also triggers this callback, without a click.
        if not ctx.triggered_id or not any(clicks) or not ctx.triggered[0]["value"]:
            raise PreventUpdate
        chart_id = ctx.triggered_id["chart"]
        f = dict(zip(filter_stores, stores))[registry[chart_id].filters]
        extra = stores[len(filter_stores):]
        state = {**f, "theme": theme, **dict(zip(needs, extra))}
        fig, df = registry.render(chart_id, state)
        c = registry[chart_id]
        table = (html.Div("No data for the current filters", className="hint") if df.empty
                 else data_table(df, page_size=12))
        # A height set for the card would not fit here.
        fig.update_layout(height=None)
        title = [html.Span(c.num, className="card-num") if c.num else None, c.title]
        return True, {"id": chart_id, "state": state}, title, fig, table, df.empty

    @app.callback(Output("download", "data"), Input("m-export", "n_clicks"),
                  State("modal-chart", "data"), prevent_initial_call=True)
    def export_chart(n, chart):
        """Download the expanded chart's data."""
        if not n or not chart:
            raise PreventUpdate
        df = registry.render(chart["id"], chart["state"])[1]
        return dcc.send_data_frame(df.to_csv, f"{chart['id']}.csv", index=False)


def _wire_chart(app: Dash, registry: Registry, chart_id: str, stores: list,
                names: tuple) -> None:
    """Create the callback that draws *chart_id*."""
    @app.callback(
        Output(chart_id, "figure"), Input(registry[chart_id].filters, "data"),
        Input("theme-store", "data"),
        *[Input(store, "data") for store in stores],
    )
    def draw(f, theme, *extra):
        if not f:
            raise PreventUpdate
        return registry.render(chart_id, {**f, "theme": theme, **dict(zip(names, extra))})[0]


def _wire_frame(app: Dash, shares: dict) -> None:
    """Share buttons, theme switch and methodology panel."""
    for button, store in shares.items():
        app.clientside_callback(
            """
            function(n, f, path) {
                if (!n || !f) { return window.dash_clientside.no_update; }
                return navigator.clipboard.writeText(location.origin + path + "?" + f.query)
                    .then(() => true, () => window.dash_clientside.no_update);
            }
            """,
            Output("share-toast", "is_open", allow_duplicate=True), Input(button, "n_clicks"),
            State(store, "data"), State("url", "pathname"), prevent_initial_call=True,
        )
    app.clientside_callback(
        "function(n, t) { return t === 'dark' ? 'light' : 'dark'; }",
        Output("theme-store", "data"), Input("theme-toggle", "n_clicks"),
        State("theme-store", "data"), prevent_initial_call=True,
    )
    app.clientside_callback(
        """
        function(t) {
            document.documentElement.setAttribute("data-bs-theme", t || "light");
            return t || "light";
        }
        """,
        Output("theme-toggle", "data-theme"), Input("theme-store", "data"),
    )

    @app.callback(Output("about", "is_open"), Input("about-open", "n_clicks"),
                  prevent_initial_call=True)
    def open_about(_):
        """Open the methodology panel."""
        return True
