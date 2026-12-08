"""Every chart of the EDA dashboard, as functions of the shared filter state.

Registered in `CHARTS` (see `dashboard.registry`), from which `app.py` creates
the cards and the callbacks.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.data import (
    ACTUAL_MAX_YEAR, AGE_GROUPS, CLAIMS_TABLE, COST_COLUMNS, GEMEENTE_NAME,
    age_rates, at_year, build_where, category_label, category_rates,
    gemeente_rates, headline_year, is_projected, query, rate_expr,
    shows_projection, yearly,
)
from dashboard.geo import GEOJSON, GEOJSON_KEY
from dashboard.registry import NoData, Registry
from dashboard.theme import (
    FONT, age_axis, eur_scale, fmt_eur, hbar_style, note, style, tokens,
)

# Card 1.3 shows this many categories by name and pools the rest.
TOP_STACKED_CATEGORIES = 5
RATE = "€ per insured year"


CHARTS = Registry()
chart = CHARTS.chart


def year_axis(fig: go.Figure, f: dict) -> go.Figure:
    """Whole-year ticks, plus the actual/projected boundary when it is in range."""
    span = f["year_max"] - f["year_min"]
    fig.update_xaxes(tickformat="d", dtick=1 if span <= 8 else 2 if span <= 14 else 3,
                     tick0=f["year_min"],
                     range=[f["year_min"] - 0.6, f["year_max"] + 0.6])
    if shows_projection(f):
        if f["year_min"] <= ACTUAL_MAX_YEAR:
            fig.add_vline(x=ACTUAL_MAX_YEAR + 0.5, line_dash="dot",
                          line_width=1.5, line_color=tokens(f)["muted"])
        note(fig, f, "projected →")
    return fig


def _require(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """*df* without missing *col* values; raises `NoData` when nothing is left."""
    df = df.dropna(subset=[col])
    if df.empty:
        raise NoData()
    return df


def _status(df: pd.DataFrame) -> list:
    """Actual or Projected, per row of a frame with a ``year`` column."""
    return ["Projected" if is_projected(y) else "Actual" for y in df["year"]]


def _year_line(fig, df, col, name, color, f, projected=None, hover="€%{y:,.0f}", fill=None):
    """Add one year line: solid for actual years, dashed for projected ones.

    The boundary year is in both halves so the line connects across the seam.
    """
    t = tokens(f)
    actual = df[df["year"] <= ACTUAL_MAX_YEAR]
    proj = df[df["year"] >= ACTUAL_MAX_YEAR] if shows_projection(f) else df.iloc[0:0]
    common = dict(mode="lines+markers", name=name, legendgroup=name)
    if not actual.empty:
        fig.add_trace(go.Scatter(
            x=actual["year"], y=actual[col], line=dict(width=2.5, color=color),
            marker=dict(size=7, color=color, line=dict(width=1.5, color=t["surface"])),
            fill="tozeroy" if fill else None, fillcolor=t["wash"],
            hovertemplate=f"{hover}<extra>{name}</extra>", **common,
        ))
    if len(proj) < (2 if not actual.empty else 1):
        return
    pcolor = projected or color
    # The boundary year is already hoverable on the actual trace.
    tips = [f"{hover} projected<extra>{name}</extra>" if is_projected(y)
            else "<extra></extra>" for y in proj["year"]]
    fig.add_trace(go.Scatter(
        x=proj["year"], y=proj[col], line=dict(width=2.5, color=pcolor, dash="4px,3px"),
        marker=dict(size=5, color=t["surface"], line=dict(width=1.5, color=pcolor)),
        fill="tozeroy" if fill else None, fillcolor=t["wash2"],
        hovertemplate=tips, hoverinfo="skip" if len(proj) < 2 else None,
        showlegend=actual.empty, **common,
    ))


def _end_label(fig, df, col, text, f, shift=0):
    """Direct label at the last point of a line, in text ink."""
    last = df.iloc[-1]
    fig.add_annotation(x=last["year"], y=last[col], text=text, showarrow=False,
                       xanchor="left", xshift=10, yshift=shift,
                       font=dict(size=12, color=tokens(f)["ink"]))


# Overview

@chart("chart-ov-index", "Cost, rate and volume",
       "Cost rate, insured years and total cost, indexed to the first year = 100", height=490)
def overview_index(f):
    """Cost rate, insured years and total cost on one index."""
    df = _require(yearly(f), "cost_rate").reset_index(drop=True)
    if len(df) < 2:
        raise NoData("Pick a range of at least two years to compare growth.")
    t = tokens(f)
    cols = {"total_real": "Total cost", "cost_rate": "Cost per insured year",
            "insured_years": "Insured years"}
    for col in cols:
        if not df[col].iloc[0]:
            raise NoData("No cost in the first year of this range to index against.")
        df[col] = df[col] / df[col].iloc[0] * 100
    fig = go.Figure()
    fig.add_hline(y=100, line_color=t["axis"], line_width=1)
    for (col, name), color in zip(cols.items(), t["series"]):
        _year_line(fig, df, col, name, color, f, hover="%{y:.1f}")
    ends = sorted(cols, key=lambda c: df[c].iloc[-1])
    spread = max(df[list(cols)].max().max() - df[list(cols)].min().min(), 1e-9)
    prev = None
    for col in ends:
        y = df[col].iloc[-1]
        # Skip a label that would overprint the one below it.
        if prev is None or (y - prev) / spread > 0.07:
            _end_label(fig, df, col, f"{y:.0f}", f)
            prev = y
    year_axis(fig, f)
    style(fig, f, hovermode="x unified", margin=dict(l=8, r=44, t=30, b=8))
    out = df[["year", *cols]].round(1).rename(columns={**cols, "year": "Year"})
    out.insert(1, "Status", _status(df))
    return fig, out


@chart("chart-ov-cat", "Where the money goes",
       "Ten largest care categories, real € per insured year", height=360)
def overview_categories(f):
    """Ten largest categories in the headline year; a selected category is highlighted."""
    year = headline_year(f)
    rates = category_rates(at_year(f, year))
    if rates.empty:
        raise NoData()
    s = rates.iloc[0][COST_COLUMNS].astype(float).fillna(0)
    if s.sum() <= 0:
        raise NoData()
    full = pd.DataFrame({"col": s.index, "rate": s.values, "share": s.values / s.sum() * 100})
    full = full.sort_values("rate", ascending=False)
    full["Category"] = full["col"].map(category_label)
    top = full.head(10).iloc[::-1]
    t = tokens(f)
    picked = f["category"] != "ALL"
    colors = [t["neutral"] if picked and c != f["category"] else t["pos"] for c in top["col"]]
    fig = go.Figure(go.Bar(
        x=top["rate"], y=top["Category"], orientation="h", marker_color=colors,
        text=[f"{fmt_eur(r)}  ·  {p:.1f}%" for r, p in zip(top["rate"], top["share"])],
        textposition="outside", cliponaxis=False, textfont=dict(color=t["ink2"], size=12),
        hovertemplate="%{y}: €%{x:,.2f}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, top["rate"].max() * 1.6])
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"{year} · share of all categories")
    out = full[["Category", "rate", "share"]].round(2)
    return fig, out.rename(columns={"rate": f"€ per insured year {year}", "share": "Share (%)"})


@chart("chart-ov-movers", "What moved the cost rate",
       "Largest contributions to the change, real € per insured year", height=360)
def overview_movers(f):
    """Largest category increases and decreases from the first to the headline year."""
    first, last = f["year_min"], headline_year(f)
    if first == last:
        raise NoData("Pick a range of at least two years to see what moved.")
    df = category_rates(f).set_index("year")
    if first not in df.index or last not in df.index:
        raise NoData()
    delta = (df.loc[last] - df.loc[first]).astype(float).dropna()
    delta = delta[delta.abs() > 0.005].sort_values()
    if delta.empty:
        raise NoData()
    show = delta if len(delta) <= 10 else pd.concat([delta.head(4), delta.tail(6)])
    show = show[~show.index.duplicated()]
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=show.values, y=[category_label(c) for c in show.index], orientation="h",
        marker_color=[t["pos"] if v > 0 else t["neg"] for v in show.values],
        text=[f"{'+' if v > 0 else '−'}{fmt_eur(abs(v))}" for v in show.values],
        textposition="outside", cliponaxis=False, textfont=dict(color=t["ink2"], size=12),
        hovertemplate="%{y}: €%{x:+,.2f}<extra></extra>",
    ))
    lo, hi = min(show.min(), 0), max(show.max(), 0)
    pad = 0.2 * (hi - lo)
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"{first} → {last}")
    out = delta.sort_values(ascending=False).round(2).reset_index()
    out.columns = ["Category", f"Change {first}→{last} (€ per insured year)"]
    out["Category"] = out["Category"].map(category_label)
    return fig, out


@chart("chart-ov-age", "How the age profile shifted",
       "Real € per insured year by age band, first against latest year", height=330)
def overview_age(f):
    """Age profile in the first and the headline year."""
    first, last = f["year_min"], headline_year(f)
    t = tokens(f)
    fig, out = go.Figure(), None
    runs = [(last, t["series"][0])] if first == last else [
        (first, t["neutral"]), (last, t["series"][0])]
    for year, color in runs:
        df = _require(age_rates(at_year(f, year, age_groups=[])), "cost_rate")
        fig.add_trace(go.Scatter(
            x=df["age_group"], y=df["cost_rate"], mode="lines+markers", name=str(year),
            line=dict(width=2.5, color=color),
            marker=dict(size=8, color=color, line=dict(width=2, color=t["surface"])),
            hovertemplate="€%{y:,.0f}<extra>" + str(year) + "</extra>",
        ))
        part = df[["age_group", "cost_rate"]].round(0).rename(
            columns={"age_group": "Age band", "cost_rate": f"{RATE} {year}"})
        out = part if out is None else out.merge(part, on="Age band", how="outer")
    age_axis(fig, AGE_GROUPS)
    fig.update_yaxes(tickformat=",.0f", rangemode="tozero", tickprefix="€")
    style(fig, f, hovermode="x unified", showlegend=len(runs) > 1)
    return fig, out


@chart("chart-ov-regions", "Regional extremes",
       "Five highest and five lowest gemeenten, % from the overall average", height=330)
def overview_regions(f):
    """Highest and lowest gemeenten relative to the average of the active slice."""
    year = headline_year(f)
    fy = at_year(f, year)
    df = gemeente_rates(fy)
    if len(df) < 3:
        raise NoData("Select at least three gemeenten, or clear the region filter.")
    avg = float((df["cost_rate"] * df["insured_years"]).sum() / df["insured_years"].sum())
    if avg <= 0:
        raise NoData()
    df["dev"] = (df["cost_rate"] / avg - 1) * 100
    df = df.sort_values("dev")
    show = df if len(df) <= 10 else pd.concat([df.head(5), df.tail(5)])
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=show["dev"], y=show["name"], orientation="h",
        marker_color=[t["neg"] if v > 0 else t["pos"] for v in show["dev"]],
        text=[f"{v:+.0f}%" for v in show["dev"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=t["ink2"], size=12), customdata=show[["cost_rate"]],
        hovertemplate="%{y}: €%{customdata[0]:,.0f} (%{x:+.1f}%)<extra></extra>",
    ))
    lo, hi = min(show["dev"].min(), 0), max(show["dev"].max(), 0)
    pad = 0.18 * (hi - lo)
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"{year} · average {fmt_eur(avg)}, not adjusted for age")
    out = df.sort_values("dev", ascending=False)[["name", "cost_rate", "dev", "insured_years"]]
    return fig, out.round(1).rename(columns={
        "name": "Gemeente", "cost_rate": RATE, "dev": "vs average (%)",
        "insured_years": "Insured years"})


# Tab 1 — Temporal Trends

@chart("chart-1-1", "Real cost per insured year over time", "Real € (2020) per insured year",
       num="1.1")
def chart_1_1(f):
    """1.1 Real cost per insured year over time."""
    df = _require(yearly(f), "cost_rate")
    t = tokens(f)
    fig = go.Figure()
    _year_line(fig, df, "cost_rate", "Cost rate", t["series"][0], f, t["projected"])
    _end_label(fig, df, "cost_rate", fmt_eur(df["cost_rate"].iloc[-1]), f, shift=10)
    fig.update_yaxes(tickformat=",.0f", tickprefix="€", rangemode="tozero")
    year_axis(fig, f)
    style(fig, f, showlegend=False, hovermode="x unified", margin=dict(l=8, r=56, t=30, b=8))
    out = df[["year", "cost_rate"]].round(2).rename(columns={"year": "Year", "cost_rate": RATE})
    out.insert(1, "Status", _status(df))
    return fig, out


@chart("chart-1-total", "Total real cost per year", "Real € (2020)", num="1.2")
def chart_1_total(f):
    """1.2 Total real cost per year."""
    df = _require(yearly(f), "total_real").copy()
    t = tokens(f)
    div, suffix = eur_scale(df["total_real"].max())
    df["scaled"] = df["total_real"] / div
    fig = go.Figure()
    _year_line(fig, df, "scaled", "Total cost", t["series"][0], f, t["projected"],
               hover="€%{y:,.2f}" + suffix, fill=True)
    _end_label(fig, df, "scaled", fmt_eur(df["total_real"].iloc[-1]), f, shift=10)
    fig.update_yaxes(tickprefix="€", ticksuffix=suffix, rangemode="tozero")
    year_axis(fig, f)
    style(fig, f, showlegend=False, hovermode="x unified", margin=dict(l=8, r=56, t=30, b=8))
    out = df[["year", "total_real"]].round(0).rename(
        columns={"year": "Year", "total_real": "Total real cost (€2020)"})
    out.insert(1, "Status", _status(df))
    return fig, out


def _category_slots(top: list) -> dict:
    """Colour slot per category: a category keeps its slot whatever the filter.

    The eight nationally largest categories own a slot; a smaller one that makes
    the top under some filter takes a slot none of the others is using.
    """
    national = query(f"SELECT {', '.join(f'SUM({c}) AS {c}' for c in COST_COLUMNS)} FROM claims")
    owners = national.iloc[0].astype(float).nlargest(8).index.tolist()
    slots = {c: owners.index(c) for c in top if c in owners}
    free = [i for i in range(8) if i not in slots.values()]
    for c in top:
        if c not in slots:
            slots[c] = free.pop(0)
    return slots


@chart("chart-1-2", "Cost breakdown by care category",
       "Real € (2020) per insured year; five largest categories, the rest pooled",
       num="1.3", height=420)
def chart_1_2(f):
    """1.3 Real cost per insured year, stacked by care category."""
    df = category_rates(f)
    if df.empty or not df[COST_COLUMNS].fillna(0).to_numpy().sum():
        raise NoData()
    # 23 colours cannot be told apart: keep the largest categories, pool the rest.
    top = df[COST_COLUMNS].sum().nlargest(TOP_STACKED_CATEGORIES).index.tolist()
    rest = [c for c in COST_COLUMNS if c not in top]
    other = f"Other ({len(rest)} categories)"
    df[other] = df[rest].fillna(0).sum(axis=1)
    t = tokens(f)
    slots = _category_slots(top)
    fade = [0.55 if is_projected(y) else 1.0 for y in df["year"]]
    fig = go.Figure()
    # Slot order keeps neighbouring segments distinguishable.
    for c in [*sorted(top, key=slots.get), other]:
        name = category_label(c)
        fig.add_trace(go.Bar(
            x=df["year"], y=df[c], name=name,
            marker=dict(color=t["neutral"] if c == other else t["series"][slots[c]],
                        opacity=fade, line=dict(width=1.5, color=t["surface"])),
            hovertemplate="€%{y:,.0f}<extra>" + name + "</extra>",
        ))
    fig.update_yaxes(tickformat=",.0f", tickprefix="€")
    year_axis(fig, f)
    style(fig, f, barmode="stack", hovermode="x unified", barcornerradius=0,
          legend=dict(orientation="v", yanchor="top", y=1, x=1.02, traceorder="reversed"))
    out = df[["year", *top, other]].round(2).rename(
        columns={"year": "Year", **{c: category_label(c) for c in top}})
    out.insert(1, "Status", _status(df))
    return fig, out


@chart("chart-1-3", "Year-on-year growth rate", "% change in the real cost rate", num="1.4",
       height=440)
def chart_1_3(f):
    """1.4 Year-on-year growth of the real cost rate."""
    df = _require(yearly(f), "cost_rate").copy()
    df["yoy"] = df["cost_rate"].pct_change() * 100
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["yoy"])
    if df.empty:
        raise NoData("Pick a range of at least two years to compute growth.")
    t = tokens(f)
    colors = [t[("pos" if v >= 0 else "neg") + ("_proj" if is_projected(y) else "")]
              for y, v in zip(df["year"], df["yoy"])]
    fig = go.Figure(go.Bar(
        x=df["year"], y=df["yoy"], marker_color=colors,
        text=[f"{v:+.1f}" for v in df["yoy"]], textposition="outside", cliponaxis=False,
        textfont=dict(size=10, color=t["ink2"]), textangle=0, constraintext="none",
        hovertemplate="%{x}: %{y:+.2f}%<extra></extra>",
    ))
    fig.add_hline(y=0, line_color=t["axis"], line_width=1)
    fig.update_yaxes(ticksuffix="%")
    year_axis(fig, f)
    style(fig, f, showlegend=False)
    out = df[["year", "yoy"]].round(2).rename(columns={"year": "Year", "yoy": "Growth (%)"})
    out.insert(1, "Status", _status(df))
    return fig, out


@chart("chart-1-catgrowth", "Category growth over filter range",
       "% change in real € per insured year, first to last filtered year",
       num="1.5", height=440)
def chart_1_catgrowth(f):
    """1.5 Growth of each care category over the selected year range."""
    first, last = f["year_min"], f["year_max"]
    if first == last:
        raise NoData("Pick a range of at least two years to compute growth.")
    df = category_rates(f).set_index("year")
    if first not in df.index or last not in df.index:
        raise NoData("Not enough data to compute growth.")
    base, end = df.loc[first].astype(float).fillna(0), df.loc[last].astype(float).fillna(0)
    growth = ((end - base) / base * 100)[base > 0].sort_values(kind="stable")
    if growth.empty:
        raise NoData()
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=growth.values, y=[category_label(c) for c in growth.index], orientation="h",
        marker_color=[t["pos"] if g >= 0 else t["neg"] for g in growth.values],
        text=[f"{g:+.1f}%" for g in growth.values], textposition="outside", cliponaxis=False,
        textfont=dict(size=11, color=t["ink2"]),
        hovertemplate="%{y}: %{x:+.2f}%<extra></extra>",
    ))
    lo, hi = min(growth.min(), 0.0), max(growth.max(), 0.0)
    pad = 0.2 * (hi - lo)
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"{first} → {last}{' (projected)' if is_projected(last) else ''}")
    out = growth.sort_values(ascending=False).round(2).reset_index()
    out.columns = ["Category", f"Growth {first}→{last} (%)"]
    out["Category"] = out["Category"].map(category_label)
    return fig, out


# Tab 2 — Demographics

@chart("chart-2-1", "Cost by age band × year", "Real € (2020) per insured year",
       num="2.1", height=440)
def chart_2_1(f):
    """2.1 Heatmap of the real cost rate by age band and year."""
    # Show all bands regardless of the age filter.
    df = query(f"""
        SELECT year, age_group, {rate_expr(f['category'])} AS cost_rate
        FROM {CLAIMS_TABLE}
        WHERE {build_where({**f, 'age_groups': []})} AND age_group IS NOT NULL
        GROUP BY year, age_group ORDER BY age_group, year
    """)
    df = _require(df, "cost_rate")
    pivot = df.pivot(index="age_group", columns="year", values="cost_rate").sort_index()
    t = tokens(f)
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=[str(y) for y in pivot.columns], y=list(pivot.index),
        colorscale=t["sequential"], xgap=2, ygap=2,
        colorbar=dict(tickformat=",.0f", tickprefix="€", thickness=10, outlinewidth=0,
                      tickfont=dict(size=11, color=t["muted"])),
        hovertemplate="Age %{y} in %{x}: €%{z:,.0f}<extra></extra>",
    ))
    # Categorical axes, or age bands like '00-04' get parsed as dates.
    fig.update_yaxes(type="category")
    fig.update_xaxes(type="category")
    style(fig, f)
    fig.update_yaxes(showgrid=False)
    if shows_projection(f):
        years = list(pivot.columns)
        if ACTUAL_MAX_YEAR in years:
            fig.add_vline(x=years.index(ACTUAL_MAX_YEAR) + 0.5, line_color=t["ink2"],
                          line_width=1.5, line_dash="dot")
        note(fig, f, "projected →")
    out = pivot.round(0).reset_index().rename(columns={"age_group": "Age band"})
    out.columns = [str(c) for c in out.columns]
    return fig, out


def _gender_frame(f: dict, key: str) -> pd.DataFrame:
    """Cost rate by *key* and gender, both genders whatever the filter says."""
    return query(f"""
        SELECT {key}, gender, {rate_expr(f['category'])} AS cost_rate
        FROM {CLAIMS_TABLE}
        WHERE {build_where({**f, 'gender': 'ALL'})} AND gender IN ('V', 'M')
              AND {key} IS NOT NULL
        GROUP BY {key}, gender ORDER BY {key}, gender
    """)


@chart("chart-2-2", "Gender comparison over time", "Real € (2020) per insured year", num="2.2")
def chart_2_2(f):
    """2.2 Real cost rate over time, one line per gender."""
    df = _require(_gender_frame(f, "year"), "cost_rate")
    fig = go.Figure()
    for code, label, color in (("V", "Female", 0), ("M", "Male", 1)):
        sub = df[df["gender"] == code]
        if not sub.empty:
            _year_line(fig, sub, "cost_rate", label, tokens(f)["series"][color], f)
    fig.update_yaxes(tickformat=",.0f", tickprefix="€", rangemode="tozero")
    year_axis(fig, f)
    style(fig, f, hovermode="x unified")
    out = df.pivot(index="year", columns="gender", values="cost_rate").round(2).reset_index()
    return fig, out.rename(columns={"year": "Year", "V": "Female", "M": "Male"})


@chart("chart-2-3", "Age–cost gradient", "Real € (2020) per insured year, selected year",
       num="2.3", needs=("age_year",))
def chart_2_3(f):
    """2.3 Real cost rate by age band for the selected year."""
    year = f["age_year"]
    # The gradient covers every band for the picked year.
    df = _require(age_rates(at_year(f, year, age_groups=[])), "cost_rate")
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=df["age_group"], y=df["cost_rate"],
        marker_color=t["projected"] if is_projected(year) else t["series"][0],
        hovertemplate="Age %{x}: €%{y:,.0f}<extra></extra>",
    ))
    age_axis(fig, AGE_GROUPS)
    fig.update_yaxes(tickformat=",.0f", tickprefix="€")
    note(fig, f, f"{year}{', projected' if is_projected(year) else ''}")
    style(fig, f)
    out = df[["age_group", "cost_rate"]].round(2).rename(
        columns={"age_group": "Age band", "cost_rate": f"{RATE} {year}"})
    return fig, out


@chart("chart-2-concentration", "Share of total cost by age band",
       "% of total real cost over the filter range", num="2.4")
def chart_2_concentration(f):
    """2.4 Share of total real cost by age band."""
    df = age_rates({**f, "age_groups": []})
    if df.empty or df["total"].sum() <= 0:
        raise NoData()
    df["share"] = df["total"] / df["total"].sum() * 100
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=df["age_group"], y=df["share"], marker_color=t["series"][0],
        text=[f"{s:.1f}" for s in df["share"]], textposition="outside", cliponaxis=False,
        textfont=dict(size=10, color=t["ink2"]), textangle=0, constraintext="none",
        customdata=[[fmt_eur(v)] for v in df["total"]],
        hovertemplate="Age %{x}: %{y:.2f}% (%{customdata[0]})<extra></extra>",
    ))
    age_axis(fig, AGE_GROUPS)
    fig.update_yaxes(ticksuffix="%")
    if shows_projection(f):
        note(fig, f, "shares include projected years")
    style(fig, f)
    out = df[["age_group", "share", "total"]].round(2).rename(columns={
        "age_group": "Age band", "share": "Share (%)", "total": "Total real cost (€2020)"})
    return fig, out


@chart("chart-2-5", "Cost by age and gender",
       "Real € (2020) per insured year, for the year selected in card 2.3",
       num="2.5", needs=("age_year",))
def chart_2_5(f):
    """2.5 Age profile of each gender for the selected year."""
    year = f["age_year"]
    df = _require(_gender_frame(at_year(f, year, age_groups=[]), "age_group"), "cost_rate")
    t = tokens(f)
    fig = go.Figure()
    for code, label, color in (("V", "Female", 0), ("M", "Male", 1)):
        sub = df[df["gender"] == code]
        fig.add_trace(go.Scatter(
            x=sub["age_group"], y=sub["cost_rate"], mode="lines+markers", name=label,
            line=dict(width=2.5, color=t["series"][color]),
            marker=dict(size=8, color=t["series"][color], line=dict(width=2, color=t["surface"])),
            hovertemplate="€%{y:,.0f}<extra>" + label + "</extra>",
        ))
    age_axis(fig, AGE_GROUPS)
    fig.update_yaxes(tickformat=",.0f", tickprefix="€", rangemode="tozero")
    note(fig, f, f"{year}{', projected' if is_projected(year) else ''}")
    style(fig, f, hovermode="x unified")
    out = df.pivot(index="age_group", columns="gender", values="cost_rate").round(2).reset_index()
    return fig, out.rename(columns={"age_group": "Age band", "V": "Female", "M": "Male"})


# Tab 3 — Geographic

def _map_layout(fig, f, zoom=6.2):
    t = tokens(f)
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=t["ink2"]),
        map=dict(style=t["map_style"], center=dict(lat=52.15, lon=5.3), zoom=zoom),
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["axis"], font=dict(color=t["ink"])),
    )
    if shows_projection(f):
        lo = max(f["year_min"], ACTUAL_MAX_YEAR + 1)
        fig.add_annotation(
            text=f"Includes projected years {lo}–{f['year_max']}", xref="paper", yref="paper",
            x=0.01, y=0.99, xanchor="left", yanchor="top", showarrow=False, borderpad=5,
            font=dict(size=11, color=t["ink"]), bgcolor=t["surface"], bordercolor=t["axis"],
        )
    return fig


def _rate_bar(t):
    return dict(title=dict(text="€ / insured year", font=dict(size=11)), tickformat=",.0f",
                tickprefix="€", thickness=10, outlinewidth=0, len=0.42,
                x=0.015, xanchor="left", y=0.93, yanchor="top", bgcolor=t["surface"],
                xpad=8, ypad=8,
                tickfont=dict(size=11, color=t["muted"]))


@chart("chart-3-1", "Real cost per insured year by gemeente",
       "Colour clipped at the 5th–95th percentile; click a gemeente to open its profile",
       num="3.1", height=600)
def chart_3_1(f):
    """3.1 Choropleth of the real cost rate by gemeente."""
    if GEOJSON is None:
        raise NoData("Choropleth disabled — could not load gemeente_2023.geojson")
    df = gemeente_rates(f)
    if df.empty:
        raise NoData()
    t = tokens(f)
    fig = go.Figure(go.Choroplethmap(
        geojson=GEOJSON, locations=df["gementee_code"], featureidkey=GEOJSON_KEY,
        z=df["cost_rate"], colorscale=t["sequential"], colorbar=_rate_bar(t),
        zmin=df["cost_rate"].quantile(0.05), zmax=df["cost_rate"].quantile(0.95),
        marker=dict(opacity=0.85, line=dict(width=0.6, color=t["surface"])),
        customdata=df[["name", "gementee_code", "insured_years", "n_insured"]],
        hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>€%{z:,.0f} per insured year"
                      "<br>%{customdata[2]:,.0f} insured years"
                      "<br>%{customdata[3]:,.0f} insured persons<extra></extra>",
    ))
    _map_layout(fig, f)
    out = df.sort_values("cost_rate", ascending=False)[
        ["name", "gementee_code", "cost_rate", "insured_years", "n_insured"]].round(2)
    return fig, out.rename(columns={
        "name": "Gemeente", "gementee_code": "Code", "cost_rate": RATE,
        "insured_years": "Insured years", "n_insured": "Insured persons"})


@chart("chart-3-2", "Cost at PC3 resolution",
       "Sized by insured years, coloured by real € per insured year", num="3.2", height=660)
def chart_3_2(f):
    """3.2 PC3 points sized by insured years and coloured by cost rate."""
    df = query(f"""
        SELECT postal_code_3, any_value(gementee) AS gementee,
               AVG(latitude) AS lat, AVG(longitude) AS lon,
               SUM(number_of_insured) AS n_insured, SUM(insured_years) AS insured_years,
               {rate_expr(f['category'])} AS cost_rate
        FROM {CLAIMS_TABLE}
        WHERE {build_where(f)} AND latitude IS NOT NULL AND longitude IS NOT NULL
        GROUP BY postal_code_3 ORDER BY postal_code_3
    """).dropna(subset=["cost_rate", "lat", "lon"])
    df = df[df["insured_years"] > 0]
    if df.empty:
        raise NoData()
    df["name"] = df["gementee"].map(GEMEENTE_NAME)
    t = tokens(f)
    fig = go.Figure(go.Scattermap(
        lat=df["lat"], lon=df["lon"], mode="markers",
        marker=dict(
            size=df["insured_years"], sizemode="area", sizemin=3,
            sizeref=2 * df["insured_years"].max() / 22 ** 2,
            color=df["cost_rate"], colorscale=t["sequential"], colorbar=_rate_bar(t),
            cmin=df["cost_rate"].quantile(0.05), cmax=df["cost_rate"].quantile(0.95),
            opacity=0.85),
        customdata=df[["postal_code_3", "name", "cost_rate", "insured_years", "n_insured"]],
        hovertemplate="<b>PC3 %{customdata[0]}</b> · %{customdata[1]}"
                      "<br>€%{customdata[2]:,.0f} per insured year"
                      "<br>%{customdata[3]:,.0f} insured years"
                      "<br>%{customdata[4]:,.0f} insured persons<extra></extra>",
    ))
    _map_layout(fig, f, zoom=5.9)
    out = df[["postal_code_3", "name", "cost_rate", "insured_years", "n_insured"]].round(2)
    return fig, out.rename(columns={
        "postal_code_3": "PC3", "name": "Gemeente", "cost_rate": RATE,
        "insured_years": "Insured years", "n_insured": "Insured persons"})


@chart("chart-3-distribution", "Distribution of cost rates across gemeenten",
       "Box per year, real € (2020) per insured year; dashed line is the mean",
       num="3.4", height=440)
def chart_3_distribution(f):
    """3.4 Distribution of the real cost rate across gemeenten."""
    df = query(f"""
        SELECT year, gementee, {rate_expr(f['category'])} AS rate
        FROM {CLAIMS_TABLE}
        WHERE {build_where(f)} AND gementee IS NOT NULL
        GROUP BY year, gementee
        HAVING SUM(insured_years) > 0
        ORDER BY year, gementee
    """)
    df = _require(df, "rate")
    df["name"] = df["gementee"].map(GEMEENTE_NAME)
    t = tokens(f)
    fig = go.Figure()
    for projected, name, line, fill in (
        (False, "Actual", t["series"][0], t["wash"]),
        (True, "Projected", t["projected"], t["wash2"]),
    ):
        sub = df[[is_projected(y) == projected for y in df["year"]]]
        if sub.empty:
            continue
        fig.add_trace(go.Box(
            x=sub["year"], y=sub["rate"], name=name, boxpoints="outliers", boxmean=True,
            line=dict(color=line, width=1.5), fillcolor=fill,
            marker=dict(size=4, opacity=0.6, color=line),
            customdata=sub[["name"]], hoveron="points",
            hovertemplate="%{customdata[0]}, %{x}: €%{y:,.0f}<extra></extra>",
        ))
    fig.update_yaxes(tickformat=",.0f", tickprefix="€")
    year_axis(fig, f)
    style(fig, f, showlegend=shows_projection(f), boxmode="overlay")
    out = df.groupby("year")["rate"].describe()[["min", "25%", "50%", "mean", "75%", "max"]]
    out = out.round(0).reset_index().rename(columns={"year": "Year", "50%": "median"})
    return fig, out


@chart("chart-3-5", "Cost level against growth",
       "One dot per gemeente; lines mark the averages", num="3.5", height=440)
def chart_3_5(f):
    """3.5 Gemeente cost rate in the headline year against its growth."""
    first, last = f["year_min"], headline_year(f)
    if first == last:
        raise NoData("Pick a range of at least two years to compute growth.")
    a = gemeente_rates(at_year(f, first)).set_index("gementee")
    b = gemeente_rates(at_year(f, last)).set_index("gementee")
    df = b.join(a[["cost_rate"]].rename(columns={"cost_rate": "base"}), how="inner")
    df = df[df["base"] > 0]
    if df.empty:
        raise NoData()
    df["growth"] = (df["cost_rate"] / df["base"] - 1) * 100
    t = tokens(f)
    fig = go.Figure(go.Scatter(
        x=df["cost_rate"], y=df["growth"], mode="markers",
        marker=dict(size=np.clip(np.sqrt(df["insured_years"]) / 16, 7, 34),
                    color=t["series"][0], opacity=0.55,
                    line=dict(width=1, color=t["surface"])),
        customdata=df[["name", "insured_years"]],
        hovertemplate="<b>%{customdata[0]}</b><br>€%{x:,.0f} per insured year"
                      "<br>%{y:+.1f}% growth<br>%{customdata[1]:,.0f} insured years<extra></extra>",
    ))
    # Population-weighted averages, so they match the KPI strip.
    avg = (df["cost_rate"] * df["insured_years"]).sum() / df["insured_years"].sum()
    iy_a = a.loc[df.index, "insured_years"]
    growth = (avg / ((df["base"] * iy_a).sum() / iy_a.sum()) - 1) * 100
    fig.add_vline(x=avg, line_color=t["axis"], line_width=1)
    fig.add_hline(y=growth, line_color=t["axis"], line_width=1)
    fig.update_xaxes(title=dict(text=f"€ per insured year, {last}", font=dict(size=12)),
                     tickformat=",.0f", tickprefix="€")
    fig.update_yaxes(title=dict(text=f"Growth {first} → {last}", font=dict(size=12)),
                     ticksuffix="%")
    note(fig, f, "dot size = insured years")
    style(fig, f)
    out = df.sort_values("growth", ascending=False)[["name", "cost_rate", "growth",
                                                     "insured_years"]]
    return fig, out.round(2).rename(columns={
        "name": "Gemeente", "cost_rate": f"{RATE} {last}",
        "growth": f"Growth {first}→{last} (%)", "insured_years": "Insured years"})


# Gemeente profile — the profiled gemeente against the Netherlands

def _local_national(f: dict) -> tuple:
    """Filter states of the profiled gemeente and of the whole country."""
    return {**f, "gementees": [f["profile"]]}, {**f, "gementees": []}


def _profile_name(f: dict) -> str:
    return GEMEENTE_NAME.get(f["profile"], f["profile"])


@chart("chart-4-1", "Cost rate against the Netherlands", "Real € (2020) per insured year",
       num="4.1", needs=("profile",))
def chart_4_1(f):
    """4.1 Cost rate of the profiled gemeente and the Netherlands over time."""
    loc, nat = _local_national(f)
    a, b = _require(yearly(loc), "cost_rate"), _require(yearly(nat), "cost_rate")
    t = tokens(f)
    fig = go.Figure()
    _year_line(fig, b, "cost_rate", "Netherlands", t["neutral"], f)
    _year_line(fig, a, "cost_rate", _profile_name(f), t["series"][0], f)
    fig.update_yaxes(tickformat=",.0f", tickprefix="€", rangemode="tozero")
    year_axis(fig, f)
    style(fig, f, hovermode="x unified")
    out = a[["year", "cost_rate"]].merge(b[["year", "cost_rate"]], on="year").round(2)
    out.columns = ["Year", _profile_name(f), "Netherlands"]
    return fig, out


@chart("chart-4-2", "Cost rate by age", "Real € (2020) per insured year",
       num="4.2", needs=("profile",))
def chart_4_2(f):
    """4.2 Age profile of the profiled gemeente and the Netherlands."""
    year = headline_year(f)
    loc, nat = _local_national(at_year(f, year, age_groups=[]))
    t = tokens(f)
    fig, frames = go.Figure(), []
    for state, name, color in ((nat, "Netherlands", t["neutral"]),
                               (loc, _profile_name(f), t["series"][0])):
        df = _require(age_rates(state), "cost_rate")
        fig.add_trace(go.Scatter(
            x=df["age_group"], y=df["cost_rate"], mode="lines+markers", name=name,
            line=dict(width=2.5, color=color),
            marker=dict(size=8, color=color, line=dict(width=2, color=t["surface"])),
            hovertemplate="€%{y:,.0f}<extra>" + name + "</extra>",
        ))
        frames.append(df.set_index("age_group")["cost_rate"].round(0).rename(name))
    age_axis(fig, AGE_GROUPS)
    fig.update_yaxes(tickformat=",.0f", tickprefix="€", rangemode="tozero")
    note(fig, f, str(year))
    style(fig, f, hovermode="x unified")
    return fig, pd.concat(frames, axis=1).reset_index().rename(columns={"age_group": "Age band"})


@chart("chart-4-3", "Gap to the Netherlands by care category",
       "Difference in real € per insured year; ten largest gaps", num="4.3", height=400,
       needs=("profile",))
def chart_4_3(f):
    """4.3 Category gaps between the profiled gemeente and the Netherlands."""
    year = headline_year(f)
    loc, nat = _local_national(at_year(f, year))
    a, b = category_rates(loc), category_rates(nat)
    if a.empty or b.empty:
        raise NoData()
    gap = (a.iloc[0][COST_COLUMNS].astype(float).fillna(0)
           - b.iloc[0][COST_COLUMNS].astype(float).fillna(0))
    top = gap.loc[gap.abs().nlargest(10).index].sort_values()
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=top.values, y=[category_label(c) for c in top.index], orientation="h",
        marker_color=[t["neg"] if v > 0 else t["pos"] for v in top.values],
        text=[f"{'+' if v > 0 else '−'}{fmt_eur(abs(v))}" for v in top.values],
        textposition="outside", cliponaxis=False, textfont=dict(color=t["ink2"], size=12),
        hovertemplate="%{y}: €%{x:+,.2f}<extra></extra>",
    ))
    lo, hi = min(top.min(), 0), max(top.max(), 0)
    pad = 0.2 * ((hi - lo) or 1)
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"{year} · not adjusted for age")
    out = gap.sort_values(ascending=False).round(2).reset_index()
    out.columns = ["Category", f"Gap {year} (€ per insured year)"]
    out["Category"] = out["Category"].map(category_label)
    return fig, out


@chart("chart-4-4", "Position among all gemeenten",
       "Gemeenten by real € per insured year", num="4.4", height=400, needs=("profile",))
def chart_4_4(f):
    """4.4 Histogram of gemeente cost rates with the profiled gemeente marked."""
    year = headline_year(f)
    df = gemeente_rates(at_year(f, year, gementees=[]))
    mine = df[df["gementee"] == f["profile"]]
    if mine.empty:
        raise NoData()
    t = tokens(f)
    fig = go.Figure(go.Histogram(
        x=df["cost_rate"], nbinsx=32, marker_color=t["neutral"],
        hovertemplate="€%{x}: %{y} gemeenten<extra></extra>",
    ))
    x = float(mine["cost_rate"].iloc[0])
    fig.add_vline(x=x, line_color=t["series"][0], line_width=2.5)
    fig.add_annotation(x=x, y=1, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"{_profile_name(f)} {fmt_eur(x)}",
                       font=dict(color=t["ink"], size=12))
    fig.update_xaxes(tickformat=",.0f", tickprefix="€")
    style(fig, f, bargap=0.08, barcornerradius=2)
    out = df.sort_values("cost_rate", ascending=False)[["name", "cost_rate", "insured_years"]]
    out = out.round(2).rename(columns={"name": "Gemeente", "cost_rate": f"{RATE} {year}",
                                       "insured_years": "Insured years"})
    return fig, out
