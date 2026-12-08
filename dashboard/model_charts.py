"""Every chart of the model results dashboard, as functions of the filter state.

Registered in `CHARTS` (see `dashboard.registry`), from which `app_models.py`
creates the cards and the callbacks.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard import model_data as d
from dashboard.geo import GEOJSON, GEOJSON_KEY
from dashboard.registry import NoData, Registry
from dashboard.theme import (
    FONT, age_axis, fmt_eur, hbar_style, note, style, tokens,
)
from modeling import config

# Segmented charts show this many gemeenten.
TOP_REGIONS = 25
BEESWARM_POINTS = 5000
DEPENDENCE_POINTS = 6000
# Fixed colour slot per model. The four SHAP/base learners hold the first four,
# in model order, so neighbours stay distinguishable; the plain linear models
# are near-identical and share the neutral.
MODEL_SLOTS = {"random_forest": 0, "xgboost": 1, "lightgbm": 2, "catboost": 3,
               "stacked": 4, "gbm": 5, "ridge_ag": 6}

CHARTS = Registry(filters="model-filter-store")
chart = CHARTS.chart


def _model_color(model: str, t: dict) -> str:
    return t["series"][MODEL_SLOTS[model]] if model in MODEL_SLOTS else t["neutral"]


def _highlight(models, f: dict) -> list:
    """Accent for the selected model, neutral for the rest."""
    t = tokens(f)
    return [t["pos"] if m == f["model"] else t["neutral"] for m in models]


def _labels(models) -> list:
    return [d.MODEL_LABELS[m] for m in models]


def _require(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise NoData()
    return df


def _metric_cols(df: pd.DataFrame) -> pd.DataFrame:
    """The metric columns of *df*, rounded and labelled."""
    out = df[[*d.METRICS]].copy()
    for k, (_, digits, _) in d.METRICS.items():
        out[k] = out[k].round(max(digits, 2))
    return out.rename(columns={k: v[0] for k, v in d.METRICS.items()})


def _signed_bars(fig_x, names, f, text, hover, positive_is_bad=True):
    """Horizontal bars around zero, coloured by sign."""
    t = tokens(f)
    up, down = ("neg", "pos") if positive_is_bad else ("pos", "neg")
    fig = go.Figure(go.Bar(
        x=fig_x, y=names, orientation="h",
        marker_color=[t[up] if v > 0 else t[down] for v in fig_x],
        text=text, textposition="outside", cliponaxis=False,
        textfont=dict(color=t["ink2"], size=12), hovertemplate=hover,
    ))
    lo, hi = min(fig_x.min(), 0), max(fig_x.max(), 0)
    pad = 0.22 * ((hi - lo) or 1)
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    return fig


def _line(x, y, name, color, t, hover, **line):
    return go.Scatter(
        x=x, y=y, mode="lines+markers", name=name, line=dict(width=2.5, color=color, **line),
        marker=dict(size=8, color=color, line=dict(width=2, color=t["surface"])),
        hovertemplate=hover + "<extra>" + name + "</extra>")


def _year_axis(fig, f):
    fig.update_xaxes(tickformat="d", dtick=1, range=[f["year_min"] - 0.3, f["year_max"] + 0.3])


# Overview

@chart("chart-m-o-gain", "Improvement over linear regression",
       "Reduction in RMSE relative to the linear baseline", height=490)
def overview_gain(f):
    """RMSE reduction of every model against linear regression."""
    df = _require(d.by_model(f))
    if "linear" not in df.index or not df.loc["linear", "rmse"]:
        raise NoData("The linear baseline has no predictions to compare with.")
    gain = (1 - df["rmse"] / df.loc["linear", "rmse"]) * 100
    # Ridge and Lasso differ by less than a label shows; "-0.0%" would mislead.
    gain = gain.drop("linear")
    gain = gain.where(gain.abs() >= 0.05, 0.0).sort_values()
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=gain.values, y=_labels(gain.index), orientation="h",
        marker_color=_highlight(gain.index, f),
        text=[f"{v:.1f}%  ·  €{df.loc[m, 'rmse']:,.0f}"
              for m, v in gain.items()],
        textposition="outside", cliponaxis=False, textfont=dict(color=t["ink2"], size=12),
        hovertemplate="%{y}: %{x:+.2f}%<extra></extra>",
    ))
    lo, hi = min(gain.min(), 0), max(gain.max(), 0)
    span = (hi - lo) or 1
    fig.update_xaxes(range=[lo - (0.35 * span if lo < 0 else 0.02 * span), hi + 0.6 * span])
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"baseline RMSE €{df.loc['linear', 'rmse']:,.0f}")
    out = pd.DataFrame({"Model": _labels(df.index), "RMSE (€)": df["rmse"].round(1).values,
                        "Reduction vs linear (%)":
                        ((1 - df["rmse"] / df.loc["linear", "rmse"]) * 100).round(2).values})
    return fig, out


@chart("chart-m-o-level", "Predicted against actual level",
       "Cost rate per test year; label: mean residual, + is under-predicted")
def overview_level(f):
    """Weighted mean actual and predicted rate per test year."""
    df = _require(d.metrics(f, by=["year"], models=[f["model"]]))
    t = tokens(f)
    fig = go.Figure([
        _line(df["year"], df["actual"], "Actual", t["series"][0], t, "€%{y:,.0f}"),
        _line(df["year"], df["predicted"], "Predicted", t["series"][1], t, "€%{y:,.0f}"),
    ])
    for r in df.itertuples():
        fig.add_annotation(x=r.year, y=max(r.actual, r.predicted), text=f"{r.bias_pct:+.1f}%",
                           showarrow=False, yshift=16, font=dict(size=12, color=t["ink"]))
    top = max(df["actual"].max(), df["predicted"].max())
    fig.update_yaxes(tickformat=",.0f", tickprefix="€", range=[0, top * 1.18])
    _year_axis(fig, f)
    style(fig, f, hovermode="x unified")
    out = df[["year", "actual", "predicted", "bias_pct"]].round(2)
    return fig, out.rename(columns={"year": "Year", "actual": "Actual", "predicted": "Predicted",
                                    "bias_pct": "Mean residual (%)"})


@chart("chart-m-o-drift", "Error as the horizon grows", "RMSE per test year, every model")
def overview_drift(f):
    """RMSE per test year; the selected model in colour, the others muted."""
    df = _require(d.metrics(f, by=["model", "year"]))
    t = tokens(f)
    fig = go.Figure()
    models = [m for m in config.MODEL_KEYS if m in set(df["model"]) and m != f["model"]]
    for m in models:
        sub = df[df["model"] == m]
        fig.add_trace(go.Scatter(
            x=sub["year"], y=sub["rmse"], mode="lines+markers", name=d.MODEL_LABELS[m],
            line=dict(width=1.5, color=t["neutral"]), marker=dict(size=5, color=t["neutral"]),
            hovertemplate="%{x}: €%{y:,.0f}<extra>" + d.MODEL_LABELS[m] + "</extra>",
            showlegend=m == models[0], legendgroup="others",
        ))
    if models:
        fig.data[0].update(name="Other models")
    sub = df[df["model"] == f["model"]]
    fig.add_trace(_line(sub["year"], sub["rmse"], d.MODEL_LABELS[f["model"]], t["series"][0], t,
                        "%{x}: €%{y:,.0f}"))
    fig.update_yaxes(tickformat=",.0f", tickprefix="€", rangemode="tozero")
    _year_axis(fig, f)
    style(fig, f)
    out = df.pivot(index="model", columns="year", values="rmse").round(1)
    out = out.reindex([m for m in config.MODEL_KEYS if m in out.index])
    out.index = _labels(out.index)
    out.columns = [str(c) for c in out.columns]
    return fig, out.rename_axis("Model").reset_index()


@chart("chart-m-o-share", "Where the error sits",
       "Share of squared error against share of insured years, by age band")
def overview_share(f):
    """Share of weighted squared error and of exposure per age band."""
    df = _require(d.metrics({**f, "age_groups": []}, by=["age_group"], models=[f["model"]]))
    if df["sse"].sum() <= 0:
        raise NoData()
    t = tokens(f)
    err = df["sse"] / df["sse"].sum() * 100
    pop = df["exposure"] / df["exposure"].sum() * 100
    fig = go.Figure([
        _line(df["age_group"], err, "Squared error", t["series"][0], t, "%{y:.1f}%"),
        _line(df["age_group"], pop, "Insured years", t["neutral"], t, "%{y:.1f}%"),
    ])
    age_axis(fig, d.AGE_GROUPS)
    fig.update_yaxes(ticksuffix="%", rangemode="tozero")
    style(fig, f, hovermode="x unified")
    return fig, pd.DataFrame({"Age band": df["age_group"], "Squared error (%)": err.round(2),
                              "Insured years (%)": pop.round(2)})


@chart("chart-m-o-category", "How predictable each category is",
       "R² on the test years, selected model; all cost categories", height=340)
def overview_category(f):
    """R² of the selected model per cost category."""
    df = _require(d.metrics(f, by=["target"], models=[f["model"]], targets=d.TARGETS))
    df = df.dropna(subset=["r2"]).sort_values("r2")
    top = df if len(df) <= 10 else pd.concat([df.head(5), df.tail(5)])
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=top["r2"], y=[d.TARGET_LABELS[k] for k in top["target"]], orientation="h",
        marker_color=[t["pos"] if k == f["target"] or f["target"] == d.TOTAL else t["neutral"]
                      for k in top["target"]],
        text=[f"{v:.3f}" for v in top["r2"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=t["ink2"], size=12), hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    lo = top["r2"].min()
    fig.update_xaxes(range=[lo * 1.1 - 0.4 if lo < 0 else 0, max(top["r2"].max(), 0) + 0.35])
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"five best and five worst of {len(df)}" if len(df) > 10 else "")
    out = pd.concat([df[["target"]], _metric_cols(df)], axis=1).iloc[::-1]
    out["target"] = out["target"].map(d.TARGET_LABELS)
    return fig, out.rename(columns={"target": "Cost category"})


# Tab 1 — Model Comparison

def comparison(f: dict) -> pd.DataFrame:
    """Full-test-set metrics of every model for the selected cost category."""
    ov = d.overall()
    if ov.empty:
        return ov
    sub = ov[ov["target"] == f["target"]].set_index("model")
    return sub.reindex([m for m in config.MODEL_KEYS if m in sub.index])


@chart("chart-m-1-2", "Metric comparison", "Full test set, selected cost category",
       num="1.2", height=400, needs=("cmp_metric",))
def chart_1_2(f):
    """1.2 One metric for every model."""
    metric = f["cmp_metric"]
    df = _require(comparison(f)).dropna(subset=[metric])
    label, _, lower = d.METRICS[metric]
    # Best model on top.
    df = df.sort_values(metric, ascending=not lower)
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=df[metric], y=_labels(df.index), orientation="h",
        marker_color=_highlight(df.index, f),
        text=[d.fmt_metric(metric, v) for v in df[metric]], textposition="outside",
        cliponaxis=False, textfont=dict(color=t["ink2"], size=12),
        hovertemplate="%{y}: %{x:,.3f}<extra></extra>",
    ))
    fig.update_xaxes(range=[min(0, df[metric].min()), max(df[metric].max(), 0) * 1.2])
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"{label} · {'lower' if lower else 'higher'} is better")
    out = _metric_cols(df)
    out.insert(0, "Model", _labels(df.index))
    return fig, out.iloc[::-1]


@chart("chart-m-1-4", "How certain the ranking is",
       "RMSE with 95% bootstrap interval; total cost, full test set", num="1.4", height=360)
def chart_1_4(f):
    """1.4 Bootstrap interval of every model's RMSE (total target)."""
    res = d.intervals().get("models", {})
    rows = [{"model": m, **res[m]["rmse"], **{f"delta_{k}": v for k, v in
             res[m].get("delta_rmse_vs_baseline", {}).items()}}
            for m in config.MODEL_KEYS if m in res]
    if not rows:
        raise NoData("No interval artifacts. Run `uv run python -m modeling.bootstrap_ci`.")
    df = pd.DataFrame(rows).sort_values("point", ascending=False)
    t = tokens(f)
    fig = go.Figure(go.Scatter(
        x=df["point"], y=_labels(df["model"]), mode="markers",
        marker=dict(size=10, color=_highlight(df["model"], f),
                    line=dict(width=2, color=t["surface"])),
        error_x=dict(type="data", symmetric=False, array=df["ci_hi"] - df["point"],
                     arrayminus=df["point"] - df["ci_lo"], color=t["muted"], thickness=2, width=5),
        customdata=df[["ci_lo", "ci_hi"]],
        hovertemplate="%{y}: €%{x:,.1f} (%{customdata[0]:,.1f}–%{customdata[1]:,.1f})"
                      "<extra></extra>",
    ))
    style(fig, f, showlegend=False)
    fig.update_yaxes(type="category", tickfont=dict(size=12, color=t["ink2"]),
                     ticklabelstandoff=8)
    fig.update_xaxes(tickprefix="€", tickformat=",.0f")
    out = df.iloc[::-1].round(1).rename(columns={
        "model": "Model", "point": "RMSE (€)", "ci_lo": "95% low", "ci_hi": "95% high",
        "delta_point": "Δ vs stack", "delta_ci_lo": "Δ low", "delta_ci_hi": "Δ high"})
    out["Model"] = out["Model"].map(d.MODEL_LABELS)
    return fig, out


@chart("chart-m-1-5", "Accuracy against training cost",
       "Full-test-set RMSE by training time for all targets (log scale)", num="1.5", height=360)
def chart_1_5(f):
    """1.5 RMSE against total training time."""
    tm = d.timings()
    cmp_ = comparison(f)
    if tm.empty or cmp_.empty:
        raise NoData("No timing records.")
    df = tm.set_index("model").join(cmp_[["rmse"]], how="inner").reset_index()
    df = df[df["train_seconds_total"] > 0]
    _require(df)
    t = tokens(f)
    # Linear and Ridge sit next to each other: one label for both.
    both = {"linear", "ridge"} <= set(df["model"])
    short = {"linear": "Ridge, Linear", "ridge": ""} if both else {}
    place = {"lightgbm": "bottom center", "random_forest": "middle right"}
    fig = go.Figure(go.Scatter(
        x=df["train_seconds_total"], y=df["rmse"], mode="markers+text",
        text=[short.get(m, d.MODEL_LABELS[m]) for m in df["model"]],
        textposition=[place.get(m, "top center") for m in df["model"]],
        textfont=dict(size=12, color=t["ink2"]), cliponaxis=False,
        marker=dict(size=13, color=_highlight(df["model"], f),
                    line=dict(width=2, color=t["surface"])),
        customdata=[[d.MODEL_LABELS[m], s] for m, s in zip(df["model"], df["model_size_mb"])],
        hovertemplate="<b>%{customdata[0]}</b><br>RMSE €%{y:,.0f}<br>%{x:,.1f} s"
                      "<br>%{customdata[1]:,.1f} MB<extra></extra>",
    ))
    lo, hi = np.log10(df["train_seconds_total"].min()), np.log10(df["train_seconds_total"].max())
    ticks = [10 ** k for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)]
    fig.update_xaxes(type="log", range=[lo - 0.45, hi + 0.45], tickvals=ticks,
                     ticktext=[f"{v:g}" for v in ticks],
                     title=dict(text="Training time, seconds", font=dict(size=12)))
    pad = 0.15 * (df["rmse"].max() - df["rmse"].min() or 1)
    fig.update_yaxes(tickprefix="€", tickformat=",.0f",
                     range=[df["rmse"].min() - pad, df["rmse"].max() + pad])
    note(fig, f, "the stack has no training time of its own")
    style(fig, f, showlegend=False)
    out = df[["model", "train_seconds_total", "model_size_mb", "rmse"]].round(2)
    out["model"] = out["model"].map(d.MODEL_LABELS)
    return fig, out.rename(columns={"model": "Model", "train_seconds_total": "Train time (s)",
                                    "model_size_mb": "Model size (MB)", "rmse": "RMSE (€)"})


# Tab 2 — Prediction Diagnostics

def _dots(x, y, xmax, ymax, hover, f, symmetric_y=False, bins=120):
    """One dot per cell, coloured by how many cells lie around it (log scale).

    Plain dots for 80k+ cells merge into one blob; the colour keeps the dense
    core readable. The local count is interpolated between histogram bins, so
    the colour changes smoothly, and the densest dots are drawn last.
    """
    t = tokens(f)
    ymin = -ymax if symmetric_y else 0.0
    keep = (x >= 0) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    x, y = x[keep], y[keep]
    counts, _, _ = np.histogram2d(x, y, bins=bins, range=[[0, xmax], [ymin, ymax]])

    def position(v, lo, hi):
        """Bin index left of each value and the distance past that bin's centre."""
        pos = np.clip((v - lo) / (hi - lo) * bins - 0.5, 0, bins - 1)
        left = np.minimum(pos.astype(int), bins - 2)
        return left, pos - left

    (i, u), (j, v) = position(x, 0.0, xmax), position(y, ymin, ymax)
    local = (counts[i, j] * (1 - u) * (1 - v) + counts[i + 1, j] * u * (1 - v)
             + counts[i, j + 1] * (1 - u) * v + counts[i + 1, j + 1] * u * v)
    color = np.log10(np.maximum(local, 1))
    order = np.argsort(color, kind="stable")
    # float32 keeps the 80k+ dots small to send.
    x, y, color = (np.asarray(a[order], dtype=np.float32) for a in (x, y, color))
    marker = dict(size=3 if len(x) > 20_000 else 4 if len(x) > 2_000 else 7, color=t["pos"])
    if len(color) and color[-1] >= 1:  # at least ten cells nearby somewhere
        marker.update(
            color=color, colorscale=t["density"], cmin=0, cmax=float(color[-1]),
            colorbar=dict(title=dict(text="cells<br>nearby", font=dict(size=11)),
                          tickvals=[0, 1, 2, 3, 4], ticktext=["1", "10", "100", "1k", "10k"],
                          thickness=10, outlinewidth=0,
                          tickfont=dict(size=11, color=t["muted"])))
    return go.Scattergl(x=x, y=y, mode="markers", showlegend=False, name="cells", marker=marker,
                        hovertemplate=hover + "<extra></extra>")


def _limit(*values) -> float:
    """99.5th percentile over *values*, so a few outliers do not squash the plot."""
    return float(np.nanpercentile(np.concatenate(values), 99.5)) or 1.0


def _worst_cells(df: pd.DataFrame) -> pd.DataFrame:
    """The 500 cells with the largest absolute error."""
    out = df.assign(residual=df["y_true"] - df["y_pred"])
    out = out.reindex(out["residual"].abs().nlargest(500).index)
    out["gementee"] = [d.segment_label("gementee", g) if pd.notna(g) else "Unknown"
                       for g in out["gementee"]]
    out["gender"] = out["gender"].map(d.GENDER_LABELS)
    return out.round(1).rename(columns={
        "year": "Year", "postal_code_3": "PC3", "gementee": "Gemeente", "age_group": "Age band",
        "gender": "Gender", "y_true": "Actual", "y_pred": "Predicted", "weight": "Insured years",
        "residual": "Residual"})


@chart("chart-m-2-1", "Actual against predicted",
       "One dot per cell, € per insured year; the table lists the 500 largest errors", num="2.1", height=470)
def chart_2_1(f):
    """2.1/2.2 Actual vs predicted with identity line, best fit and R²."""
    df = _require(d.rows(f))
    yt, yp = df["y_true"].to_numpy(), df["y_pred"].to_numpy()
    m = d.metrics(f, models=[f["model"]]).iloc[0]
    lim = _limit(yt, yp)
    t = tokens(f)
    fig = go.Figure(_dots(yt, yp, lim, lim, "actual €%{x:,.0f}<br>predicted €%{y:,.0f}", f))
    # Shapes, as WebGL dots are drawn over ordinary traces.
    fig.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim, name="y = x", showlegend=True,
                  line=dict(color=t["ink"], width=1.5, dash="dash"))
    if len(df) >= 2 and np.ptp(yt) > 0:
        b1, b0 = np.polyfit(yt, yp, 1)
        fig.add_shape(type="line", x0=0, y0=b0, x1=lim, y1=b0 + b1 * lim, name="best fit",
                      showlegend=True, line=dict(color=t["series"][1], width=2.5))
    fig.add_annotation(x=0.02, y=0.97, xref="paper", yref="paper", showarrow=False, align="left",
                       xanchor="left", yanchor="top", font=dict(size=13, color=t["ink"]),
                       bgcolor=t["surface"], borderpad=6,
                       text=f"R² = {m['r2']:.3f}<br>RMSE = €{m['rmse']:,.0f}<br>n = {len(df):,}")
    fig.update_xaxes(range=[0, lim], tickprefix="€", tickformat=",.0f",
                     title=dict(text="Actual", font=dict(size=12)))
    fig.update_yaxes(range=[0, lim], tickprefix="€", tickformat=",.0f",
                     title=dict(text="Predicted", font=dict(size=12)))
    style(fig, f)
    return fig, _worst_cells(df)


@chart("chart-m-2-3", "Residuals against fitted values",
       "Actual − predicted, € per insured year; one dot per cell", num="2.3",
       height=380)
def chart_2_3(f):
    """2.3 Residuals vs fitted."""
    df = _require(d.rows(f))
    yt, yp = df["y_true"].to_numpy(), df["y_pred"].to_numpy()
    resid = yt - yp
    lim, rlim = _limit(yt, yp), _limit(np.abs(resid))
    fig = go.Figure(_dots(yp, resid, lim, rlim, "fitted €%{x:,.0f}<br>residual €%{y:,.0f}", f,
                          symmetric_y=True))
    fig.add_hline(y=0, line=dict(color=tokens(f)["ink"], width=1.5, dash="dash"))
    fig.update_xaxes(range=[0, lim], tickprefix="€", tickformat=",.0f",
                     title=dict(text="Fitted", font=dict(size=12)))
    fig.update_yaxes(range=[-rlim, rlim], tickformat=",.0f",
                     title=dict(text="Residual", font=dict(size=12)))
    style(fig, f)
    return fig, _worst_cells(df)


@chart("chart-m-2-4", "Residual distribution",
       "Cells by residual, € per insured year; clipped at the 99th percentile", num="2.4",
       height=380)
def chart_2_4(f):
    """2.4 Histogram of the residuals."""
    df = _require(d.rows(f))
    resid = (df["y_true"] - df["y_pred"]).to_numpy()
    rlim = float(np.nanpercentile(np.abs(resid), 99)) or 1.0
    clipped = np.clip(resid, -rlim, rlim)
    counts, edges = np.histogram(clipped, bins=60, range=(-rlim, rlim))
    mid = (edges[:-1] + edges[1:]) / 2
    t = tokens(f)
    fig = go.Figure(go.Bar(x=mid, y=counts, marker_color=t["series"][0],
                           hovertemplate="€%{x:,.0f}: %{y:,} cells<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=t["series"][1], dash="dash"))
    note(fig, f, f"median {np.median(resid):+,.0f} € · skewness {pd.Series(resid).skew():+.2f}")
    fig.update_xaxes(tickformat=",.0f")
    fig.update_yaxes(tickformat=",.0f")
    style(fig, f, showlegend=False, bargap=0.06, barcornerradius=2)
    return fig, pd.DataFrame({"Residual from (€)": edges[:-1].round(1),
                              "Residual to (€)": edges[1:].round(1), "Cells": counts})


@chart("chart-m-2-5", "Calibration",
       "Mean actual and predicted in ten groups of equal insured years, by predicted rate",
       num="2.5")
def chart_2_5(f):
    """2.5 Calibration by decile of the predicted rate."""
    df = _require(d.rows(f)).sort_values("y_pred", kind="stable")
    w = df["weight"].to_numpy()
    if w.sum() <= 0:
        raise NoData()
    group = np.minimum((np.cumsum(w) - w / 2) / w.sum() * 10, 9.999).astype(int) + 1
    g = df.assign(group=group, a=df["y_true"] * w, p=df["y_pred"] * w).groupby("group")
    s = g[["a", "p", "weight"]].sum()
    actual, pred = s["a"] / s["weight"], s["p"] / s["weight"]
    t = tokens(f)
    fig = go.Figure([
        _line(s.index, actual, "Actual", t["series"][0], t, "€%{y:,.0f}"),
        _line(s.index, pred, "Predicted", t["series"][1], t, "€%{y:,.0f}"),
    ])
    fig.update_xaxes(dtick=1, title=dict(text="Group, lowest to highest predicted rate",
                                         font=dict(size=12)))
    fig.update_yaxes(tickprefix="€", tickformat=",.0f", rangemode="tozero")
    style(fig, f, hovermode="x unified")
    return fig, pd.DataFrame({"Group": s.index, "Actual": actual.round(1).values,
                              "Predicted": pred.round(1).values,
                              "Mean residual": (actual - pred).round(1).values})


@chart("chart-m-2-6", "Bias by age band",
       "Mean residual as % of the actual rate; positive means under-predicted", num="2.6")
def chart_2_6(f):
    """2.6 Mean signed residual per age band."""
    df = d.metrics({**f, "age_groups": []}, by=["age_group"], models=[f["model"]])
    df = _require(df.dropna(subset=["bias_pct"]) if not df.empty else df)
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=df["age_group"], y=df["bias_pct"],
        marker_color=[t["neg"] if v > 0 else t["pos"] for v in df["bias_pct"]],
        customdata=df[["bias"]],
        hovertemplate="Age %{x}: %{y:+.1f}% (€%{customdata[0]:+,.0f})<extra></extra>",
    ))
    fig.add_hline(y=0, line_color=t["axis"], line_width=1)
    age_axis(fig, d.AGE_GROUPS)
    fig.update_yaxes(ticksuffix="%")
    style(fig, f, showlegend=False)
    out = df[["age_group", "actual", "predicted", "bias", "bias_pct"]].round(2)
    return fig, out.rename(columns={
        "age_group": "Age band", "actual": "Actual", "predicted": "Predicted",
        "bias": "Mean residual (€)", "bias_pct": "Mean residual (%)"})


# Tab 3 — Segmented Performance

def _segments(f: dict, models) -> pd.DataFrame:
    """Metrics by model and segment; the category view spans all categories."""
    dim = f["seg_dim"]
    df = d.metrics(f, by=["model", dim], models=models,
                   targets=d.TARGETS if dim == "target" else None)
    if df.empty:
        raise NoData()
    return df.dropna(subset=[dim, f["seg_metric"]])


@chart("chart-m-3-2", "Error by segment", "Selected model, current filters", num="3.2", height=560,
       needs=("seg_dim", "seg_metric"))
def chart_3_2(f):
    """3.2 Chosen metric per segment for the selected model."""
    dim, metric = f["seg_dim"], f["seg_metric"]
    df = _require(_segments(f, [f["model"]]))
    label, _, lower = d.METRICS[metric]
    # Age bands keep their natural order; other segments are ranked by error.
    full = (df.sort_values(dim) if dim == "age_group"
            else df.sort_values(metric, ascending=lower))
    show = full if dim == "age_group" else full.head(TOP_REGIONS)
    names = [d.segment_label(dim, v) for v in show[dim]]
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=show[metric], y=names, orientation="h", marker_color=t["series"][0],
        text=[d.fmt_metric(metric, v) for v in show[metric]], textposition="outside",
        cliponaxis=False, textfont=dict(color=t["ink2"], size=11),
        hovertemplate="%{y}: %{x:,.3f}<extra></extra>",
    ))
    # Explicit ticks, or Plotly drops every second label when bars are dense.
    fig.update_yaxes(type="category", autorange="reversed", tickmode="array", tickvals=names,
                     ticktext=names)
    fig.update_xaxes(range=[min(0, show[metric].min()) * 1.2, max(show[metric].max(), 0) * 1.2])
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    fig.update_yaxes(tickfont=dict(size=11))
    shown = "" if len(show) == len(full) else f" · best {len(show)} of {len(full)}"
    note(fig, f, f"{label}{shown}")
    out = pd.concat([full[[dim]], _metric_cols(full), full[["n"]]], axis=1)
    out[dim] = [d.segment_label(dim, v) for v in out[dim]]
    return fig, out.rename(columns={dim: d.EXPLORER_DIMS[dim], "n": "Cells"})


@chart("chart-m-3-3", "Best model per segment",
       "Bar length is the winning model's value; gemeenten: the 25 most populous",
       num="3.3", height=560, needs=("seg_dim", "seg_metric"))
def chart_3_3(f):
    """3.3 Winning model per segment."""
    dim, metric = f["seg_dim"], f["seg_metric"]
    df = _require(_segments(f, None))
    best = df.loc[df.groupby(dim)[metric].agg(lambda s: d.best_of(s, metric))].copy()
    best["name"] = [d.segment_label(dim, v) for v in best[dim]]
    if dim == "gementee":
        best = best.sort_values("exposure", ascending=False).head(TOP_REGIONS)
    best = best.sort_values("name")
    t = tokens(f)
    fig = go.Figure()
    for m in [k for k in config.MODEL_KEYS if k in set(best["model"])]:
        sub = best[best["model"] == m]
        fig.add_trace(go.Bar(
            x=sub[metric], y=sub["name"], orientation="h", name=d.MODEL_LABELS[m],
            marker_color=_model_color(m, t),
            # Colours repeat among the linear models, so every bar names its winner.
            text=[f"{d.MODEL_LABELS[m]}  ·  {d.fmt_metric(metric, v)}" for v in sub[metric]],
            textposition="outside", cliponaxis=False, textfont=dict(color=t["ink2"], size=11),
            hovertemplate="%{y}: %{x:,.3f}<extra>" + d.MODEL_LABELS[m] + "</extra>",
        ))
    names = best["name"].tolist()
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=names[::-1],
                     tickmode="array", tickvals=names, ticktext=names)
    fig.update_xaxes(range=[min(0, best[metric].min()) * 1.2,
                            max(best[metric].max(), 0) * 2])
    hbar_style(fig, f, barmode="stack", margin=dict(l=8, r=8, t=32, b=0))
    fig.update_yaxes(tickfont=dict(size=11))
    out = best[["name", "model", metric]].copy()
    out["model"] = out["model"].map(d.MODEL_LABELS)
    out[metric] = out[metric].round(3)
    return fig, out.rename(columns={"name": d.EXPLORER_DIMS[dim], "model": "Best model",
                                    metric: d.METRICS[metric][0]})


@chart("chart-m-3-4", "Distance to the best model",
       "0 is the best model in that segment", num="3.4", height=430,
       needs=("seg_dim", "seg_metric"))
def chart_3_4(f):
    """3.4 Gap of every model to the best one, per segment."""
    dim, metric = f["seg_dim"], f["seg_metric"]
    df = _require(_segments(f, None))
    if dim == "gementee":
        top = df.groupby(dim)["exposure"].max().nlargest(TOP_REGIONS).index
        df = df[df[dim].isin(top)]
    p = df.pivot(index="model", columns=dim, values=metric)
    p = p.reindex([m for m in config.MODEL_KEYS if m in p.index])
    if metric == "r2":
        gap, unit = p.max() - p, "R² points"
    else:
        gap, unit = (p / p.min().where(p.min() > 0) - 1) * 100, "% above the best"
    gap = gap[sorted(gap.columns, key=lambda v: d.segment_label(dim, v))]
    t = tokens(f)
    zmax = float(np.nanpercentile(gap.to_numpy(), 90)) if gap.notna().any().any() else 1
    fig = go.Figure(go.Heatmap(
        z=gap.values, x=[d.segment_label(dim, c) for c in gap.columns], y=_labels(gap.index),
        colorscale=t["sequential"], zmin=0, zmax=zmax or 1, xgap=2, ygap=2,
        colorbar=dict(title=dict(text=unit, font=dict(size=11)), thickness=10, outlinewidth=0,
                      tickfont=dict(size=11, color=t["muted"])),
        hovertemplate="%{y}, %{x}: %{z:.2f} " + unit + "<extra></extra>",
    ))
    fig.update_xaxes(type="category", tickangle=-45)
    fig.update_yaxes(type="category", autorange="reversed")
    style(fig, f)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12, color=t["ink2"]))
    note(fig, f, f"{d.METRICS[metric][0]} · colour clipped at the 90th percentile")
    out = gap.round(3)
    out.columns = [d.segment_label(dim, c) for c in out.columns]
    out.index = _labels(out.index)
    return fig, out.rename_axis("Model").reset_index()


@chart("chart-m-3-5", "Where the model is off",
       "Mean residual as % of the actual rate; red is under-predicted, blue over-predicted",
       num="3.5", height=560)
def chart_3_5(f):
    """3.5 Map of the mean signed residual by gemeente."""
    if GEOJSON is None:
        raise NoData("Map disabled — could not load gemeente_2023.geojson")
    df = d.metrics(f, by=["gementee_code", "gementee"], models=[f["model"]])
    df = _require(df.dropna(subset=["gementee_code", "bias_pct"]) if not df.empty else df)
    t = tokens(f)
    df["name"] = [d.segment_label("gementee", g) for g in df["gementee"]]
    lim = float(df["bias_pct"].abs().quantile(0.95)) or 1.0
    fig = go.Figure(go.Choroplethmap(
        geojson=GEOJSON, locations=df["gementee_code"], featureidkey=GEOJSON_KEY,
        z=df["bias_pct"], colorscale=t["diverging"], zmin=-lim, zmax=lim,
        marker=dict(opacity=0.85, line=dict(width=0.6, color=t["surface"])),
        colorbar=dict(title=dict(text="Residual", font=dict(size=11)), ticksuffix="%",
                      thickness=10, outlinewidth=0, len=0.45, x=0.015, xanchor="left", y=0.97,
                      yanchor="top", bgcolor=t["surface"], xpad=8, ypad=8,
                      tickfont=dict(size=11, color=t["muted"])),
        customdata=df[["name", "actual", "predicted"]],
        hovertemplate="<b>%{customdata[0]}</b><br>%{z:+.1f}%<br>actual €%{customdata[1]:,.0f}"
                      "<br>predicted €%{customdata[2]:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=t["ink2"]),
        map=dict(style=t["map_style"], center=dict(lat=52.15, lon=5.3), zoom=6.0),
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["axis"], font=dict(color=t["ink"])),
    )
    out = df.sort_values("bias_pct", ascending=False)[
        ["name", "actual", "predicted", "bias", "bias_pct"]].round(2)
    return fig, out.rename(columns={
        "name": "Gemeente", "actual": "Actual", "predicted": "Predicted",
        "bias": "Mean residual (€)", "bias_pct": "Mean residual (%)"})


# Tab 4 — Learning Curves (total target)

def plateau(model: str) -> tuple:
    """(message, reached) of the plateau check on the model's CV curve."""
    lc = d.learning_curve(model)
    if lc.empty:
        return None, False
    cv = lc.sort_values("train_size")["cv_rmse"].to_numpy()
    if len(cv) >= 2 and abs(cv[-1] - cv[-2]) / (abs(cv[-2]) + 1e-9) < 0.01:
        return ("CV error has plateaued (<1% change at the last step) — "
                "diminishing returns from more data."), True
    return "Curve still improving — more data may help.", False


@chart("chart-m-5-1", "Learning curve",
       "Weighted RMSE by number of training rows; total cost rate", num="5.1", height=440)
def chart_5_1(f):
    """5.1 Train and CV error by training size (base learners' CV for the stack)."""
    t = tokens(f)
    fig, out = go.Figure(), None
    if f["model"] == d.STACK_KEY:
        # The meta-model has no curve of its own: overlay its base learners'.
        for k in [m for m in config.MODEL_KEYS if m in config.STACK_BASE_LEARNERS]:
            lc = d.learning_curve(k)
            if lc.empty:
                continue
            fig.add_trace(_line(lc["train_size"], lc["cv_rmse"], d.MODEL_LABELS[k],
                                _model_color(k, t), t, "€%{y:,.0f}"))
            part = lc[["train_size", "cv_rmse"]].round(1).rename(
                columns={"train_size": "Training rows", "cv_rmse": d.MODEL_LABELS[k]})
            out = part if out is None else out.merge(part, on="Training rows", how="outer")
        if out is None:
            raise NoData("No learning-curve artifacts found.")
        note(fig, f, "CV RMSE of the base learners")
    else:
        lc = d.learning_curve(f["model"])
        if lc.empty:
            raise NoData("No learning-curve artifact for this model.")
        fig.add_trace(_line(lc["train_size"], lc["train_rmse"], "Train RMSE", t["series"][0], t,
                            "€%{y:,.0f}"))
        fig.add_trace(_line(lc["train_size"], lc["cv_rmse"], "CV RMSE", t["series"][1], t,
                            "€%{y:,.0f}"))
        out = lc[["train_size", "train_rmse", "cv_rmse"]].round(1).rename(columns={
            "train_size": "Training rows", "train_rmse": "Train RMSE (€)",
            "cv_rmse": "CV RMSE (€)"})
    fig.update_xaxes(tickformat=",.0f")
    fig.update_yaxes(tickprefix="€", tickformat=",.0f")
    style(fig, f, hovermode="x unified")
    return fig, out


@chart("chart-m-5-3", "Generalisation gap",
       "Train and CV RMSE on all training rows; total cost rate", num="5.3", height=400)
def chart_5_3(f):
    """5.3 Train vs CV error of every model at the full training size."""
    rows = []
    for m in config.MODEL_KEYS:
        lc = d.learning_curve(m)
        if not lc.empty:
            last = lc.sort_values("train_size").iloc[-1]
            rows.append({"model": m, "train": last["train_rmse"], "cv": last["cv_rmse"]})
    if not rows:
        raise NoData("No learning-curve artifacts found.")
    df = pd.DataFrame(rows).sort_values("cv", ascending=False)
    names = _labels(df["model"])
    t = tokens(f)
    fig = go.Figure()
    for r, name in zip(df.itertuples(), names):
        fig.add_shape(type="line", x0=r.train, x1=r.cv, y0=name, y1=name, layer="below",
                      line=dict(color=t["axis"], width=3))
    for col, label, color in (("train", "Train", t["series"][0]), ("cv", "CV", t["series"][1])):
        fig.add_trace(go.Scatter(
            x=df[col], y=names, mode="markers", name=label,
            marker=dict(size=11, color=color, line=dict(width=2, color=t["surface"])),
            hovertemplate="%{y}: €%{x:,.0f}<extra>" + label + "</extra>"))
    fig.update_xaxes(tickprefix="€", tickformat=",.0f", rangemode="tozero")
    style(fig, f)
    fig.update_yaxes(type="category", tickfont=dict(size=12, color=t["ink2"]),
                     ticklabelstandoff=8)
    out = pd.DataFrame({"Model": names, "Train RMSE (€)": df["train"].round(1).values,
                        "CV RMSE (€)": df["cv"].round(1).values,
                        "Gap (€)": (df["cv"] - df["train"]).round(1).values})
    return fig, out.iloc[::-1]


# Tab 5 — SHAP (pre-computed matrices only)

def _shap(f: dict, filtered: bool) -> pd.DataFrame:
    """SHAP matrix of the active model, sliced by the filters if *filtered*."""
    model = d.shap_model(f)
    if model is None:
        raise NoData("No SHAP artifacts found. Run `uv run python -m modeling.shap_compute`.")
    df = d.shap_matrix(model)
    df = d.filter_shap(df, f) if filtered else df
    if df.empty:
        raise NoData("No instances for the current filters.")
    return df


def _importance_table(df: pd.DataFrame) -> pd.DataFrame:
    s = d.mean_abs_shap(df)
    return pd.DataFrame({"Feature": [d.SHAP_LABELS[k] for k in s.index],
                         "mean(|SHAP|) (€)": s.round(2).values})


def _beeswarm(df: pd.DataFrame, f: dict) -> go.Figure:
    """One jittered strip per feature, coloured by the feature's value.

    Ordered by population-weighted mean(|SHAP|), subsampled for display, and
    normalised per feature so one colour scale reads low to high across all.
    """
    order = d.mean_abs_shap(df).index.tolist()
    n = len(order)
    # Sampling also shuffles the draw order within each strip.
    df = df.sample(min(len(df), BEESWARM_POINTS), random_state=config.RANDOM_STATE)
    rng = np.random.RandomState(config.RANDOM_STATE)
    xs, ys, colors = [], [], []
    for i, k in enumerate(order):
        s = df[f"shap_{k}"].to_numpy(dtype=float)
        v = df[f"val_{k}"].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(v, 1), np.nanpercentile(v, 99)
        colors.append(np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo
                      else np.full_like(v, 0.5, dtype=float))
        xs.append(s)
        # Most important feature at the top.
        ys.append(n - 1 - i + rng.uniform(-0.33, 0.33, size=len(s)))
    t = tokens(f)
    fig = go.Figure(go.Scattergl(
        x=np.concatenate(xs), y=np.concatenate(ys), mode="markers",
        marker=dict(size=3, color=np.concatenate(colors), colorscale=t["feature"],
                    opacity=0.55, cmin=0, cmax=1,
                    colorbar=dict(title=dict(text="Feature<br>value", font=dict(size=11)),
                                  tickvals=[0, 1], ticktext=["low", "high"], thickness=10,
                                  outlinewidth=0, tickfont=dict(size=11, color=t["muted"]))),
        hovertemplate="SHAP %{x:+,.0f} €<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=t["muted"], dash="dot"))
    fig.update_xaxes(tickformat=",.0f",
                     title=dict(text="Contribution to the predicted cost rate (€)",
                                font=dict(size=12)))
    style(fig, f, showlegend=False)
    fig.update_yaxes(tickmode="array", tickvals=[n - 1 - i for i in range(n)],
                     ticktext=[d.SHAP_LABELS[k] for k in order], range=[-0.6, n - 0.4],
                     showgrid=False, tickfont=dict(size=12, color=t["ink2"]))
    note(fig, f, d.MODEL_LABELS[d.shap_model(f)])
    return fig


@chart("chart-m-6-1", "SHAP summary (beeswarm)", "Full held-out sample; one dot per instance",
       num="6.1", height=460)
def chart_6_1(f):
    """6.1 Beeswarm over the full sample."""
    df = _shap(f, filtered=False)
    return _beeswarm(df, f), _importance_table(df)


@chart("chart-m-6-2", "Relative feature importance",
       "Population-weighted mean(|SHAP|), € per insured year", num="6.2", height=460)
def chart_6_2(f):
    """6.2 Mean absolute SHAP per feature."""
    df = _shap(f, filtered=False)
    s = d.mean_abs_shap(df).iloc[::-1]  # most important ends up on top
    t = tokens(f)
    fig = go.Figure(go.Bar(
        x=s.values, y=[d.SHAP_LABELS[k] for k in s.index], orientation="h",
        marker_color=t["series"][0], text=[fmt_eur(v) for v in s.values],
        textposition="outside", cliponaxis=False, textfont=dict(color=t["ink2"], size=12),
        hovertemplate="%{y}: €%{x:,.1f}<extra></extra>"))
    fig.update_xaxes(range=[0, s.max() * 1.25])
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    return fig, _importance_table(df)


@chart("chart-m-6-3", "Feature importance across models",
       "Mean(|SHAP|) per model, full sample; not filtered, so model classes stay comparable",
       num="6.3", height=460)
def chart_6_3(f):
    """6.3 Mean absolute SHAP per feature, one bar per model."""
    models = d.shap_models()
    if not models:
        raise NoData("No SHAP artifacts found.")
    per = pd.DataFrame({m: d.mean_abs_shap(d.shap_matrix(m)) for m in models})
    order = per.mean(axis=1).sort_values().index  # smallest first, so at the bottom
    t = tokens(f)
    fig = go.Figure()
    for m in models:
        fig.add_trace(go.Bar(
            y=[d.SHAP_LABELS[k] for k in order], x=per.loc[order, m], orientation="h",
            name=d.MODEL_LABELS[m], marker_color=_model_color(m, t),
            hovertemplate="%{y}: €%{x:,.1f}<extra>" + d.MODEL_LABELS[m] + "</extra>"))
    fig.update_xaxes(tickprefix="€", tickformat=",.0f")
    style(fig, f, barmode="group", bargap=0.25, bargroupgap=0.08, barcornerradius=3)
    fig.update_yaxes(type="category", showgrid=False, ticklabelstandoff=8,
                     tickfont=dict(size=12, color=t["ink2"]))
    out = per.loc[order[::-1]].round(2)
    out.columns = _labels(out.columns)
    out.index = [d.SHAP_LABELS[k] for k in out.index]
    return fig, out.rename_axis("Feature").reset_index()


def _plot_values(df: pd.DataFrame, feature: str):
    """``(values, ticks)`` for plotting *feature* on an axis.

    Low-cardinality categoricals get a label-ordered code from the raw
    companion column, so the axis reads young to old however the model encoded
    the category; ticks maps those codes to labels. Everything else is the
    stored model-input value, without ticks.
    """
    if feature in config.LOW_CARD_FEATURES and feature in df.columns:
        cats = sorted(df[feature].astype(str).unique())
        code = {c: i for i, c in enumerate(cats)}
        return (df[feature].astype(str).map(code).to_numpy(dtype=float),
                (list(range(len(cats))), [d.segment_label(feature, c) for c in cats]))
    return df[f"val_{feature}"].to_numpy(dtype=float), None


def dependence_features(f: dict) -> tuple:
    """Features of chart 6.4: the picked ones, else the two most important."""
    model = d.shap_model(f)
    if model is None:
        return None, "none"
    ranked = d.mean_abs_shap(d.shap_matrix(model)).index
    return f.get("dep_feature") or ranked[0], f.get("dep_color") or ranked[1]


@chart("chart-m-6-4", "SHAP dependence", "Contribution of one feature, € per insured year",
       num="6.4", height=440, needs=("dep_feature", "dep_color"))
def chart_6_4(f):
    """6.4 SHAP value of one feature against its value."""
    df = _shap(f, filtered=True)
    feature, color = dependence_features(f)
    # Sampling also shuffles the draw order, so no band or gender is drawn last.
    df = df.sample(min(len(df), DEPENDENCE_POINTS), random_state=config.RANDOM_STATE)
    x, ticks = _plot_values(df, feature)
    y = df[f"shap_{feature}"].to_numpy(dtype=float)
    hover = None
    if ticks is not None:
        hover = [d.segment_label(feature, v) for v in df[feature]]
    elif feature == "year":
        years = sorted({int(v) for v in x})
        ticks = (years, [str(v) for v in years])
        hover = [str(int(v)) for v in x]
    # Discrete x: spread the points within each category, otherwise thousands
    # of them share one pixel column and hide each other.
    discrete = ticks is not None
    table = pd.DataFrame({d.SHAP_LABELS[feature]: hover or x.round(2), "SHAP (€)": y.round(1)})
    if discrete:
        rng = np.random.RandomState(config.RANDOM_STATE)
        x = x + rng.uniform(-0.3, 0.3, size=len(x))
    t = tokens(f)
    marker = dict(size=4 if discrete else 5, opacity=0.55, color=t["series"][0])
    if color != "none":
        values, color_ticks = _plot_values(df, color)
        marker.update(color=values, colorscale=t["feature"],
                      colorbar=dict(title=dict(text=d.SHAP_LABELS[color], font=dict(size=11)),
                                    thickness=10, outlinewidth=0,
                                    tickfont=dict(size=11, color=t["muted"])))
        if color_ticks is not None:  # label the colourbar (e.g. Female / Male)
            marker["colorbar"].update(tickvals=color_ticks[0], ticktext=color_ticks[1])
    label = d.SHAP_LABELS[feature]
    fig = go.Figure(go.Scattergl(
        x=x, y=y, mode="markers", marker=marker, customdata=hover,
        hovertemplate=f"{label}: " + ("%{customdata}" if discrete else "%{x:,.0f}")
                      + "<br>SHAP %{y:+,.0f} €<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=t["muted"], dash="dot"))
    fig.update_xaxes(title=dict(text=label if discrete else f"{label} (model-input value)",
                                font=dict(size=12)))
    fig.update_yaxes(tickformat=",.0f")
    note(fig, f, d.MODEL_LABELS[d.shap_model(f)])
    style(fig, f, showlegend=False)
    if discrete:  # band, gender or year labels instead of codes
        fig.update_xaxes(tickmode="array", tickvals=ticks[0], ticktext=ticks[1],
                         tickangle=-45 if len(ticks[0]) > 8 else 0)
    if hover is not None:
        table = table.groupby(d.SHAP_LABELS[feature])["SHAP (€)"].describe().round(1)
        table = table[["count", "mean", "min", "50%", "max"]].rename(
            columns={"count": "Instances", "50%": "median"}).reset_index()
    return fig, table


@chart("chart-m-6-5", "Segment-filtered beeswarm", "Only instances within the active filters",
       num="6.5", height=440)
def chart_6_5(f):
    """6.5 Beeswarm over the filtered instances."""
    df = _shap(f, filtered=True)
    return _beeswarm(df, f), _importance_table(df)


@chart("chart-m-6-6", "What drives the prediction at each age",
       "Population-weighted mean SHAP per age band; red raises the prediction, blue lowers it",
       num="6.6", height=400)
def chart_6_6(f):
    """6.6 Mean signed SHAP value by feature and age band."""
    df = _shap({**f, "age_groups": []}, filtered=True)
    order = d.mean_abs_shap(df).index.tolist()
    w = df["weight"].to_numpy(dtype=float)
    g = df["age_group"].astype(str)
    total = pd.Series(w).groupby(g.to_numpy()).sum()
    z = pd.DataFrame({k: pd.Series(df[f"shap_{k}"].to_numpy(dtype=float) * w)
                      .groupby(g.to_numpy()).sum() / total for k in order}).T
    t = tokens(f)
    # The age effect dwarfs the rest, so the scale is clipped to show both.
    lim = float(np.nanpercentile(np.abs(z.to_numpy()), 90)) or 1.0
    fig = go.Figure(go.Heatmap(
        z=z.values, x=list(z.columns), y=[d.SHAP_LABELS[k] for k in z.index],
        colorscale=t["diverging"], zmin=-lim, zmax=lim, xgap=2, ygap=2,
        colorbar=dict(title=dict(text="mean SHAP (€)", font=dict(size=11)), tickformat=",.0f",
                      thickness=10, outlinewidth=0, tickfont=dict(size=11, color=t["muted"])),
        hovertemplate="%{y}, age %{x}: €%{z:+,.0f}<extra></extra>"))
    age_axis(fig, sorted(z.columns))
    fig.update_yaxes(type="category", autorange="reversed")
    style(fig, f)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12, color=t["ink2"]))
    note(fig, f, f"{d.MODEL_LABELS[d.shap_model(f)]} · colour clipped at ±{fmt_eur(lim)}")
    out = z.round(1)
    out.index = [d.SHAP_LABELS[k] for k in out.index]
    return fig, out.rename_axis("Feature").reset_index()


# Model card — the selected model against a benchmark

@chart("chart-m-7-1", "RMSE against the benchmark by category",
       "% difference, ten largest; blue is better than the benchmark", num="7.1", height=400,
       needs=("bench",))
def chart_7_1(f):
    """7.1 RMSE difference from the benchmark per cost category."""
    if f["bench"] == f["model"]:
        raise NoData("Pick a benchmark other than the selected model.")
    df = _require(d.metrics(f, by=["model", "target"], models=[f["model"], f["bench"]],
                            targets=d.TARGETS))
    p = df.pivot(index="target", columns="model", values="rmse")
    if f["model"] not in p or f["bench"] not in p:
        raise NoData()
    diff = ((p[f["model"]] / p[f["bench"]].where(p[f["bench"]] > 0) - 1) * 100).dropna()
    diff = diff.sort_values(ascending=False)
    if diff.empty:
        raise NoData()
    show = diff.loc[diff.abs().nlargest(10).index].sort_values(ascending=False)
    fig = _signed_bars(show, [d.TARGET_LABELS[k] for k in show.index], f,
                       [f"{v:+.1f}%" for v in show], "%{y}: %{x:+.2f}%<extra></extra>")
    hbar_style(fig, f, margin=dict(l=8, r=8, t=32, b=0))
    note(fig, f, f"vs {d.MODEL_LABELS[f['bench']]}")
    out = p.loc[diff.index, [f["model"], f["bench"]]].round(2)
    out.columns = _labels(out.columns)
    out.insert(0, "Cost category", [d.TARGET_LABELS[k] for k in out.index])
    out["Difference (%)"] = diff.round(2)
    return fig, out


@chart("chart-m-7-2", "RMSE by age band", "€ per insured year, selected cost category", num="7.2",
       height=400, needs=("bench",))
def chart_7_2(f):
    """7.2 RMSE per age band for the selected model and the benchmark."""
    models = [f["bench"], f["model"]] if f["bench"] != f["model"] else [f["model"]]
    df = _require(d.metrics({**f, "age_groups": []}, by=["model", "age_group"], models=models))
    t = tokens(f)
    fig = go.Figure()
    for m in models:
        sub = df[df["model"] == m]
        fig.add_trace(_line(sub["age_group"], sub["rmse"], d.MODEL_LABELS[m],
                            t["series"][0] if m == f["model"] else t["neutral"], t,
                            "€%{y:,.0f}"))
    age_axis(fig, d.AGE_GROUPS)
    fig.update_yaxes(tickprefix="€", tickformat=",.0f", rangemode="tozero")
    style(fig, f, hovermode="x unified")
    out = df.pivot(index="age_group", columns="model", values="rmse")[models].round(1)
    out.columns = _labels(out.columns)
    return fig, out.rename_axis("Age band").reset_index()
