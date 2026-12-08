"""Colours, number formats and Plotly styling shared by every chart.

Both categorical palettes pass the adjacent-pair colour-vision checks on their
own surface; the first three slots also pass all-pairs. Keep the slot order.
"""

import base64

import plotly.graph_objects as go

FONT = "Inter, -apple-system, 'Segoe UI', sans-serif"

THEMES = {
    "light": {
        "bg": "#f5f7fa", "surface": "#ffffff", "ink": "#0f1729", "ink2": "#475467",
        "muted": "#6b778a", "grid": "#e9edf2", "axis": "#c9d1db", "neutral": "#b9c2ce",
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                   "#e87ba4", "#008300", "#6250d6", "#e34948"],
        "projected": "#86b6ef", "wash": "rgba(42,120,214,0.10)", "wash2": "rgba(42,120,214,0.04)",
        "pos": "#2a78d6", "neg": "#e34948", "pos_proj": "#86b6ef", "neg_proj": "#f0a09f",
        "sequential": ["#cde2fb", "#9ec5f4", "#5598e7", "#256abf", "#0d366b"],
        "diverging": ["#1c5cab", "#86b6ef", "#e8e8e6", "#f0a09f", "#c23a39"],
        # Density of dots: starts dark enough for a lone dot to show.
        "density": ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
        # Low to high feature value of a dot: no pale midpoint, or the dots vanish.
        "feature": ["#2a78d6", "#8d55a8", "#e34948"],
        "map_style": "carto-positron",
    },
    "dark": {
        "bg": "#0d1117", "surface": "#161b24", "ink": "#eef1f6", "ink2": "#b6c0ce",
        "muted": "#8b96a7", "grid": "#242b37", "axis": "#3a4352", "neutral": "#566173",
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500",
                   "#d55181", "#0ca30c", "#9085e9", "#e66767"],
        "projected": "#86b6ef", "wash": "rgba(57,135,229,0.16)", "wash2": "rgba(57,135,229,0.06)",
        "pos": "#3987e5", "neg": "#e66767", "pos_proj": "#1c5cab", "neg_proj": "#8a4245",
        "sequential": ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"],
        "diverging": ["#86b6ef", "#2a68b8", "#3a3f48", "#a8494c", "#f0a09f"],
        "density": ["#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"],
        "feature": ["#3987e5", "#a06cc0", "#e66767"],
        "map_style": "carto-darkmatter",
    },
}


def tokens(f: dict) -> dict:
    """Colour tokens of the theme carried in the filter state."""
    return THEMES.get(f.get("theme") or "light", THEMES["light"])


# Number formats

def fmt_eur(n: float) -> str:
    """Format a euro amount; compact from a million, in full below."""
    n = float(n or 0)
    if abs(n) >= 1e9:
        return f"€{n/1e9:,.1f}B"
    if abs(n) >= 1e6:
        return f"€{n/1e6:,.1f}M"
    return f"€{n:,.0f}" if abs(n) >= 10 else f"€{n:,.2f}"


def fmt_num(n: float) -> str:
    """Format a count; compact from ten thousand, in full below."""
    n = float(n or 0)
    if abs(n) >= 1e6:
        return f"{n/1e6:,.2f}M"
    if abs(n) >= 1e4:
        return f"{n/1e3:,.1f}K"
    return f"{n:,.0f}"


def eur_scale(peak: float) -> tuple:
    """Divisor and axis suffix for a euro axis reaching *peak*."""
    if peak >= 1e9:
        return 1e9, "B"
    if peak >= 1e6:
        return 1e6, "M"
    if peak >= 1e4:
        return 1e3, "K"
    return 1.0, ""


# Figure styling

def style(fig: go.Figure, f: dict, **overrides) -> go.Figure:
    """Apply the shared layout (with *overrides*) and axis styling."""
    t = tokens(f)
    layout = dict(
        template="none", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=16, t=30, b=8),
        font=dict(family=FONT, size=12, color=t["ink2"]),
        colorway=t["series"],
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["axis"],
                        font=dict(family=FONT, size=12, color=t["ink"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text="",
                    font=dict(size=12, color=t["ink2"])),
        bargap=0.28, barcornerradius=4,
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=t["muted"], activecolor=t["ink"]),
    )
    fig.update_layout(**{**layout, **overrides})
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=t["axis"], automargin=True,
                     ticks="", tickfont=dict(size=11, color=t["muted"]))
    fig.update_yaxes(showgrid=True, gridcolor=t["grid"], gridwidth=1, zeroline=False,
                     showline=False, automargin=True, ticks="",
                     tickfont=dict(size=11, color=t["muted"]))
    return fig


def hbar_style(fig: go.Figure, f: dict, **overrides) -> go.Figure:
    """`style` for horizontal bars: no gridlines, readable category names."""
    style(fig, f, **overrides)
    fig.update_yaxes(showgrid=False, ticklabelstandoff=8,
                     tickfont=dict(size=12, color=tokens(f)["ink2"]))
    fig.update_xaxes(showticklabels=False, showline=False)
    return fig


def note(fig: go.Figure, f: dict, text: str) -> go.Figure:
    """Small muted note in the top right corner, above the plot."""
    fig.add_annotation(text=text, xref="paper", yref="paper", x=1, y=1.03,
                       xanchor="right", yanchor="bottom", showarrow=False,
                       font=dict(size=11, color=tokens(f)["muted"]))
    return fig


def age_axis(fig: go.Figure, ages: list) -> go.Figure:
    """Categorical age-band axis, or bands like '00-04' get parsed as dates."""
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=ages,
                     tickangle=-45)
    return fig


def empty_fig(message: str, f: dict) -> go.Figure:
    """Blank figure carrying a centred *message*."""
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=13, color=tokens(f)["muted"]))
    style(fig, f)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def sparkline(values: list, f: dict, n_actual: int) -> str:
    """Data-URI SVG sparkline; points past *n_actual* are drawn dashed."""
    t = tokens(f)
    w, h, pad = 132, 34, 4
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1
    step = (w - 2 * pad) / max(len(values) - 1, 1)
    pts = [(pad + i * step, h - pad - (v - lo) / span * (h - 2 * pad))
           for i, v in enumerate(values)]

    def path(points):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)

    parts = []
    solid, dashed = pts[:n_actual], pts[max(n_actual - 1, 0):]
    if len(solid) > 1:
        parts.append(f'<polyline points="{path(solid)}" fill="none" stroke="{t["series"][0]}" '
                     f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    if len(dashed) > 1 and n_actual < len(pts):
        parts.append(f'<polyline points="{path(dashed)}" fill="none" stroke="{t["projected"]}" '
                     f'stroke-width="2" stroke-dasharray="3 3"/>')
    x, y = pts[n_actual - 1] if n_actual else pts[-1]
    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{t["series"][0]}" '
                 f'stroke="{t["surface"]}" stroke-width="1.5"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
           f'width="{w}" height="{h}">{"".join(parts)}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
