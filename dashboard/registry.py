"""Registry of a dashboard's charts.

A builder takes the filter state and returns ``(figure, table)``; the table is
what the card's expanded view lists and exports. Registering it is enough for
`dashboard.shell` to create the card and its callback.
"""

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from dashboard.theme import empty_fig


@dataclass
class Chart:
    """A registered chart: its builder plus what its card displays."""

    build: Callable
    title: str
    subtitle: str
    num: str = ""
    height: int = 340
    needs: tuple = ()


class NoData(Exception):
    """Raised by a builder when the filters leave nothing to draw."""


class Registry(dict):
    """Charts by id."""

    def chart(self, chart_id: str, title: str, subtitle: str, **spec):
        """Register the decorated builder under *chart_id*."""
        def wrap(fn):
            self[chart_id] = Chart(fn, title, subtitle, **spec)
            return fn
        return wrap

    def render(self, chart_id: str, f: dict) -> tuple:
        """Figure and table of *chart_id*; an explanatory blank when there is no data."""
        try:
            return self[chart_id].build(f)
        except NoData as exc:
            return empty_fig(str(exc) or "No data for the current filters", f), pd.DataFrame()
