from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

FORECAST, ACTUAL, NOW, TEXT = "#e07b39", "#4a90d9", "#9aa0a8", "#dfe3ea"


def field_chart(view: pd.DataFrame, *, show_actual: bool) -> go.Figure:
    """Forecast finish of every car: likely range, best guess, and the result if wanted.

    Needs driver_id, position, low, likely and high, plus actual and finished when
    `show_actual` is set.
    """
    view = view.sort_values("position")
    cars = view.driver_id.astype(str)
    figure = go.Figure()
    figure.add_bar(
        x=view.high - view.low + 1,
        base=view.low - 0.5,
        y=cars,
        orientation="h",
        width=0.4,
        name="Likely range (80%)",
        marker={"color": FORECAST, "opacity": 0.32, "cornerradius": 4},
        customdata=view[["low", "high"]],
        hovertemplate="%{y}: between P%{customdata[0]} and P%{customdata[1]}<extra></extra>",
    )
    figure.add_scatter(
        x=view.position,
        y=cars,
        mode="markers",
        name="Place now",
        marker={"symbol": "line-ns-open", "size": 13, "color": NOW, "line": {"width": 2}},
        hovertemplate="%{y}: P%{x} now<extra></extra>",
    )
    figure.add_scatter(
        x=view.likely,
        y=cars,
        mode="markers",
        name="Forecast finish",
        marker={"size": 11, "color": FORECAST, "line": {"width": 2, "color": "#101622"}},
        hovertemplate="%{y}: forecast P%{x}<extra></extra>",
    )
    if show_actual:
        done = view[view.finished]
        figure.add_scatter(
            x=done.actual,
            y=done.driver_id.astype(str),
            mode="markers",
            name="Actual finish",
            marker={
                "symbol": "diamond",
                "size": 11,
                "color": ACTUAL,
                "line": {"width": 2, "color": "#101622"},
            },
            hovertemplate="%{y}: finished P%{x}<extra></extra>",
        )
    figure.update_layout(
        height=90 + 27 * len(view),
        margin={"l": 0, "r": 8, "t": 34, "b": 30},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT, "size": 14},
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0},
        xaxis={
            "title": "Finishing place",
            "range": [0.4, len(view) + 0.6],
            "tickvals": [1, *range(5, len(view) + 1, 5)],
            "gridcolor": "rgba(255,255,255,.08)",
            "zeroline": False,
            "fixedrange": True,
        },
        yaxis={
            "categoryorder": "array",
            "categoryarray": list(cars)[::-1],
            "fixedrange": True,
        },
    )
    return figure
