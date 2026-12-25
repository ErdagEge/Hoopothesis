"""Chart builders. They take finished numbers and never compute statistics."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


@dataclass(frozen=True)
class Ink:
    """Colors for one theme. Both sets were checked for color-blind separation."""

    surface: str
    text: str
    muted: str
    grid: str
    axis: str
    blue: str
    orange: str
    red: str


LIGHT = Ink("#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230", "#ec4647")
DARK = Ink("#191919", "#efefef", "#9c9c9c", "#303030", "#474747", "#338ced", "#e76624", "#eb6263")

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def ink() -> Ink:
    return DARK if st.context.theme.type == "dark" else LIGHT


def _figure(height: int, x_title: str = "", y_title: str = "") -> go.Figure:
    c = ink()
    axis = {
        "gridcolor": c.grid,
        "linecolor": c.axis,
        "zeroline": False,
        "tickfont": {"color": c.muted, "size": 12},
        "title": {"font": {"color": c.muted, "size": 12}},
    }
    figure = go.Figure()
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 24, "t": 24, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "color": c.text, "size": 13},
        hoverlabel={"bgcolor": c.surface, "bordercolor": c.axis, "font": {"color": c.text}},
        showlegend=False,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
    )
    figure.update_xaxes(**axis, title_text=x_title, automargin=True)
    figure.update_yaxes(**axis, title_text=y_title, automargin=True, showline=False)
    return figure


def _zero_line(figure: go.Figure, *, vertical: bool = False) -> None:
    update = figure.update_xaxes if vertical else figure.update_yaxes
    update(zeroline=True, zerolinecolor=ink().muted, zerolinewidth=1)


def show(figure: go.Figure) -> None:
    st.plotly_chart(figure, theme=None, config={"displayModeBar": False})


def ranked_bars(labels: pd.Series, values: pd.Series, x_title: str) -> go.Figure:
    """Horizontal bars around zero: blue above, red below, with the value at the tip."""
    c = ink()
    figure = _figure(30 * len(labels) + 60, x_title)
    figure.add_bar(
        y=labels,
        x=values,
        orientation="h",
        width=0.62,
        marker={
            "color": [c.blue if v >= 0 else c.red for v in values],
            "cornerradius": 4,
        },
        text=[f"{v:+.1f}" for v in values],
        textposition="outside",
        textfont={"color": c.text},
        cliponaxis=False,
        hovertemplate="<b>%{x:+.1f}</b> %{y}<extra></extra>",
    )
    # Leave room for the value labels beyond the longest bar.
    reach = 1.4 * values.abs().max()
    figure.update_xaxes(range=[-reach, reach])
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": c.text})
    _zero_line(figure, vertical=True)
    return figure


def label_positions(x: pd.Series, y: pd.Series, width: float, height: float) -> list[str]:
    """Choose a side for each point's label so that labels avoid points and each other.

    `y` must increase upwards on screen. `width` and `height` are the label size in data
    units. Tries each side in turn and falls back to "top center" when all are taken.
    """
    sides = {
        "top center": (0, 1.1),
        "bottom center": (0, -1.1),
        "middle right": (0.8, 0),
        "middle left": (-0.8, 0),
    }
    points = list(zip(x, y, strict=True))
    taken: list[tuple[float, float]] = []
    chosen = []
    for px, py in points:
        others = [point for point in points if point != (px, py)]

        def is_free(side: str, px=px, py=py, others=others) -> bool:
            cx, cy = px + sides[side][0] * width, py + sides[side][1] * height
            clear_of_points = all(
                abs(cx - ox) > 0.7 * width or abs(cy - oy) > 0.9 * height for ox, oy in others
            )
            return clear_of_points and all(
                abs(cx - ox) > width or abs(cy - oy) > height for ox, oy in taken
            )

        side = next((side for side in sides if is_free(side)), "top center")
        taken.append((px + sides[side][0] * width, py + sides[side][1] * height))
        chosen.append(side)
    return chosen


def offense_defense(table: pd.DataFrame) -> go.Figure:
    """Each team's offense against its defense. Better defenses are higher up."""
    c = ink()
    figure = _figure(
        510, "Points scored per 100 possessions", "Points allowed per 100 possessions (reversed)"
    )
    offense, defense = table["off_rating"], table["def_rating"]
    x_pad, y_pad = 0.1 * (offense.max() - offense.min()), 0.1 * (defense.max() - defense.min())
    x_range = [offense.min() - x_pad, offense.max() + x_pad]
    y_range = [defense.max() + y_pad, defense.min() - y_pad]  # reversed

    # Average lines are named outside the plot, where no team label can cover them.
    line = {"color": c.muted, "width": 1.5, "dash": "6px,4px"}
    note = {"showarrow": False, "font": {"color": c.muted, "size": 11}}
    figure.add_vline(offense.mean(), line=line, layer="below")
    figure.add_annotation(
        x=offense.mean(),
        y=1,
        yref="paper",
        yanchor="bottom",
        text=f"Avg {offense.mean():.1f}",
        **note,
    )
    figure.add_hline(defense.mean(), line=line, layer="below")
    figure.add_annotation(
        y=defense.mean(),
        x=1,
        xref="paper",
        xanchor="left",
        text=f"Avg {defense.mean():.1f}",
        **note,
    )
    # A label is about 32 by 15 pixels in a plot of about 440 by 420. Defense is negated
    # because its axis is reversed, so "up" on screen means a lower value.
    positions = label_positions(
        offense,
        -defense,
        32 / 440 * (x_range[1] - x_range[0]),
        15 / 420 * (y_range[0] - y_range[1]),
    )
    figure.add_scatter(
        x=table["off_rating"],
        y=table["def_rating"],
        mode="markers+text",
        text=table["abbreviation"],
        textposition=positions,
        textfont={"color": c.text, "size": 12},
        marker={"color": c.blue, "size": 11, "line": {"color": c.surface, "width": 2}},
        customdata=table[["name", "net_rating"]],
        hovertemplate=(
            "<b>%{customdata[1]:+.1f}</b> net rating<br>%{customdata[0]}"
            "<br>%{x:.1f} scored, %{y:.1f} allowed<extra></extra>"
        ),
    )
    figure.update_layout(hoverdistance=30, margin_r=64)
    figure.update_xaxes(range=x_range)
    figure.update_yaxes(range=y_range)
    return figure


def season_line(
    table: pd.DataFrame,
    value: str,
    unit: str,
    *,
    number: str = ".1f",
    zero_line: bool = False,
    names: pd.Series | None = None,
) -> go.Figure:
    """One measure by season, with the latest value labelled."""
    c = ink()
    figure = _figure(300, y_title=unit)
    figure.add_scatter(
        x=table["season"],
        y=table[value],
        mode="lines+markers",
        line={"color": c.blue, "width": 2},
        marker={"size": 8, "line": {"color": c.surface, "width": 2}},
        customdata=names if names is not None else table["season"],
        hovertemplate=f"<b>%{{y:{number}}}</b> %{{customdata}}<extra></extra>",
    )
    last = table.iloc[-1]
    falling = len(table) > 1 and last[value] < table[value].iloc[-2]
    figure.add_annotation(
        x=last["season"],
        y=last[value],
        text=format(last[value], number),
        showarrow=False,
        yshift=-16 if falling else 16,  # clear of the line on either side
        font={"color": c.text},
    )
    if zero_line:
        _zero_line(figure)
    _season_axis(figure, table["season"])
    return figure


def season_intervals(table: pd.DataFrame, value: str, unit: str) -> go.Figure:
    """One estimate per season with its 95% confidence interval."""
    c = ink()
    figure = _figure(340, y_title=unit)
    figure.add_scatter(
        x=table["season"],
        y=table[value],
        mode="markers",
        marker={"color": c.blue, "size": 10},
        error_y={
            "array": table["high"] - table[value],
            "arrayminus": table[value] - table["low"],
            "color": c.blue,
            "thickness": 2,
            "width": 0,
        },
        customdata=table[["low", "high", "games", "home_win_rate"]],
        hovertemplate=(
            "<b>%{y:+.1f} points</b> %{x}<br>95% interval %{customdata[0]:+.1f} to "
            "%{customdata[1]:+.1f}<br>%{customdata[3]:.0%} home wins in "
            "%{customdata[2]} games<extra></extra>"
        ),
    )
    _zero_line(figure)
    _season_axis(figure, table["season"])
    return figure


def effects(
    table: pd.DataFrame, x_title: str, *, number: str = "+.1f", unit: str = " points"
) -> go.Figure:
    """A few named estimates with their 95% confidence intervals."""
    c = ink()
    figure = _figure(60 * len(table) + 60, x_title)
    figure.add_scatter(
        x=table["effect"],
        y=table["situation"],
        mode="markers+text",
        text=[format(v, number) for v in table["effect"]],
        textposition="top center",
        textfont={"color": c.text},
        marker={"color": c.blue, "size": 10},
        error_x={
            "array": table["high"] - table["effect"],
            "arrayminus": table["effect"] - table["low"],
            "color": c.blue,
            "thickness": 2,
            "width": 0,
        },
        customdata=table[["low", "high", "games"]],
        hovertemplate=(
            f"<b>%{{x:{number}}}{unit}</b> %{{y}}<br>95% interval %{{customdata[0]:{number}}} to "
            f"%{{customdata[1]:{number}}}<br>%{{customdata[2]}} games<extra></extra>"
        ),
    )
    _zero_line(figure, vertical=True)
    figure.update_xaxes(rangemode="tozero")  # so that effects aren't exaggerated
    if number.endswith("%"):
        figure.update_xaxes(tickformat=number)
    # Reversed so the first row is on top, with headroom for its label.
    figure.update_yaxes(range=[len(table) - 0.5, -0.8], showgrid=False, tickfont={"color": c.text})
    return figure


def margin_curve(
    margins: Sequence[float], density: Sequence[float], home: str, away: str, home_chance: float
) -> go.Figure:
    """The spread of likely results. Each side's area is that team's chance of winning."""
    c = ink()
    figure = _figure(300)
    curve = pd.DataFrame({"margin": margins, "density": density})
    for name, color, chance, rows, side in (
        (away, c.orange, 1 - home_chance, curve["margin"] <= 0, 0.02),
        (home, c.blue, home_chance, curve["margin"] >= 0, 0.98),
    ):
        part = curve[rows]
        figure.add_scatter(
            x=part["margin"],
            y=part["density"],
            mode="lines",
            line={"color": color, "width": 2},
            fill="tozeroy",
            fillcolor=_faded(color),
            customdata=[abs(m) for m in part["margin"]],
            hovertemplate=f"{name} by %{{customdata:.0f}}<extra></extra>",
        )
        figure.add_annotation(
            x=side,
            y=0.95,
            xref="paper",
            yref="paper",
            xanchor="left" if side < 0.5 else "right",
            text=f"{name}<br><b>{chance:.0%}</b>",
            align="left" if side < 0.5 else "right",
            showarrow=False,
            font={"color": c.text, "size": 16},
        )
    ticks = [-30, -20, -10, 0, 10, 20, 30]
    labels = [f"{away if t < 0 else home}<br>by {abs(t)}" if t else "Even" for t in ticks]
    figure.update_xaxes(tickvals=ticks, ticktext=labels, showgrid=False)
    figure.update_yaxes(visible=False, rangemode="tozero")
    _zero_line(figure, vertical=True)
    return figure


def _faded(color: str) -> str:
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},0.25)"


def calibration(table: pd.DataFrame) -> go.Figure:
    """Predicted chance against how often it happened. Perfect predictions sit on the line."""
    c = ink()
    figure = _figure(420, "Predicted chance of a home win", "Actual home wins")
    figure.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        line={"color": c.muted, "width": 1.5, "dash": "6px,4px"},
        hoverinfo="skip",
    )
    figure.add_scatter(
        x=table["predicted"],
        y=table["actual"],
        mode="markers",
        marker={"color": c.blue, "size": 10},
        error_y={
            "array": table["high"] - table["actual"],
            "arrayminus": table["actual"] - table["low"],
            "color": c.blue,
            "thickness": 2,
            "width": 0,
        },
        customdata=table[["low", "high", "games"]],
        hovertemplate=(
            "<b>%{y:.0%} won</b> when given %{x:.0%}<br>95% interval %{customdata[0]:.0%} to "
            "%{customdata[1]:.0%}<br>%{customdata[2]} games<extra></extra>"
        ),
    )
    ticks = {"tickformat": ".0%", "dtick": 0.2, "range": [-0.03, 1.03]}
    figure.update_xaxes(**ticks, showgrid=False)
    figure.update_yaxes(**ticks)
    return figure


def season_comparison(seasons: pd.Series, lines: dict[str, pd.Series], unit: str) -> go.Figure:
    """Two measures of the same kind by season: the one of interest first, then its reference."""
    c = ink()
    figure = _figure(320, y_title=unit)
    for (name, values), color in zip(lines.items(), (c.blue, c.orange), strict=True):
        figure.add_scatter(
            x=seasons,
            y=values,
            name=name,
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={"size": 8, "line": {"color": c.surface, "width": 2}},
            hovertemplate="<b>%{y:.3f}</b><extra>" + name + "</extra>",
        )
    figure.update_layout(showlegend=True, hovermode="x unified")
    _season_axis(figure, seasons)
    return figure


def chances(labels: Sequence[str], values: pd.Series, before: pd.Series | None = None) -> go.Figure:
    """A chance per team. `before` marks where each one stood without the what-if changes."""
    c = ink()
    figure = _figure(30 * len(labels) + 70)
    figure.add_bar(
        y=labels,
        x=values,
        orientation="h",
        width=0.62,
        name="What if" if before is not None else "Chance",
        marker={"color": c.blue, "cornerradius": 4},
        hovertemplate="<b>%{x:.1%}</b> %{y}<extra></extra>",
    )
    furthest = values
    labels_shown = [_chance_text(value) for value in values]
    if before is not None:
        labels_shown = [
            f"{now} (was {_chance_text(old).strip()})"
            for now, old in zip(labels_shown, before, strict=True)
        ]
        figure.add_scatter(
            y=labels,
            x=before,
            mode="markers",
            name="Original forecast",
            marker={
                "symbol": "line-ns",
                "size": 18,
                "line": {"color": c.orange, "width": 3},
            },
            hovertemplate="<b>%{x:.1%}</b> originally<extra></extra>",
        )
        furthest = np.maximum(values.to_numpy(), before.to_numpy())
        figure.update_layout(showlegend=True)
    # Labels sit past both the bar and the marker, so neither can cover them.
    figure.add_scatter(
        y=labels,
        x=furthest,
        mode="text",
        text=labels_shown,
        textposition="middle right",
        textfont={"color": c.text},
        cliponaxis=False,
        hoverinfo="skip",
        showlegend=False,
    )
    # Labels have a fixed width in pixels, so they get a margin and not a share of the axis.
    figure.update_layout(margin_r=45 if before is None else 115)
    figure.update_xaxes(range=[0, 1.02 * float(np.max(furthest))], tickformat=".0%")
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": c.text})
    return figure


def _chance_text(value: float) -> str:
    """Whole percentages. Rare events aren't rounded away, unless they never happened."""
    if 0 < value < 0.01:
        return " <1%"
    if 0.99 < value < 1:
        return " >99%"
    return f" {value:.0%}"


def win_ranges(
    labels: Sequence[str],
    average: pd.Series,
    low: pd.Series,
    high: pd.Series,
    actual: pd.Series | None = None,
) -> go.Figure:
    """Average wins and a likely range per team, with the real total when it is known."""
    c = ink()
    figure = _figure(30 * len(labels) + 90, "Wins")
    figure.add_scatter(
        x=average,
        y=labels,
        mode="markers",
        name="Forecast",
        marker={"color": c.blue, "size": 10},
        error_x={
            "array": high - average,
            "arrayminus": average - low,
            "color": c.blue,
            "thickness": 2,
            "width": 0,
        },
        customdata=np.column_stack([low, high]),
        hovertemplate=(
            "<b>%{x:.1f} wins</b> %{y}<br>80% range %{customdata[0]:.0f} to "
            "%{customdata[1]:.0f}<extra></extra>"
        ),
    )
    if actual is not None:
        figure.add_scatter(
            x=actual,
            y=labels,
            mode="markers",
            name="Actual",
            marker={
                "symbol": "diamond",
                "color": c.orange,
                "size": 11,
                "line": {"color": c.surface, "width": 2},
            },
            hovertemplate="<b>%{x} wins</b> in reality<extra></extra>",
        )
        figure.update_layout(showlegend=True)
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": c.text})
    return figure


def place_grid(labels: Sequence[str], chance: pd.DataFrame) -> go.Figure:
    """Chance of each finishing place: a row per team, darker for likelier."""
    c = ink()
    values = chance.to_numpy()
    text = [[f"{value:.0%}"[:-1] if value >= 0.005 else "" for value in row] for row in values]
    figure = _figure(30 * len(labels) + 90, "Place (numbers are percentages)")
    figure.add_heatmap(
        z=values,
        x=list(chance.columns),
        y=list(labels),
        text=text,
        texttemplate="%{text}",
        textfont={"size": 11},
        # One hue, from the page background to the main blue.
        colorscale=[[0, c.surface], [1, c.blue]],
        zmin=0,
        zmax=max(0.3, float(values.max())),
        showscale=False,
        xgap=2,
        ygap=2,
        hovertemplate="<b>%{z:.1%}</b> chance that %{y} finish in place %{x}<extra></extra>",
    )
    figure.update_layout(xaxis_ticks="", yaxis_ticks="")
    figure.add_vline(8.5, line={"color": c.muted, "width": 1.5, "dash": "6px,4px"})
    figure.update_xaxes(dtick=1, showgrid=False)
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": c.text})
    return figure


def chance_history(dates: pd.Series, lines: dict[str, pd.Series]) -> go.Figure:
    """Up to two chances through a season."""
    c = ink()
    figure = _figure(320)
    for (name, values), color in zip(lines.items(), (c.blue, c.orange), strict=True):
        figure.add_scatter(
            x=dates,
            y=values,
            name=name,
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={"size": 8, "line": {"color": c.surface, "width": 2}},
            hovertemplate="<b>%{y:.0%}</b><extra>" + name + "</extra>",
        )
    figure.update_layout(showlegend=True, hovermode="x unified")
    figure.update_xaxes(showgrid=False, tickformat="%b %-d", hoverformat="%b %-d")
    figure.update_yaxes(range=[-0.03, 1.03], tickformat=".0%")
    return figure


def margin_columns(table: pd.DataFrame) -> go.Figure:
    """Games by winning margin, split by whether the home or away team won."""
    c = ink()
    figure = _figure(340, "Winning margin (points)", "Games")
    for column, name, color in (("home", "Home win", c.blue), ("away", "Away win", c.orange)):
        figure.add_bar(
            x=table["winning_margin"],
            y=table[column],
            name=name,
            marker={"color": color, "cornerradius": 4},
            hovertemplate=f"<b>%{{y}}</b> {name.lower()}s by %{{x}}<extra></extra>",
        )
    figure.update_layout(barmode="group", bargap=0.7, bargroupgap=0.06, showlegend=True)
    figure.update_xaxes(type="category", showgrid=False)
    return figure


def _season_axis(figure: go.Figure, seasons: pd.Series) -> None:
    first, last = int(seasons.min()), int(seasons.max())
    step = 1 if last - first < 12 else 2
    figure.update_xaxes(
        tickvals=list(range(last, first - 1, -step)),
        range=[first - 0.6, last + 0.6],
        showgrid=False,
    )
