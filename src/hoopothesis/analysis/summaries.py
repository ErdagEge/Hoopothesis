"""Team and league summaries."""

import numpy as np
import pandas as pd


def team_summary(team_games: pd.DataFrame) -> pd.DataFrame:
    """Record, margin and efficiency for each team, best net rating first.

    Ratings are total points over total possessions, not an average of game ratings, so
    fast and slow games are weighted correctly. Only games with a complete box score count
    toward ratings. The 2018 forfeit is not a played game, so it isn't in these records.
    """
    grouped = team_games.groupby("franchise_id")
    table = pd.DataFrame(
        {
            "games": grouped.size(),
            "wins": grouped["margin"].agg(lambda m: int((m > 0).sum())),
            "margin": grouped["margin"].mean(),
        }
    )
    table["losses"] = table["games"] - table["wins"]
    rated = team_games.dropna(subset=["possessions"]).groupby("franchise_id")
    totals = rated[["points", "opp_points", "possessions", "minutes"]].sum()
    table["off_rating"] = 100 * totals["points"] / totals["possessions"]
    table["def_rating"] = 100 * totals["opp_points"] / totals["possessions"]
    table["net_rating"] = table["off_rating"] - table["def_rating"]
    table["pace"] = 40 * totals["possessions"] / totals["minutes"]
    columns = ["games", "wins", "losses", "margin", "off_rating", "def_rating", "net_rating"]
    return table[[*columns, "pace"]].sort_values("net_rating", ascending=False).reset_index()


def franchise_history(team_games: pd.DataFrame, franchise_id: str) -> pd.DataFrame:
    """Average margin per season for one franchise, following it through relocations."""
    own = team_games[team_games["franchise_id"] == franchise_id]
    grouped = own.groupby("season")["margin"]
    return pd.DataFrame({"games": grouped.size(), "margin": grouped.mean()}).reset_index()


def season_trends(team_games: pd.DataFrame) -> pd.DataFrame:
    """League-wide pace, scoring efficiency and closeness by season."""
    rated = team_games.dropna(subset=["possessions"])
    totals = rated.groupby("season")[["points", "possessions", "minutes"]].sum()
    one_side = team_games[team_games["is_home"]].groupby("season")["margin"]
    return pd.DataFrame(
        {
            "games": one_side.size(),
            "pace": 40 * totals["possessions"] / totals["minutes"],
            "efficiency": 100 * totals["points"] / totals["possessions"],
            "average_winning_margin": one_side.agg(lambda m: m.abs().mean()),
            "share_within_5": one_side.agg(lambda m: (m.abs() <= 5).mean()),
            "box_score_coverage": rated[rated["is_home"]].groupby("season").size()
            / one_side.size(),
        }
    ).reset_index()


def home_edge(margins: pd.Series) -> pd.Series:
    """Average home margin and win rate, with a 95% confidence interval on the margin."""
    margins = margins.astype(float)
    half_width = 1.96 * margins.std() / np.sqrt(len(margins))
    return pd.Series(
        {
            "games": len(margins),
            "home_margin": margins.mean(),
            "low": margins.mean() - half_width,
            "high": margins.mean() + half_width,
            "home_win_rate": (margins > 0).mean(),
        }
    )


def home_court_margins(games: pd.DataFrame) -> pd.DataFrame:
    """Completed games with a true home team. This removes all of 2020 (one site)."""
    return games[(games["status"] == "final") & ~games["neutral"]]


def home_advantage(games: pd.DataFrame) -> pd.DataFrame:
    """`home_edge` for each season."""
    margins = home_court_margins(games).groupby("season")["home_margin"]
    table = margins.apply(home_edge).unstack()
    return table.astype({"games": int}).reset_index()


def margin_distribution(games: pd.DataFrame, bin_width: int = 5, largest: int = 30) -> pd.DataFrame:
    """Completed games by winner and winning margin. The last bin has no upper limit."""
    margin = games.loc[games["status"] == "final", "home_margin"].astype(int)
    starts = np.arange(1, largest + 1, bin_width)
    index = np.minimum((margin.abs() - 1) // bin_width, len(starts) - 1)
    labels = [f"{a}\u2013{a + bin_width - 1}" for a in starts[:-1]] + [f"{starts[-1]}+"]
    counts = pd.crosstab(index, np.where(margin > 0, "home", "away"))
    counts = counts.reindex(index=range(len(starts)), columns=["home", "away"], fill_value=0)
    return counts.assign(winning_margin=labels).rename_axis(None, axis=1).reset_index(drop=True)
