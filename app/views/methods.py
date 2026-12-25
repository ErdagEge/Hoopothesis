"""How everything is calculated, and what it leaves out."""

import streamlit as st

from hoopothesis.config import UPCOMING_SEASON
from hoopothesis.evaluate import tuning
from hoopothesis.forecast import FITTED_THROUGH, model_for, season_change_for
from hoopothesis.league.playoffs import FIRST_LEAGUE_WIDE_SEASON, playoff_format
from hoopothesis.models import PREFERRED

FORMULAS = {
    "Elo": (
        r"R \leftarrow R + K \cdot \frac{(|m| + 3)^{0.8}}{7.5 + 0.006\,d} \cdot (W - E)"
        r"\qquad E = \frac{1}{1 + 10^{-\text{gap}/400}}",
        "After each game the winner takes rating points from the loser. The change is bigger "
        "when the result was a surprise ($W - E$) and when the margin $m$ was large. $d$ is the "
        "winner's rating lead before the game, which stops strong teams from running away.",
    ),
    "Efficiency": (
        r"m_g \cdot \frac{\text{league pace}}{\text{pace}_g} = s_{\text{home}} - "
        r"s_{\text{away}} + h + \varepsilon_g",
        "Every margin is adjusted to the league's average pace. One regression then finds the "
        "strengths that fit all games at once, so each team is judged against its actual "
        "opponents. Preseason strengths act as a starting guess that fades as games come in.",
    ),
    "Pythagorean": (
        r"\text{win rate} = \frac{PF^{x}}{PF^{x} + PA^{x}} \qquad "
        r"s = \sigma\,\Phi^{-1}(\text{win rate})",
        "Points scored ($PF$) and allowed ($PA$) imply a win rate, which is converted to points. "
        "It ignores the schedule, so an easy run of opponents flatters a team.",
    ),
    "Bradley-Terry": (
        r"P(i \text{ beats } j) = \frac{1}{1 + e^{-(\beta_i - \beta_j + h)}}",
        "Finds the strengths that best explain who beat whom. It ignores scores, so a win by 1 "
        "counts the same as a win by 30.",
    ),
    "Home court only": (
        r"m = h",
        "The baseline. Every team is treated as average, so only home court matters. A model "
        "that can't beat this has learned nothing about the teams.",
    ),
}
PARAMETERS = {
    "carry": "Share of last season's strength kept",
    "preseason_sd": "Doubt about a team before the season (points)",
    "settled_sd": "Doubt that never goes away (points)",
    "noise": "Randomness of one game (points)",
    "k": "Step size (K)",
    "exponent": "Exponent (x)",
}

st.title("Methods")
st.write("How is everything calculated, and what does it leave out?")

st.subheader("1. Rate the teams")
st.markdown(
    "Every model describes a team with one number, its strength: how many points better or worse "
    "than an average team it is. Strengths are updated after each day's games. Between seasons "
    "they are pulled toward average, because rosters change."
)
tested, forecast = f"Through {tuning.TUNE_LAST}", f"Through {FITTED_THROUGH}"
for name, (formula, explanation) in FORMULAS.items():
    with st.expander(name + (" (used for forecasts)" if name == PREFERRED.name else "")):
        st.latex(formula)
        st.markdown(explanation)
        old = model_for(tuning.TUNE_LAST, name).parameters
        new = model_for(UPCOMING_SEASON, name).parameters
        st.dataframe(
            [
                {"parameter": PARAMETERS[key], "tested": old[key], "forecast": new[key]}
                for key in old
                if old[key]
            ],
            hide_index=True,
            width=640,
            column_config={
                "parameter": "Fitted parameter",
                "tested": st.column_config.NumberColumn(tested, format="%.2f"),
                "forecast": st.column_config.NumberColumn(forecast, format="%.2f"),
            },
        )
st.caption(
    f"Two sets of values: past seasons use the ones fitted through {tuning.TUNE_LAST}, so that "
    f"later seasons test them fairly. The {UPCOMING_SEASON} forecast learns from every finished "
    "season."
)

st.subheader("2. Turn strengths into a win probability")
st.latex(
    r"m = s_{\text{home}} - s_{\text{away}} + h \qquad "
    r"P(\text{home win}) = \Phi\!\left(\frac{m}{\sigma}\right) \qquad "
    r"\sigma^2 = \sigma_{\text{game}}^2 + \sigma_{\text{home}}^2 + \sigma_{\text{away}}^2 "
    r"- 2\,\sigma_{\text{home, away}}"
)
st.markdown(
    "$m$ is the expected margin and $h$ is home advantage, an average of past home margins in "
    "which recent seasons count more. $\\Phi$ is the normal curve. $\\sigma$ covers the "
    "randomness of one game and doubt about both teams, so chances stay closer to 50% early in "
    "a season."
)

st.subheader("3. Play out the season")
st.markdown(
    f"""
1. **Draw a strength for every team** from what the model believes and how unsure it is. An extra
   {season_change_for(UPCOMING_SEASON)} points of doubt covers changes later in the season. The
   strengths stay the same for that whole simulated season.
2. **Give every remaining game a margin** from the formula above, plus luck. A postponed game
   counts too, even before it has a new date.
3. **Rank the teams** with the WNBA's tiebreakers: record against each other, record against teams
   at .500 or better, point difference against each other, then point difference overall.
4. **Play the playoffs** game by game, with the real series lengths and home courts.
5. **Repeat 10,000 times.** A team that wins the title in 1,600 of them has a 16% chance.
"""
)
with st.expander("Playoff formats"):
    formats = {}
    for year in range(FIRST_LEAGUE_WIDE_SEASON, UPCOMING_SEASON + 1):
        rounds = [
            (r.name, "Single game" if len(r.hosts) == 1 else f"Best of {len(r.hosts)}")
            for r in playoff_format(year).rounds
        ]
        formats.setdefault(tuple(rounds), []).append(year)
    st.dataframe(
        [
            {
                "seasons": f"{years[0]}-{years[-1]}",
                "rounds": ", ".join(f"{name}: {length.lower()}" for name, length in rounds),
            }
            for rounds, years in formats.items()
        ],
        hide_index=True,
        column_config={"seasons": "Seasons", "rounds": "Rounds"},
    )
    st.caption(
        f"The {UPCOMING_SEASON} series lengths are official. Its home-court order is assumed to "
        "stay the same as in 2026."
    )

st.subheader("4. Test it on seasons it hasn't seen")
st.dataframe(
    [
        {
            "seasons": f"{tuning.TUNE_FIRST}-{tuning.TUNE_LAST}",
            "use": "Fitting the parameters",
        },
        {
            "seasons": f"{tuning.CHOOSE_FIRST}-{tuning.CHOOSE_LAST}",
            "use": "Choosing between models",
        },
        {
            "seasons": f"{tuning.CHECK_FIRST}-{tuning.CHECK_LAST}",
            "use": "Final check, looked at once a model is finished",
        },
        {
            "seasons": str(UPCOMING_SEASON),
            "use": "The real test: forecasts are saved before the games are played",
        },
    ],
    hide_index=True,
    width=640,
    column_config={"seasons": "Seasons", "use": "Used for"},
)
st.markdown(
    "Every prediction for a past game uses only results from before that day. The Model lab page "
    f"has the scores, and the {UPCOMING_SEASON} forecast page keeps the live record."
)

st.subheader("What it leaves out")
st.markdown(
    """
- **Rosters.** Injuries, trades, the draft and free agency aren't included. This matters most
  before a season, when strengths still come from last year's team. The Season simulator lets you
  adjust a team by hand.
- **Rest and travel.** Playing on back-to-back days seems to cost a couple of points, but too few
  games are affected to be sure, so the models ignore it.
- **New teams.** Expansion teams start at the average strength of earlier ones, which is little to
  go on.
- **Certainty about rare events.** There is one champion a year, so title chances can't be checked
  as well as game or playoff chances can.
"""
)
