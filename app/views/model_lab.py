"""How well each model predicts games it had not seen."""

import charts
import streamlit as st
from backtests import load_backtests, load_season_forecasts

from hoopothesis.evaluate import metrics, tuning
from hoopothesis.evaluate.seasons import RANGES, season_scores
from hoopothesis.models import BASELINE, MODELS, PREFERRED

PERIODS = {
    "Choosing models": (tuning.CHOOSE_FIRST, tuning.CHOOSE_LAST),
    "Final check": (tuning.CHECK_FIRST, tuning.CHECK_LAST),
    "Tuning": (tuning.TUNE_FIRST, tuning.TUNE_LAST),
}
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

st.title("Model lab")
st.write("Which model predicts best, and can its probabilities be trusted?")
st.caption(
    "Every prediction here was made before the game, using only earlier results. Parameters were "
    f"fitted on {tuning.TUNE_FIRST}-{tuning.TUNE_LAST} only."
)

_, backtests = load_backtests()
predictions = {name: backtest.predictions for name, backtest in backtests.items()}

period_box, reference_box, _ = st.columns([3, 2, 1], gap="large")
period = period_box.segmented_control(
    "Seasons",
    list(PERIODS),
    default="Choosing models",
    required=True,
    format_func=lambda name: f"{name}, {PERIODS[name][0]}-{PERIODS[name][1] % 100}",
)
reference = reference_box.selectbox(
    "Compared with", list(MODELS), index=list(MODELS).index(BASELINE.name)
)
first, last = PERIODS[period]
board = metrics.scoreboard(predictions, reference, first, last)

st.subheader("Prediction error")
st.caption(f"How much lower each model's error is than '{reference}', with 95% intervals")
compared = board[board["model"] != reference].rename(
    columns={"model": "situation", "gain": "effect", "gain_low": "low", "gain_high": "high"}
)
charts.show(charts.effects(compared, "Lower error (Brier score)", number="+.1%", unit=""))
if period == "Tuning":
    st.caption("The models were fitted to these seasons, so this flatters them slightly.")
with st.expander("Data and method"):
    st.dataframe(
        board[["model", "games", "brier", "log_loss", "margin_miss", "favorite_won"]],
        hide_index=True,
        column_config={
            "model": "Model",
            "games": "Games",
            "brier": st.column_config.NumberColumn("Brier score", format="%.4f"),
            "log_loss": st.column_config.NumberColumn("Log loss", format="%.4f"),
            "margin_miss": st.column_config.NumberColumn("Average margin miss", format="%.1f"),
            "favorite_won": st.column_config.NumberColumn("Favorite won", format="percent"),
        },
    )
    st.latex(
        r"\text{Brier} = \frac{1}{n}\sum (p - y)^2 \qquad "
        r"\text{Log loss} = -\frac{1}{n}\sum \ln(\text{chance given to the winner})"
    )
    st.markdown(
        "$p$ is the predicted chance of a home win and $y$ is 1 if the home team won, otherwise "
        "0. Lower is better for both. Always saying 50% scores a Brier of 0.25 and a log loss of "
        "0.693. Intervals come from resampling whole days of games 10,000 times. If an interval "
        "crosses zero, the difference could be luck."
    )

model_name = st.selectbox(
    "Look closer at", list(MODELS), index=list(MODELS).index(PREFERRED.name), width=280
)
games = metrics.played(predictions[model_name], first, last)

calibration_side, season_side = st.columns(2, gap="large")
with calibration_side:
    st.subheader("Calibration")
    st.caption(f"When it says 70%, does the home team win 70% of the time? {first}-{last}")
    table = metrics.calibration(
        games["home_win_probability"].to_numpy(), games["home_win"].to_numpy()
    )
    charts.show(charts.calibration(table))
    with st.expander("Data and method"):
        st.dataframe(
            table.assign(**100 * table[["predicted", "actual", "low", "high"]]),
            column_order=["predicted", "actual", "low", "high", "games"],
            hide_index=True,
            column_config={
                "predicted": st.column_config.NumberColumn("Predicted", format="%.0f%%"),
                "actual": st.column_config.NumberColumn("Actual", format="%.0f%%"),
                "low": st.column_config.NumberColumn("95% low", format="%.0f%%"),
                "high": st.column_config.NumberColumn("95% high", format="%.0f%%"),
                "games": "Games",
            },
        )
        st.markdown(
            "Games are grouped by predicted chance, in steps of 10 points. Bars are 95% Wilson "
            "intervals, so wide bars mean few games. Points near the dashed line are well "
            "calibrated."
        )
with season_side:
    st.subheader("Season by season")
    st.caption("Brier score, where lower is better")
    seasons = metrics.by_season(predictions[model_name]).query("season >= @tuning.TUNE_FIRST")
    baseline = metrics.by_season(predictions[BASELINE.name]).query("season >= @tuning.TUNE_FIRST")
    if model_name == BASELINE.name:
        charts.show(charts.season_line(seasons, "brier", "Brier score", number=".3f"))
    else:
        lines = {model_name: seasons["brier"], BASELINE.name: baseline["brier"]}
        charts.show(charts.season_comparison(seasons["season"], lines, "Brier score"))
    with st.expander("Data and method"):
        st.dataframe(
            seasons[["season", "games", "brier", "log_loss", "margin_miss", "favorite_won"]],
            hide_index=True,
            column_config={
                "season": st.column_config.NumberColumn("Season", format="%d"),
                "games": "Games",
                "brier": st.column_config.NumberColumn("Brier score", format="%.4f"),
                "log_loss": st.column_config.NumberColumn("Log loss", format="%.4f"),
                "margin_miss": st.column_config.NumberColumn("Average margin miss", format="%.1f"),
                "favorite_won": st.column_config.NumberColumn("Favorite won", format="percent"),
            },
        )
        st.markdown(
            "A single season has only a few hundred games, so year-to-year changes are mostly "
            "noise. Playoff games are included."
        )

st.subheader("Season-long forecasts")
st.caption(
    f"Each season replayed from four points in time, using only what was known then. {model_name}, "
    f"{first}-{last}"
)
forecasts = load_season_forecasts(model_name)
scores = season_scores(forecasts[forecasts["season"].between(first, last)])
stages = {0.0: "Preseason", 0.25: "25% played", 0.5: "Halfway", 0.75: "75% played"}
shares = [f"{kind}_{percent}" for percent in RANGES for kind in ("held", "expected")]
range_columns = {
    name: st.column_config.NumberColumn(label, format="%.0f%%")
    for percent in RANGES
    for name, label in (
        (f"held_{percent}", f"In {percent}% range"),
        (f"expected_{percent}", "Expected"),
    )
}
st.dataframe(
    scores.assign(stage=scores["share_played"].map(stages), **100 * scores[shares]),
    hide_index=True,
    column_order=["stage", "win_miss", *shares, "playoff_brier", "guess_brier"],
    column_config={
        "stage": "Forecast made",
        "win_miss": st.column_config.NumberColumn("Average miss (wins)", format="%.1f"),
        **range_columns,
        "playoff_brier": st.column_config.NumberColumn("Playoff Brier", format="%.3f"),
        "guess_brier": st.column_config.NumberColumn("Guessing", format="%.3f"),
    },
)
with st.expander("Data and method"):
    st.markdown(
        "'In 80% range' is how often the real win total landed in the simulator's 80% range. "
        "Compare it with 'Expected', the share of simulated seasons inside the same range. That is "
        "more than 80%, because wins are whole numbers and the range can't be cut any finer. "
        "Honest ranges match it.\n\n"
        "Playoff Brier is the squared error of each team's playoff chance, and 'Guessing' "
        "gives every team the same chance. It starts in 2016, when teams stopped qualifying by "
        f"conference. This table rests on {int(scores['team_seasons'].iloc[0])} team-seasons, and "
        "teams in one season aren't independent, so small gaps mean little. Title odds can't be "
        "checked this way, because there is only one champion a year."
    )

st.subheader("How the models work")
for name, (formula, explanation) in FORMULAS.items():
    with st.expander(name):
        st.latex(formula)
        st.markdown(explanation)
        parameters = MODELS[name]().parameters
        shown = {
            "carry": "Share of last season's strength kept",
            "preseason_sd": "Doubt about a team before the season (points)",
            "settled_sd": "Doubt that never goes away (points)",
            "noise": "Randomness of one game (points)",
            "k": "Step size (K)",
            "exponent": "Exponent (x)",
        }
        st.dataframe(
            [
                {"parameter": shown[key], "value": value}
                for key, value in parameters.items()
                if value
            ],
            hide_index=True,
            width=460,
            column_config={
                "parameter": "Fitted parameter",
                "value": st.column_config.NumberColumn("Value", format="%.2f"),
            },
        )
