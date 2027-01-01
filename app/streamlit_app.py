import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from racecraft.circuits import CIRCUITS
from racecraft.data.snapshot import validate_snapshot
from racecraft.forecast.features import simulator_input
from racecraft.forecast.what_if import compare_stops
from racecraft.ocr.f1_timing import extract_f1_timing_snapshot
from racecraft.simulation.calibrated import forecast_positions
from racecraft.visualization.charts import field_chart

SEASON = 2026
PERCENT = st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)


def percent(values):
    return np.round(np.asarray(values, float) * 100)


st.set_page_config(page_title="RaceCraft", page_icon="🏁", layout="wide")


@st.cache_data
def load_season() -> pd.DataFrame:
    return pd.read_parquet(ROOT / f"data/season_{SEASON}.parquet")


@st.cache_data
def load_results() -> dict:
    return json.loads((ROOT / f"results/season_{SEASON}.json").read_text())


@st.cache_data(show_spinner="Simulating each option…")
def cached_stops(snapshot: pd.DataFrame, driver: str, lap: int, total: int, loss: float):
    return compare_stops(
        snapshot, driver, current_lap=lap, total_laps=total, pit_loss=loss
    )


def show_stops(snapshot: pd.DataFrame, lap: int, total: int, loss: float, key: str) -> None:
    st.subheader("Try a pit stop")
    st.write(
        "Pick a car to compare its options. Every option faces the same simulated safety "
        "cars and rivals, so the difference comes from the stop itself."
    )
    driver = st.selectbox("Car", snapshot.driver_id.astype(str).tolist(), key=f"{key}-car")
    options = cached_stops(snapshot, driver, lap, total, loss)
    if options.empty:
        st.info("It’s too late in the race for another stop to be worth comparing.")
        return
    best = options.iloc[0]
    close = int((options.average_finish - best.average_finish < 0.3).sum()) - 1
    others = (
        f" {close} other option{'s are' if close != 1 else ' is'} within 0.3 places, "
        "which is too close to call."
        if close
        else ""
    )
    st.write(f"**Best on average: {best.option.lower()}**, finishing P{best.average_finish:.1f}.{others}")
    st.dataframe(
        pd.DataFrame(
            {
                "Option": options.option,
                "Average finish": options.average_finish.round(1),
                "Likely range": [f"P{a} to P{b}" for a, b in zip(options.low, options.high)],
                "Chance of points": percent(options.points),
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={"Chance of points": PERCENT},
    )
    st.caption(
        "This comes from the simulator and can’t be checked against real races, because "
        "nobody knows how a different stop would have turned out."
    )


def replay_tab() -> None:
    season = load_season()
    races = season.drop_duplicates("race").sort_values("round").race.tolist()
    left, right = st.columns([1, 2])
    race = left.selectbox(
        f"{SEASON} race", races, index=races.index("Italian"), format_func="{} Grand Prix".format
    )
    laps = season[season.race == race]
    first, last = int(laps.lap.min()), int(laps.lap.max())
    total = int(laps.lap.iloc[0] + laps.laps_remaining.iloc[0])
    lap = right.slider(
        f"Forecast after lap (of {total})", first, last, round(total / 3), key=f"lap-{race}"
    )
    view = laps[laps.lap == lap].reset_index(drop=True)
    reveal = st.toggle("Show what really happened", value=True)

    if reveal:
        done = view[view.finished]
        error = (done.likely - done.actual).abs().mean()
        simple = (done.position - done.actual).abs().mean()
        st.write(
            f"The forecast was off by **{error:.2f} places** on average. "
            f"Assuming nobody moved was off by **{simple:.2f}**."
        )
    chart, table = st.columns([4, 3])
    chart.plotly_chart(
        field_chart(view, show_actual=reveal), width="stretch", config={"displayModeBar": False}
    )
    columns = {"driver_id": "Car", "win": "Win", "podium": "Podium", "points": "Points"}
    table.markdown("**Chances at this moment**")
    table.dataframe(
        view[list(columns)]
        .assign(**{name: percent(view[name]) for name in ("win", "podium", "points")})
        .rename(columns=columns),
        hide_index=True,
        width="stretch",
        height=41 + 35 * len(view),
        column_config={name: PERCENT for name in ("Win", "Podium", "Points")},
    )
    st.divider()
    snapshot = simulator_input(view)
    if snapshot is None:
        st.subheader("Try a pit stop")
        st.info("Some cars are on wet-weather tyres here, which the simulator doesn’t cover.")
    else:
        show_stops(snapshot, lap, total, float(view.pit_loss.iloc[0]), f"replay-{race}-{lap}")


def read_snapshot(clean_lap: float) -> pd.DataFrame | None:
    source = st.radio("Where is your timing data?", ["CSV file", "Screenshot (Mac only)"], horizontal=True)
    if source == "CSV file":
        upload = st.file_uploader("Race snapshot", type="csv")
        sample = (ROOT / "data/sample/race_snapshot_example.csv").read_bytes()
        st.download_button("Download an example file", sample, "race_snapshot_example.csv")
        st.caption(
            "Needs driver_id, position, gap_to_leader_seconds, clean_lap_seconds, tyre_age and "
            "compound. Add must_stop (true or false) to mark cars that still owe a stop."
        )
        return None if upload is None else pd.read_csv(upload)
    image = st.file_uploader("Timing screenshot", type=["png", "jpg", "jpeg"])
    if image is None:
        return None
    data = image.getvalue()
    mark = sha256(data).hexdigest()
    if st.session_state.get("read_image") != mark:
        with st.spinner("Reading the screenshot on this computer…"):
            st.session_state["read_table"] = extract_f1_timing_snapshot(data, clean_lap)
        st.session_state["read_image"] = mark
    st.write("Check what was read, and fix any gap or tyre that looks wrong.")
    return st.data_editor(
        st.session_state["read_table"],
        hide_index=True,
        width="stretch",
        column_config={
            "compound": st.column_config.SelectboxColumn(
                options=["SOFT", "MEDIUM", "HARD", "UNKNOWN"]
            )
        },
    )


def own_data_tab() -> None:
    st.write(
        "Forecast a race from your own timing data. This uses the simulator alone, which was "
        "off by 1.59 places on average in dry 2026 races. The full forecast also needs each "
        "car’s lap history."
    )
    name = st.selectbox("Circuit", list(CIRCUITS))
    circuit = CIRCUITS[name]
    a, b, c = st.columns(3)
    total = int(a.number_input("Race laps", 10, 100, circuit.total_laps, key=f"total-{name}"))
    lap = int(b.number_input("Laps completed", 1, total - 2, min(total // 2, total - 2)))
    loss = c.number_input("Time lost in a stop (seconds)", 10.0, 45.0, circuit.pit_lane_loss)
    try:
        snapshot = read_snapshot(circuit.clean_lap_seconds)
        if snapshot is None:
            return
        validate_snapshot(snapshot)
        snapshot = snapshot.sort_values("position", ignore_index=True)
        if "must_stop" not in snapshot:
            snapshot["must_stop"] = False
            st.caption("No must_stop column, so no car is assumed to owe a stop.")
        places = forecast_positions(
            snapshot, current_lap=lap, total_laps=total, pit_loss=loss, n_simulations=1500
        )
    except (ValueError, KeyError, RuntimeError, pd.errors.ParserError) as error:
        st.error(f"That data can’t be used yet: {error}")
        return
    low, likely, high = np.quantile(places, [0.1, 0.5, 0.9], axis=0, method="nearest").astype(int)
    view = snapshot[["driver_id", "position"]].assign(low=low, likely=likely, high=high)
    st.plotly_chart(
        field_chart(view, show_actual=False), width="stretch", config={"displayModeBar": False}
    )
    show_stops(snapshot, lap, total, loss, "own")


def evidence_tab() -> None:
    results = load_results()
    overall = results["all_conditions"]
    st.write(
        f"The forecast learned from {results['train_seasons'][0]} to "
        f"{results['train_seasons'][-1]}, was frozen, and was then tested once on "
        f"{results['test_races']} races from {results['test_season']}."
    )
    names = {
        "forecast": "RaceCraft",
        "usual_movement": "Usual movement from each place",
        "hold_position": "Everyone stays where they are",
    }
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Method": label,
                    "Average error (places)": overall[key]["mean_abs_error"],
                    "Within two places": percent(overall[key]["within_two"]),
                    **{
                        f"Error at {float(f):.0%} distance": part[key]["mean_abs_error"]
                        for f, part in results["by_race_distance"].items()
                    },
                }
                for key, label in names.items()
            ]
        ),
        hide_index=True,
        width="stretch",
        column_config={"Within two places": PERCENT},
    )
    st.markdown(
        "- Only cars that finished are scored, in their order on the road before penalties.\n"
        "- The race length is taken as known, including for shortened races.\n"
        "- The test covers forecasts, not whether a suggested pit stop is the right one.\n\n"
        "[Full method and results](https://github.com/Naksh-IIITB/racecraft/blob/main/docs/backtest.md)"
    )


st.title("RaceCraft")
st.write("Forecasts how a Formula 1 race will finish, from any point in the race.")
replay, own, evidence = st.tabs(
    [f"Replay a {SEASON} race", "Use your own timing data", "How accurate is it?"]
)
with replay:
    replay_tab()
with own:
    own_data_tab()
with evidence:
    evidence_tab()
st.caption("Lap data: TracingInsights, built on FastF1. Not affiliated with Formula 1.")
