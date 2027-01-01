"""The learned forecast must not see the future, and must return honest probabilities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from racecraft.evaluation.historical import laps_from_source
from racecraft.forecast.features import History, describe, track_key, training_table
from racecraft.forecast.model import FinishModel, balance, score_table
from racecraft.forecast.what_if import compare_stops
from racecraft.simulation.calibrated import PitPlan, TwinParameters, forecast_positions

ROOT = Path(__file__).parents[1]


def _race(year: int = 2024, race: str = "Monaco", laps: int = 30, shift: float = 0.0):
    drivers = {}
    for index in range(8):
        pace = 90 + 0.2 * ((index + shift) % 8)
        stop = 12 + index
        drivers[f"D{index}"] = {
            "lap": list(range(1, laps + 1)),
            "time": [pace] * laps,
            "compound": ["MEDIUM"] * stop + ["HARD"] * (laps - stop),
            "life": list(range(1, stop + 1)) + list(range(1, laps - stop + 1)),
            "status": ["1"] * laps,
            "sesT": [index + pace * lap + 20 * (lap > stop) for lap in range(1, laps + 1)],
            "pin": ["None"] * (stop - 1) + [1.0] + ["None"] * (laps - stop),
            "pout": ["None"] * stop + [1.0] + ["None"] * (laps - stop - 1),
            "team": [f"T{index // 2}"] * laps,
            "wR": [False] * laps,
            "lSD": [f"{year}-05-01T13:00:00"] * laps,
        }
    return laps_from_source(drivers, year=year, race=race)


def _snapshot(**overrides):
    base = {
        "driver_id": list("ABCDEF"),
        "position": range(1, 7),
        "gap_to_leader_seconds": [0.0, 3.0, 6.0, 9.0, 12.0, 15.0],
        "clean_lap_seconds": [90.0] * 6,
        "tyre_age": [15] * 6,
        "compound": ["MEDIUM"] * 6,
        "must_stop": [True] * 6,
    }
    return pd.DataFrame(base | overrides)


def test_features_ignore_everything_after_the_decision_lap():
    laps = _race()
    changed = laps.copy()
    later = changed.lap > 10
    changed.loc[later, ["lap_seconds", "session_seconds"]] *= 2
    changed.loc[later, "compound"] = "WET"
    changed.loc[later, "raining"] = 1.0
    changed.loc[later, "track_status"] = "4"
    pd.testing.assert_frame_equal(describe(laps, 10, 30), describe(changed, 10, 30))


def test_history_comes_only_from_earlier_races():
    first, second = _race(2024), _race(2025, shift=4)
    both = training_table(pd.concat([second, first]), [0.5])
    opening = both[both.year == 2024]
    assert opening[["driver_form", "team_form", "track_movement"]].isna().all().all()
    # The second race sees the first one's results, and not its own.
    history = History()
    history.update(first)
    expected = both[both.year == 2025].driver_id.map(history.driver)
    assert np.allclose(both[both.year == 2025].driver_form, expected)


def test_barcelona_keeps_its_history_when_the_race_name_moves():
    assert track_key(2025, "Spanish") == track_key(2026, "Barcelona")
    assert track_key(2026, "Spanish") == "Madrid"


def test_balance_gives_each_place_to_one_car():
    p = balance(np.random.default_rng(0).random((20, 20)))
    assert np.allclose(p.sum(axis=0), 1, atol=1e-3)
    assert np.allclose(p.sum(axis=1), 1)


def test_model_returns_a_distribution_for_every_car():
    races = [_race(2020 + i, shift=i) for i in range(4)]
    table = training_table(pd.concat(races), [0.3, 0.5, 0.7])
    model = FinishModel(max_iter=5, min_samples_leaf=5, seeds=(0,)).fit(table)
    predictions = model.predict(table)
    assert len(predictions) == 12
    for _, p in predictions:
        assert p.shape == (8, 8)
        assert (p >= 0).all()
        assert np.allclose(p.sum(axis=1), 1)
    assert len(score_table(table, predictions)) == int(table.finished.sum())


def test_staying_out_beats_a_needless_late_stop():
    snapshot = _snapshot(must_stop=[False] * 6, compound=["HARD"] * 6)
    kwargs = {"current_lap": 45, "total_laps": 55, "n_simulations": 300}
    out = forecast_positions(snapshot, plans={2: PitPlan(None)}, **kwargs)[:, 2]
    stop = forecast_positions(snapshot, plans={2: PitPlan(47, "SOFT")}, **kwargs)[:, 2]
    assert out.mean() < stop.mean()


def test_planned_stop_happens_on_its_lap_and_replaces_the_usual_one():
    quiet = TwinParameters(
        pace_sd=0, stint_sd=0, safety_car_hazard=0, retirement_hazard=0, pace_weight=0
    )
    snapshot = _snapshot(must_stop=[True] + [False] * 5, compound=["HARD"] * 6)
    result = forecast_positions(
        snapshot,
        current_lap=40,
        total_laps=50,
        parameters=quiet,
        n_simulations=5,
        plans={0: PitPlan(45, "SOFT")},
    )
    assert (result[:, 0] == 6).all()


@pytest.mark.parametrize("plan", [PitPlan(20, "HARD"), PitPlan(50, "HARD"), PitPlan(30, "WET")])
def test_impossible_plans_are_refused(plan):
    with pytest.raises(ValueError, match="planned stop"):
        forecast_positions(_snapshot(), current_lap=20, total_laps=50, plans={0: plan})


def test_options_respect_the_two_compound_rule():
    options = compare_stops(
        _snapshot(), "C", current_lap=20, total_laps=50, pit_loss=22, n_simulations=50
    ).option
    assert not options.str.contains("Stay out|mediums").any()
    free = compare_stops(
        _snapshot(must_stop=[False] * 6), "C", current_lap=20, total_laps=50, pit_loss=22,
        n_simulations=50,
    ).option
    assert free.str.contains("Stay out").any()


def test_saved_season_matches_the_published_result():
    season = pd.read_parquet(ROOT / "data/season_2026.parquet")
    published = json.loads((ROOT / "results/season_2026.json").read_text())
    total = season.lap + season.laps_remaining
    points = pd.concat([season[season.lap == (total * f).round()] for f in (0.25, 0.5, 0.75)])
    done = points[points.finished]
    forecast = published["all_conditions"]["forecast"]
    assert len(done) == forecast["car_forecasts"]
    assert (done.likely - done.actual).abs().mean() == pytest.approx(
        forecast["mean_abs_error"], abs=5e-4
    )


def test_dashboard_runs_without_errors():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=90).run()
    assert not app.exception
    app.selectbox[0].set_value("Monaco").run()
    assert not app.exception
