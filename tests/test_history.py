"""The historical backtest must never see the future, and must score correctly."""

import numpy as np
import pandas as pd
import pytest

from racecraft.evaluation.backtest import rolling_backtest
from racecraft.evaluation.backtest_history import (
    Case,
    bootstrap_difference,
    position_probabilities,
    score,
)
from racecraft.evaluation.historical import (
    finishing_order,
    laps_from_source,
    snapshot_at,
)
from racecraft.models import PaceModel
from racecraft.simulation.calibrated import TwinParameters, forecast_positions


def _race(laps: int = 20) -> pd.DataFrame:
    drivers = {}
    for index, name in enumerate(("AAA", "BBB", "CCC")):
        pace = 90 + index * 0.5
        count = laps if name != "BBB" else 15  # BBB retires
        drivers[name] = {
            "lap": list(range(1, count + 1)),
            "time": [pace] * count,
            "compound": ["MEDIUM"] * 12 + ["HARD"] * (count - 12),
            "life": list(range(1, 13)) + list(range(1, count - 11)),
            "status": ["1"] * count,
            "sesT": [pace * lap for lap in range(1, count + 1)],
            "pin": ["None"] * 11 + [1.0] + ["None"] * (count - 12),
            "pout": ["None"] * 12 + [1.0] + ["None"] * (count - 13),
        }
    return laps_from_source(drivers, year=2025, race="Monaco")


def _snapshot(**overrides) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_id": ["A", "B", "C", "D"],
            "position": [1, 2, 3, 4],
            "gap_to_leader_seconds": [0.0, 2.0, 4.0, 6.0],
            "clean_lap_seconds": [90.0] * 4,
            "tyre_age": [5] * 4,
            "compound": ["HARD"] * 4,
            "must_stop": [False] * 4,
        }
        | overrides
    )


QUIET = TwinParameters(
    pace_weight=1,
    low_overtaking_factor=1,
    pace_sd=0,
    stint_sd=0,
    safety_car_hazard=0,
    retirement_hazard=0,
)


def test_snapshot_ignores_everything_after_the_decision_lap():
    laps = _race()
    changed = laps.copy()
    later = changed.lap > 10
    changed.loc[later, ["lap_seconds", "session_seconds"]] *= 3
    changed.loc[later, "compound"] = "WET"
    pd.testing.assert_frame_equal(snapshot_at(laps, 10), snapshot_at(changed, 10))


def test_snapshot_flags_cars_that_still_owe_a_second_compound():
    laps = _race()
    assert snapshot_at(laps, 10).must_stop.all()
    assert not snapshot_at(laps, 14).must_stop.any()


def test_snapshot_refuses_wet_tyres():
    laps = _race()
    laps.loc[laps.lap == 10, "compound"] = "INTERMEDIATE"
    assert snapshot_at(laps, 10) is None


def test_retired_car_ranks_last_and_is_not_scored():
    order = finishing_order(_race(), ["AAA", "BBB", "CCC"]).set_index("driver_id")
    assert order.actual.to_dict() == {"AAA": 1, "CCC": 2, "BBB": 3}
    assert not order.finished["BBB"]


def test_forecast_is_a_valid_ordering_and_repeatable():
    kwargs = {"current_lap": 20, "total_laps": 50, "n_simulations": 50}
    first = forecast_positions(_snapshot(), **kwargs)
    assert (np.sort(first, axis=1) == [1, 2, 3, 4]).all()
    assert (first == forecast_positions(_snapshot(), **kwargs)).all()


def test_equal_cars_hold_position_when_nothing_happens():
    result = forecast_positions(
        _snapshot(), current_lap=40, total_laps=50, parameters=QUIET, n_simulations=10
    )
    assert (result == [1, 2, 3, 4]).all()


def test_a_compulsory_stop_costs_places():
    snapshot = _snapshot(must_stop=[True, False, False, False])
    result = forecast_positions(
        snapshot, current_lap=40, total_laps=50, parameters=QUIET, n_simulations=10
    )
    assert (result[:, 0] == 4).all()


def test_perfect_forecast_scores_zero():
    case = Case(
        2025, "Monaco", 0.5, 10, 20, 22.0, 0.2, False, {},
        np.array([1, 2, 3]), np.array([True, True, False]),
    )
    scored = score(np.eye(3), case)
    assert len(scored) == 2
    assert scored[["abs_error", "rps", "points_brier"]].to_numpy().sum() == 0
    assert scored.in_80.all()


def test_probabilities_sum_to_one():
    rows = position_probabilities(np.array([[1, 2, 3], [2, 1, 3]]))
    assert np.allclose(rows.sum(axis=1), 1)


def test_bootstrap_interval_contains_a_constant_gap():
    a = pd.DataFrame({"race": list("xxyyzz"), "m": [1.0] * 6})
    b = a.assign(m=3.0)
    assert bootstrap_difference(a, b, "m", draws=100) == (-2.0, -2.0, -2.0)


def test_rolling_backtest_trains_only_on_earlier_seasons():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "year": np.repeat([2023, 2024, 2025], 60),
            "tyre_age": rng.integers(1, 30, 180),
            "race_progress": rng.random(180),
            "clean_lap_median": rng.normal(90, 1, 180),
        }
    )
    frame["next_lap_duration"] = frame.clean_lap_median + 0.05 * frame.tyre_age
    result = rolling_backtest(frame, PaceModel)
    assert result.test_season.tolist() == [2024, 2025]
    assert (result.rmse >= result.mae).all()


def test_forecast_rejects_a_finished_race():
    with pytest.raises(ValueError, match="current_lap"):
        forecast_positions(_snapshot(), current_lap=50, total_laps=50)
