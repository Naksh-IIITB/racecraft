"""Train the finish forecast on earlier seasons and test it on a later one.

    python -m racecraft.evaluation.season_test --test 2026

Nothing from the test season is used to fit or to choose the model. Within the test
season, driver, team and track history grows race by race, as it would in real use,
but the model itself is not refitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from racecraft.evaluation.backtest_history import (
    bootstrap_difference,
    position_probabilities,
)
from racecraft.evaluation.historical import load_seasons
from racecraft.forecast.features import simulator_input, training_table
from racecraft.forecast.model import (
    FinishModel,
    race_groups,
    score_table,
    season_weights,
)
from racecraft.simulation.calibrated import forecast_positions

TRAIN_POINTS = (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9)
TEST_POINTS = (0.25, 0.50, 0.75)
Predictions = list[tuple[np.ndarray, np.ndarray]]


def hold_position(table: pd.DataFrame) -> Predictions:
    """Every car finishes where it is now."""
    return [(rows, np.eye(len(rows))) for rows in race_groups(table)]


def usual_movement(train: pd.DataFrame, table: pd.DataFrame, width: int = 2) -> Predictions:
    """Current place plus how far cars near it moved in the training seasons."""
    out = []
    for rows in race_groups(table):
        fraction, size = table.fraction.iloc[rows[0]], len(rows)
        past = train[train.fraction == fraction]
        moved = (past.actual - past.position).to_numpy()
        now = past.position.to_numpy()
        chances = []
        for place in range(1, size + 1):
            near = moved[np.abs(now - place) <= width]
            counts = np.bincount(np.clip(place + near, 1, size) - 1, minlength=size)
            chances.append(counts / max(len(near), 1))
        out.append((rows, np.array(chances)))
    return out


def simulator_alone(table: pd.DataFrame) -> Predictions:
    """The simulator without the learned model. Dry decision points only."""
    out = []
    for rows in race_groups(table):
        part = table.iloc[rows].reset_index(drop=True)
        snapshot = simulator_input(part)
        if snapshot is None:
            continue
        lap = int(part.lap.iloc[0])
        places = forecast_positions(
            snapshot,
            current_lap=lap,
            total_laps=lap + int(part.laps_remaining.iloc[0]),
            pit_loss=float(part.pit_loss.iloc[0]),
            n_simulations=1000,
        )
        out.append((rows, position_probabilities(places)))
    return out


def summarise(scored: pd.DataFrame) -> dict[str, float]:
    return {
        "car_forecasts": len(scored),
        "mean_abs_error": round(float(scored.abs_error.mean()), 3),
        "exactly_right": round(float((scored.abs_error == 0).mean()), 3),
        "within_two": round(float((scored.abs_error <= 2).mean()), 3),
        "rps": round(float(scored.rps.mean()), 3),
        "coverage_80": round(float(scored.in_80.mean()), 3),
        "width_80": round(float(scored.width_80.mean()), 2),
        "points_brier": round(float(scored.points_brier.mean()), 4),
        "podium_brier": round(float(scored.podium_brier.mean()), 4),
    }


def evaluate(table: pd.DataFrame, test_year: int) -> tuple[dict, FinishModel, pd.DataFrame]:
    train = table[table.year < test_year].reset_index(drop=True)
    test = table[(table.year == test_year) & table.fraction.isin(TEST_POINTS)]
    test = test.reset_index(drop=True)
    model = FinishModel().fit(train, season_weights(train))
    predictions = {
        "forecast": model.predict(test),
        "usual_movement": usual_movement(train, test),
        "hold_position": hold_position(test),
        "simulator_alone": simulator_alone(test),
    }
    scored = {name: score_table(test, p) for name, p in predictions.items()}
    dry = {name: s[s.dry].reset_index(drop=True) for name, s in scored.items()}
    metrics = ("abs_error", "rps", "points_brier")
    report = {
        "train_seasons": sorted(int(y) for y in train.year.unique()),
        "test_season": test_year,
        "test_races": int(test.race.nunique()),
        "test_decision_points": len(race_groups(test)),
        "all_conditions": {n: summarise(s) for n, s in scored.items() if n != "simulator_alone"},
        "dry_only": {n: summarise(s) for n, s in dry.items()},
        "by_race_distance": {
            str(f): {
                n: summarise(s[s.fraction == f])
                for n, s in scored.items()
                if n != "simulator_alone"
            }
            for f in TEST_POINTS
        },
        "forecast_minus": {
            "usual_movement": {
                m: bootstrap_difference(scored["forecast"], scored["usual_movement"], m)
                for m in metrics
            },
            "hold_position": {
                m: bootstrap_difference(scored["forecast"], scored["hold_position"], m)
                for m in metrics
            },
            "simulator_alone_dry": {
                m: bootstrap_difference(dry["forecast"], dry["simulator_alone"], m)
                for m in metrics
            },
        },
    }
    return report, model, test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first-train", type=int, default=2019)
    parser.add_argument("--test", type=int, default=2026)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/historical"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.test <= args.first_train:
        parser.error("the test season must come after the training seasons")
    laps = load_seasons(range(args.first_train, args.test + 1), args.cache)
    report, _, _ = evaluate(training_table(laps, TRAIN_POINTS), args.test)
    out = args.out or Path(f"results/season_{args.test}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
