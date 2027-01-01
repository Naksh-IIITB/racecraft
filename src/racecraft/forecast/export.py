"""Save a test season's forecasts for every lap, for the dashboard and the website.

    python -m racecraft.forecast.export --season 2026

The model is trained on earlier seasons only, exactly as in the season test.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from racecraft.evaluation.historical import load_seasons
from racecraft.evaluation.season_test import TRAIN_POINTS
from racecraft.forecast.features import History, iterate_races, training_table
from racecraft.forecast.model import FinishModel, place_reached, season_weights

KEEP = [
    "race", "round", "lap", "laps_remaining", "driver_id", "position", "gap_leader",
    "fresh_lap", "compound", "tyre_age", "stops", "must_stop", "pit_loss", "caution_now",
    "actual", "finished",
]  # fmt: skip


def season_forecasts(laps: pd.DataFrame, season: int) -> pd.DataFrame:
    history = History()
    train = training_table(laps[laps.year < season], TRAIN_POINTS, history)
    table = training_table(laps[laps.year == season], None, history)
    model = FinishModel().fit(train, season_weights(train))
    rounds = {
        race.race.iloc[0]: number
        for number, race in enumerate(iterate_races(laps[laps.year == season]), 1)
    }
    table["round"] = table.race.map(rounds)
    for name in ("likely", "low", "high"):
        table[name] = 0
    for name in ("win", "podium", "points"):
        table[name] = 0.0
    columns = [table.columns.get_loc(c) for c in ("likely", "low", "high")]
    chances = [table.columns.get_loc(c) for c in ("win", "podium", "points")]
    for rows, p in model.predict(table):
        cdf = p.cumsum(axis=1)
        picks = [place_reached(cdf, q) for q in (0.5, 0.1, 0.9)]
        table.iloc[rows, columns] = np.column_stack(picks)
        table.iloc[rows, chances] = np.column_stack(
            [p[:, 0], p[:, :3].sum(axis=1), p[:, :10].sum(axis=1)]
        )
    out = table[KEEP + ["likely", "low", "high", "win", "podium", "points"]].copy()
    whole = ["round", "lap", "laps_remaining", "position", "stops", "actual", "likely", "low", "high"]
    out[whole] = out[whole].astype("int16")
    real = out.select_dtypes("float").columns
    out[real] = out[real].round(4).astype("float32")
    return out.sort_values(["round", "lap", "position"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first-train", type=int, default=2019)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/historical"))
    args = parser.parse_args()
    laps = load_seasons(range(args.first_train, args.season + 1), args.cache)
    out = Path(f"data/season_{args.season}.parquet")
    season_forecasts(laps, args.season).to_parquet(out, compression="zstd")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
