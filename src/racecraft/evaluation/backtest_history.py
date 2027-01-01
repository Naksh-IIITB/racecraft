"""Fit the all-car forecast on past seasons and test it on a later one.

    python -m racecraft.evaluation.backtest_history          # test the saved parameters
    python -m racecraft.evaluation.backtest_history --fit    # refit on the training seasons

The test season is never used for fitting. Races are compared as whole units in
the bootstrap, because cars in one race are not independent of each other.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from racecraft.circuits import CIRCUITS
from racecraft.data.snapshot import policies_from_snapshot, profiles_from_snapshot
from racecraft.evaluation.historical import (
    RACES,
    finishing_order,
    load_seasons,
    snapshot_at,
)
from racecraft.simulation.calibrated import TwinParameters, forecast_positions
from racecraft.simulation.twin import EventHazard, simulate_twin_ensemble

FRACTIONS = (0.25, 0.50, 0.75)
WEAR_SCALES = (0.25, 0.5, 0.75, 1.0, 1.5)


@dataclass(frozen=True)
class Case:
    year: int
    race: str
    fraction: float
    lap: int
    total_laps: int
    pit_loss: float
    safety_car_probability: float
    low_overtaking: bool
    snapshots: dict[float, pd.DataFrame]  # one per wear scale
    actual: np.ndarray
    finished: np.ndarray


def build_cases(laps: pd.DataFrame) -> list[Case]:
    cases = []
    for (year, race), race_laps in laps.groupby(["year", "race"], sort=True):
        total = int(race_laps.lap.max())
        preset = CIRCUITS.get(RACES[race] or "")
        for fraction in FRACTIONS:
            lap = round(total * fraction)
            snapshots = {w: snapshot_at(race_laps, lap, wear_scale=w) for w in WEAR_SCALES}
            if snapshots[1.0] is None:
                continue
            order = finishing_order(race_laps, snapshots[1.0].driver_id)
            order = order.set_index("driver_id").loc[snapshots[1.0].driver_id]
            cases.append(
                Case(
                    int(year),
                    race,
                    fraction,
                    lap,
                    total,
                    preset.pit_lane_loss if preset else 22.0,
                    preset.safety_car_probability if preset else 0.25,
                    preset.overtaking in ("Low", "Very low") if preset else True,
                    snapshots,
                    order.actual.to_numpy(),
                    order.finished.to_numpy(),
                )
            )
    return cases


def position_probabilities(positions: np.ndarray) -> np.ndarray:
    """(simulations, cars) finishing positions -> (cars, positions) probabilities."""
    cars = positions.shape[1]
    return np.stack([(positions == k).mean(axis=0) for k in range(1, cars + 1)], axis=1)


def score(probabilities: np.ndarray, case: Case) -> pd.DataFrame:
    """Score every car that reached the finish."""
    cars = len(case.actual)
    places = np.arange(1, cars + 1)
    cdf = probabilities.cumsum(axis=1)
    happened = places[None, :] >= case.actual[:, None]
    median = (cdf >= 0.5 - 1e-9).argmax(axis=1) + 1
    low = (cdf >= 0.1 - 1e-9).argmax(axis=1) + 1
    high = (cdf >= 0.9 - 1e-9).argmax(axis=1) + 1
    points = probabilities[:, :10].sum(axis=1)
    frame = pd.DataFrame(
        {
            "race": f"{case.year} {case.race}",
            "fraction": case.fraction,
            "abs_error": np.abs(median - case.actual),
            "rps": ((cdf - happened) ** 2).sum(axis=1),
            "in_80": (case.actual >= low) & (case.actual <= high),
            "width_80": high - low + 1,
            "points_brier": (points - (case.actual <= 10)) ** 2,
        }
    )
    return frame[case.finished]


def calibrated_forecast(
    case: Case, parameters: TwinParameters, n_simulations: int = 1000
) -> np.ndarray:
    return position_probabilities(
        forecast_positions(
            case.snapshots[parameters.wear_scale],
            current_lap=case.lap,
            total_laps=case.total_laps,
            pit_loss=case.pit_loss,
            low_overtaking=case.low_overtaking,
            parameters=parameters,
            n_simulations=n_simulations,
        )
    )


def original_forecast(case: Case, n_simulations: int = 100) -> np.ndarray:
    """The uncalibrated twin used by the dashboard."""
    snapshot = case.snapshots[1.0]
    policies = policies_from_snapshot(
        snapshot, current_lap=case.lap, total_laps=case.total_laps
    )
    target = snapshot.driver_id.iloc[0]
    hazard = 1 - (1 - case.safety_car_probability) ** (1 / case.total_laps)
    result = simulate_twin_ensemble(
        profiles_from_snapshot(snapshot),
        policies,
        total_laps=case.total_laps,
        start_lap=case.lap,
        target_id=target,
        target_strategy=policies[target],
        hazard=EventHazard(hazard),
        n_simulations=n_simulations,
    )
    return (
        result.position_probabilities.reindex(
            index=snapshot.driver_id, columns=range(1, len(snapshot) + 1)
        )
        .fillna(0)
        .to_numpy()
    )


def hold_position(case: Case) -> np.ndarray:
    """Baseline: every car finishes exactly where it is now."""
    return np.eye(len(case.actual))


class HistoricalSpread:
    """Stronger baseline: current place plus how far cars usually moved from there.

    Learned on the training seasons from cars starting within two places.
    """

    def __init__(self, cases: list[Case], width: int = 2):
        self.width = width
        self.moves: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for fraction in FRACTIONS:
            chosen = [c for c in cases if c.fraction == fraction]
            now = np.concatenate([np.arange(1, len(c.actual) + 1) for c in chosen])
            end = np.concatenate([c.actual for c in chosen])
            self.moves[fraction] = now, end - now

    def __call__(self, case: Case) -> np.ndarray:
        cars = len(case.actual)
        now, moves = self.moves[case.fraction]
        rows = []
        for place in range(1, cars + 1):
            near = moves[np.abs(now - place) <= self.width]
            rows.append(
                np.bincount(np.clip(place + near, 1, cars) - 1, minlength=cars) / len(near)
            )
        return np.array(rows)


def sample_parameters(rng: np.random.Generator) -> TwinParameters:
    return TwinParameters(
        pace_weight=round(rng.uniform(0, 1), 3),
        low_overtaking_factor=round(rng.uniform(0.2, 1), 3),
        pace_sd=round(rng.uniform(0.02, 0.5), 3),
        wear_scale=float(rng.choice(WEAR_SCALES)),
        stint_scale=round(rng.uniform(0.9, 2.0), 3),
        stint_sd=round(rng.uniform(0.05, 0.35), 3),
        safety_car_hazard=round(rng.uniform(0.002, 0.03), 4),
        retirement_hazard=round(rng.uniform(0.0003, 0.004), 5),
    )


def refine(best: TwinParameters, rng: np.random.Generator) -> TwinParameters:
    """Move a good setting by about 15%."""
    values = asdict(best)
    for name, value in values.items():
        if name == "wear_scale":
            if rng.random() < 0.2:
                values[name] = float(rng.choice(WEAR_SCALES))
        else:
            values[name] = round(value * float(np.exp(rng.normal(0, 0.15))), 5)
    values["pace_weight"] = min(values["pace_weight"], 1.0)
    values["low_overtaking_factor"] = min(values["low_overtaking_factor"], 1.0)
    return TwinParameters(**values)


def training_loss(cases: list[Case], parameters: TwinParameters) -> float:
    scored = pd.concat(
        [score(calibrated_forecast(c, parameters, 200), c) for c in cases]
    )
    return float(scored.rps.mean())


def fit(cases: list[Case], trials: int = 240, seed: int = 7) -> TwinParameters:
    """Random search, then local refinement, on ranked probability score."""
    rng = np.random.default_rng(seed)
    best, best_loss = TwinParameters(), training_loss(cases, TwinParameters())
    for trial in range(trials):
        candidate = (
            sample_parameters(rng) if trial < trials // 2 else refine(best, rng)
        )
        loss = training_loss(cases, candidate)
        if loss < best_loss:
            best, best_loss = candidate, loss
            print(f"trial {trial}: training RPS {loss:.4f}", flush=True)
    return best


def summarise(scored: pd.DataFrame) -> dict[str, float]:
    return {
        "car_forecasts": len(scored),
        "mean_abs_error": round(float(scored.abs_error.mean()), 3),
        "rps": round(float(scored.rps.mean()), 3),
        "coverage_80": round(float(scored.in_80.mean()), 3),
        "width_80": round(float(scored.width_80.mean()), 2),
        "points_brier": round(float(scored.points_brier.mean()), 4),
    }


def bootstrap_difference(
    a: pd.DataFrame, b: pd.DataFrame, metric: str, draws: int = 5000, seed: int = 11
) -> tuple[float, float, float]:
    """Mean of a minus b, with a 95% interval from resampling whole races."""
    gap = pd.DataFrame(
        {"race": a.race.to_numpy(), "gap": a[metric].to_numpy() - b[metric].to_numpy()}
    )
    per_race = gap.groupby("race").gap.agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    picks = per_race[rng.integers(0, len(per_race), (draws, len(per_race)))].sum(axis=1)
    low, high = np.quantile(picks[:, 0] / picks[:, 1], [0.025, 0.975])
    return round(float(gap.gap.mean()), 3), round(float(low), 3), round(float(high), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=int, nargs="+", default=[2023, 2024])
    parser.add_argument("--test", type=int, default=2025)
    parser.add_argument("--fit", action="store_true", help="refit the parameters")
    parser.add_argument("--trials", type=int, default=240)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/historical"))
    parser.add_argument("--out", type=Path, default=Path("results/backtest_2025.json"))
    args = parser.parse_args()
    if args.test <= max(args.train):
        parser.error("the test season must come after every training season")

    cases = build_cases(load_seasons([*args.train, args.test], args.cache))
    train = [c for c in cases if c.year in args.train]
    test = [c for c in cases if c.year == args.test]
    parameters = fit(train, args.trials) if args.fit else TwinParameters()

    methods = {
        "hold_position": hold_position,
        "historical_spread": HistoricalSpread(train),
        "original_twin": original_forecast,
        "calibrated_twin": lambda case: calibrated_forecast(case, parameters),
    }
    scored = {
        name: pd.concat([score(method(c), c) for c in test], ignore_index=True)
        for name, method in methods.items()
    }
    report = {
        "train_seasons": args.train,
        "test_season": args.test,
        "test_races": len({c.race for c in test}),
        "test_decision_points": len(test),
        "parameters": asdict(parameters),
        "overall": {name: summarise(s) for name, s in scored.items()},
        "by_race_distance": {
            str(f): {n: summarise(s[s.fraction == f]) for n, s in scored.items()}
            for f in FRACTIONS
        },
        "calibrated_minus": {
            other: {
                metric: bootstrap_difference(
                    scored["calibrated_twin"], scored[other], metric
                )
                for metric in ("abs_error", "rps", "points_brier")
            }
            for other in ("hold_position", "historical_spread", "original_twin")
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
