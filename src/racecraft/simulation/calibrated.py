"""Full-field finish forecast with parameters fitted to real races.

Same idea as `twin.py` (simulate every car to the flag, many times) plus the
mechanisms the first historical backtest showed were missing:

* a dry race needs two different compounds, so some stops are compulsory;
* a safety car closes the field up and makes stops cheaper;
* cars retire;
* recent pace is a noisy estimate, so each scenario draws its own.

`TwinParameters` defaults are fitted on 2023-2024 by
`python -m racecraft.evaluation.backtest_history --fit`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import BASE_DEGRADATION

COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
_WEAR = np.array([BASE_DEGRADATION[c] for c in COMPOUNDS])
SAFETY_CAR_SPACING_SECONDS = 1.0
SAFETY_CAR_PIT_DISCOUNT = 0.48  # same share of the normal loss as engine.py


@dataclass(frozen=True)
class TwinParameters:
    pace_weight: float = 0.43885  # trust in recent pace differences, 0 to 1
    low_overtaking_factor: float = 0.69149  # extra shrinkage where passing is hard
    pace_sd: float = 0.11079  # per-car, per-scenario pace error, seconds a lap
    wear_scale: float = 0.5  # multiplier on the prior tyre wear
    stint_scale: float = 1.07117  # multiplier on the prior stint lengths 18/27/36
    stint_sd: float = 0.3451  # relative spread of when teams stop
    safety_car_hazard: float = 0.00316  # per lap
    retirement_hazard: float = 0.00083  # per car, per lap


@dataclass(frozen=True)
class PitPlan:
    """A stop to try for one car. `lap=None` means staying out to the flag."""

    lap: int | None
    compound: str | None = None


def _next_compound(remaining: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Hard for a long run home, otherwise medium, and never the same one twice."""
    choice = np.where(remaining > 20, 2, 1)
    return np.where(choice == current, np.where(choice == 2, 1, 2), choice)


def forecast_positions(
    snapshot: pd.DataFrame,
    *,
    current_lap: int,
    total_laps: int,
    pit_loss: float = 22.0,
    low_overtaking: bool = False,
    parameters: TwinParameters | None = None,
    n_simulations: int = 500,
    seed: int = 2026,
    plans: dict[int, PitPlan] | None = None,
) -> np.ndarray:
    """Return finishing positions, shape (n_simulations, cars), in snapshot order.

    `snapshot` follows `racecraft.data.snapshot`. An optional boolean
    `must_stop` column marks cars that have not yet used a second compound.

    `plans` forces the next stop of some cars, keyed by row number. Forecasts with
    different plans share the same random events, so their difference is the plan.
    After a planned stop the car follows the usual rules again.
    """
    if not 0 < current_lap < total_laps:
        raise ValueError("current_lap must be between 0 and total_laps")
    p = parameters or TwinParameters()
    rng = np.random.default_rng(seed)
    cars = len(snapshot)
    shape = (n_simulations, cars)

    pace = snapshot.clean_lap_seconds.to_numpy(float)
    weight = p.pace_weight * (p.low_overtaking_factor if low_overtaking else 1.0)
    pace = weight * (pace - np.median(pace)) + rng.normal(0, p.pace_sd, shape)
    elapsed = np.tile(snapshot.gap_to_leader_seconds.to_numpy(float), (n_simulations, 1))
    age = np.tile(snapshot.tyre_age.to_numpy(float), (n_simulations, 1))
    compound = np.tile(
        snapshot.compound.str.upper().map(COMPOUNDS.index).to_numpy(int),
        (n_simulations, 1),
    )
    must_stop = np.tile(
        snapshot.must_stop.to_numpy(bool)
        if "must_stop" in snapshot
        else np.zeros(cars, bool),
        (n_simulations, 1),
    )
    limits = np.array([18.0, 27.0, 36.0]) * p.stint_scale
    spread = np.clip(rng.normal(1, p.stint_sd, shape), 0.5, 1.6)
    retired_on = current_lap + np.ceil(
        rng.exponential(1 / max(p.retirement_hazard, 1e-9), shape)
    )
    caution_left = np.zeros(n_simulations, int)
    plans = dict(plans or {})
    for car, plan in plans.items():
        if not 0 <= car < cars:
            raise ValueError("a plan names a car that is not in the snapshot")
        if plan.lap is not None and not current_lap < plan.lap < total_laps:
            raise ValueError("a planned stop must fall between now and the last lap")
        if plan.lap is not None and plan.compound not in COMPOUNDS:
            raise ValueError("a planned stop needs a dry compound")
    # Drawn apart from the main stream so that plans never shift other random events.
    plan_rng = np.random.default_rng(seed + 1)
    stop_noise = (
        plan_rng.normal(0, 0.8, (total_laps - current_lap, *shape)) if plans else None
    )

    for lap in range(current_lap + 1, total_laps + 1):
        starts = (caution_left == 0) & (rng.random(n_simulations) < p.safety_car_hazard)
        caution_left = np.where(
            starts, rng.integers(3, 6, n_simulations), np.maximum(caution_left - 1, 0)
        )
        caution = caution_left > 0
        if starts.any():
            order = elapsed[starts].argsort(axis=1).argsort(axis=1)
            elapsed[starts] = np.minimum(
                elapsed[starts] - elapsed[starts].min(axis=1, keepdims=True),
                order * SAFETY_CAR_SPACING_SECONDS,
            )

        remaining = total_laps - lap + 1
        life_left = limits[compound] * spread - age
        needs_stop = (must_stop | (life_left < remaining)) & (remaining > 1)
        due = needs_stop & ((life_left <= 0) | (must_stop & (remaining <= 2)))
        # A cheap stop under caution is taken by anyone who still has to stop.
        opportunist = needs_stop & caution[:, None] & (age > 5)
        stops = due | opportunist
        for car, plan in plans.items():
            if plan.lap is None or lap <= plan.lap:
                stops[:, car] = lap == plan.lap
        if stops.any():
            loss = np.where(caution, pit_loss * SAFETY_CAR_PIT_DISCOUNT, pit_loss)
            noise = (
                rng.normal(0, 0.8, shape)
                if stop_noise is None
                else stop_noise[lap - current_lap - 1]
            )
            elapsed += stops * (loss[:, None] + noise)
            compound = np.where(
                stops, _next_compound(np.full(shape, remaining), compound), compound
            )
            for car, plan in plans.items():
                if lap == plan.lap:
                    compound[:, car] = COMPOUNDS.index(plan.compound)
            age = np.where(stops, 0, age)
            must_stop = must_stop & ~stops
        wear = p.wear_scale * (_WEAR[compound] * age + 0.0012 * age**2)
        elapsed += np.where(caution[:, None], 0.0, pace + wear)
        age += 1

    # Retired cars rank behind every finisher, the earliest retirement last.
    out = retired_on <= total_laps
    score = np.where(out, 1e7 - retired_on, elapsed)
    return score.argsort(axis=1, kind="stable").argsort(axis=1, kind="stable") + 1
