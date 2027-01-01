"""Describe every car at a decision lap, using only what had happened by then.

Two kinds of input are built here:

* the race itself: gaps, pace, tyres, stops, flags, weather, places gained;
* history from strictly earlier races: recent results of the driver and team, and
  how much places usually change and how long a stop takes at this circuit.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from racecraft.evaluation.historical import DRY, degradation_seconds, finishing_order
from racecraft.simulation.calibrated import TwinParameters, forecast_positions

COMPOUND_ORDER = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}
DEFAULT_PIT_LOSS = 22.0
WEAR_SCALE = TwinParameters().wear_scale

# The same track under different event names.
SAME_TRACK = {
    "Mexican": "Mexico City",
    "Brazilian": "São Paulo",
    "Styrian": "Austrian",
    "70th Anniversary": "British",
    "Barcelona": "Barcelona",
}


def track_key(year: int, race: str) -> str:
    # The Spanish Grand Prix moved from Barcelona to Madrid in 2026.
    if race == "Spanish":
        return "Madrid" if year >= 2026 else "Barcelona"
    return SAME_TRACK.get(race, race)


@dataclass
class History:
    """Running averages over the races seen so far. Update it only after a race is used."""

    memory: float = 0.75
    driver: dict[str, float] = field(default_factory=dict)
    team: dict[str, float] = field(default_factory=dict)
    movement: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    pit_loss: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def update(self, laps: pd.DataFrame) -> None:
        drivers = laps.driver_id.unique()
        order = finishing_order(laps, drivers).set_index("driver_id")
        size = len(order)
        teams = laps.groupby("driver_id").team.first()
        done = order[order.finished]
        scores = (done.actual - 1) / max(size - 1, 1)
        for name, value in scores.items():
            old = self.driver.get(name, value)
            self.driver[name] = self.memory * old + (1 - self.memory) * value
        for name, value in scores.groupby(teams.reindex(scores.index)).mean().items():
            old = self.team.get(name, value)
            self.team[name] = self.memory * old + (1 - self.memory) * value

        track = track_key(int(laps.year.iloc[0]), laps.race.iloc[0])
        halfway = laps[laps.lap == round(laps.lap.max() / 2)].sort_values("session_seconds")
        place = pd.Series(np.arange(1, len(halfway) + 1), index=halfway.driver_id)
        both = place.index.intersection(done.index)
        if len(both):
            self.movement[track].append(float((place[both] - done.actual[both]).abs().mean()))
        loss = measured_pit_loss(laps)
        if loss is not None:
            self.pit_loss[track].append(loss)

    def track_movement(self, track: str) -> float:
        values = self.movement.get(track)
        return float(np.mean(values[-4:])) if values else float("nan")

    def track_pit_loss(self, track: str) -> float:
        values = self.pit_loss.get(track)
        return float(np.median(values[-4:])) if values else DEFAULT_PIT_LOSS


def measured_pit_loss(laps: pd.DataFrame) -> float | None:
    """Typical time lost to a stop under a green flag: in-lap plus out-lap against normal."""
    laps = laps.sort_values(["driver_id", "lap"])
    green = laps[(laps.track_status == "1") & ~laps.pitted & ~laps.out_lap & (laps.lap > 1)]
    normal = green.groupby("driver_id").lap_seconds.median()
    following = laps.groupby("driver_id")[["lap_seconds", "track_status", "out_lap"]].shift(-1)
    stop = (
        laps.pitted
        & (laps.track_status == "1")
        & (following.track_status == "1")
        & following.out_lap.eq(True)
    )
    lost = (
        laps.lap_seconds + following.lap_seconds - 2 * laps.driver_id.map(normal)
    )[stop].dropna()
    lost = lost[(lost > 10) & (lost < 45)]
    return float(lost.median()) if len(lost) >= 5 else None


def _clean(past: pd.DataFrame) -> pd.DataFrame:
    clean = past[
        (past.track_status == "1")
        & ~past.pitted
        & ~past.out_lap
        & (past.lap > 1)
        & past.lap_seconds.notna()
    ].copy()
    wear = [
        WEAR_SCALE * degradation_seconds(c, a) if c in DRY and not np.isnan(a) else 0.0
        for c, a in zip(clean.compound, clean.tyre_age)
    ]
    clean["fresh"] = clean.lap_seconds - wear
    # Compare each lap with the rest of the field on that lap, which removes fuel,
    # track evolution and weather.
    clean["relative"] = clean.fresh - clean.groupby("lap").fresh.transform("median")
    return clean


def describe(
    laps: pd.DataFrame, lap: int, total_laps: int, history: History | None = None
) -> pd.DataFrame | None:
    """One row per running car after `lap`, in race order. None if fewer than 5 run."""
    history = history or History()
    past = laps[laps.lap <= lap]
    now = past[past.lap == lap].sort_values("session_seconds").reset_index(drop=True)
    size = len(now)
    if size < 5:
        return None
    year, race = int(laps.year.iloc[0]), laps.race.iloc[0]
    track = track_key(year, race)
    pit_loss = history.track_pit_loss(track)
    by_driver = past.groupby("driver_id")
    gap = (now.session_seconds - now.session_seconds.iloc[0]).to_numpy(float)

    clean = _clean(past)
    recent = clean[clean.lap > lap - 12].sort_values("lap").groupby("driver_id").tail(8)
    pace = now.driver_id.map(recent.groupby("driver_id").relative.median())
    long_pace = now.driver_id.map(clean.groupby("driver_id").relative.median())
    fresh = now.driver_id.map(recent.groupby("driver_id").fresh.median())
    stops = now.driver_id.map(by_driver.pitted.sum()).to_numpy(float)
    wet_running = now.compound.isin(["INTERMEDIATE", "WET"]).to_numpy()
    used = by_driver.compound.agg(lambda c: len(set(c.dropna()) & DRY))
    had_wet = by_driver.compound.agg(lambda c: bool(set(c) & {"INTERMEDIATE", "WET"}))
    # A wet race lifts the two-compound rule.
    must_stop = (
        (now.driver_id.map(used) < 2) & ~now.driver_id.map(had_wet).astype(bool)
    ).to_numpy()
    virtual = gap + must_stop * pit_loss

    def place_at(earlier: int) -> pd.Series:
        then = past[past.lap == max(earlier, 1)].sort_values("session_seconds")
        return now.driver_id.map(
            pd.Series(np.arange(1, len(then) + 1), index=then.driver_id)
        )

    position = np.arange(1, size + 1)
    pace_values = pace.to_numpy(float)
    filled = np.where(np.isnan(pace_values), 0.0, pace_values)
    neighbours = np.array(
        [np.mean(np.r_[filled[max(0, i - 3) : i], filled[i + 1 : i + 4]]) for i in range(size)]
    )
    status = past.groupby("lap").track_status.agg(lambda s: any(set(x) & set("4567") for x in s))
    last_caution = status[status].index.max() if status.any() else np.nan
    remaining = total_laps - lap
    rows = pd.DataFrame(
        {
            "driver_id": now.driver_id,
            "position": position,
            "field_size": size,
            "laps_remaining": remaining,
            "race_done": lap / total_laps,
            "gap_leader": gap,
            "gap_ahead": np.r_[np.nan, np.diff(gap)],
            "gap_behind": np.r_[np.diff(gap), np.nan],
            "gap_three_ahead": gap - np.r_[[np.nan] * 3, gap[:-3]],
            "gap_three_behind": np.r_[gap[3:], [np.nan] * 3] - gap,
            "pace": pace_values,
            "long_pace": long_pace.to_numpy(float),
            "pace_rank": pace.rank().to_numpy(float),
            "pace_against_neighbours": pace_values - neighbours,
            "pace_time_left": pace_values * remaining,
            "compound": now.compound.map(COMPOUND_ORDER).to_numpy(float),
            "tyre_age": now.tyre_age.to_numpy(float),
            "tyre_age_rank": now.tyre_age.rank().to_numpy(float),
            "stops": stops,
            "stops_against_field": stops - np.median(stops),
            "must_stop": must_stop.astype(float),
            "owing_stop_share": must_stop.mean(),
            "virtual_position": virtual.argsort(kind="stable").argsort(kind="stable") + 1.0,
            "virtual_gap": virtual - virtual.min(),
            "caution_now": float(status.get(lap, False)),
            "laps_since_caution": lap - last_caution,
            "wet_tyres": wet_running.astype(float),
            "wet_share": wet_running.mean(),
            "raining": float(now.raining.mean()) if "raining" in now else np.nan,
            "gained_10": (place_at(lap - 10) - position).to_numpy(float),
            "gained_total": (place_at(1) - position).to_numpy(float),
            "driver_form": now.driver_id.map(history.driver).to_numpy(float),
            "team_form": now.team.map(history.team).to_numpy(float),
            "track_movement": history.track_movement(track),
            "pit_loss": pit_loss,
        }
    )
    rows["fresh_lap"] = fresh.to_numpy(float)
    rows = _compare_with_neighbours(rows)
    return pd.concat([rows, _simulated(rows, lap, total_laps)], axis=1)


def _compare_with_neighbours(rows: pd.DataFrame) -> pd.DataFrame:
    """How each car differs from the one directly ahead and the one directly behind."""
    rows["form_place"] = rows.driver_form.rank().to_numpy(float)
    rows["form_gap"] = rows.form_place - rows.position
    for side, shift in (("ahead", 1), ("behind", -1)):
        for name, source in (
            ("form", "driver_form"),
            ("tyre_age", "tyre_age"),
            ("owes_stop", "must_stop"),
            ("pace", "pace"),
        ):
            rows[f"{name}_vs_{side}"] = rows[source].shift(shift) - rows[source]
    # Seconds in hand by the flag if both cars keep their current pace.
    rows["catch_ahead"] = rows.pace_vs_ahead * rows.laps_remaining - rows.gap_ahead
    rows["caught_behind"] = -rows.pace_vs_behind * rows.laps_remaining - rows.gap_behind
    rows["pace_place"] = (rows.virtual_gap + 0.5 * rows.pace_time_left.fillna(0)).rank()
    rows["virtual_move"] = rows.virtual_position - rows.position
    return rows


def simulator_input(rows: pd.DataFrame) -> pd.DataFrame | None:
    """The simulator's view of a described field. None if it does not apply.

    It knows only the three dry tyres, and needs at least one clean lap.
    """
    names = {number: name for name, number in COMPOUND_ORDER.items()}
    compound = rows.compound.map(names)
    if not set(compound.dropna()) <= DRY or compound.isna().any() or rows.fresh_lap.isna().all():
        return None
    return pd.DataFrame(
        {
            "driver_id": rows.driver_id,
            "position": rows.position,
            "gap_to_leader_seconds": rows.gap_leader,
            "clean_lap_seconds": rows.fresh_lap.fillna(rows.fresh_lap.median()),
            "tyre_age": rows.tyre_age.fillna(1),
            "compound": compound,
            "must_stop": rows.must_stop.astype(bool),
        }
    )


def _simulated(rows: pd.DataFrame, lap: int, total_laps: int) -> pd.DataFrame:
    """Summaries of the simulator's forecast, or blanks where it does not apply."""
    names = ["sim_mean", "sim_low", "sim_median", "sim_high", "sim_sd"]
    snapshot = simulator_input(rows)
    if snapshot is None:
        return pd.DataFrame(np.nan, index=rows.index, columns=names)
    places = forecast_positions(
        snapshot,
        current_lap=lap,
        total_laps=total_laps,
        pit_loss=float(rows.pit_loss.iloc[0]),
        n_simulations=300,
    )
    low, median, high = np.quantile(places, [0.1, 0.5, 0.9], axis=0)
    return pd.DataFrame(
        dict(zip(names, (places.mean(0), low, median, high, places.std(0)))), index=rows.index
    )


def iterate_races(laps: pd.DataFrame) -> Iterator[pd.DataFrame]:
    """Races in the order they were run."""
    starts = laps.groupby(["year", "race"]).started.min().sort_values()
    groups = dict(list(laps.groupby(["year", "race"])))
    for key in starts.index:
        yield groups[key]


def training_table(
    laps: pd.DataFrame,
    fractions: Iterable[float] | None,
    history: History | None = None,
) -> pd.DataFrame:
    """Features and outcomes for many decision points, race by race in date order.

    `fractions=None` describes every lap from 10% to 90% of the race. Pass the same
    `history` to a second call to carry it on into a later season.
    """
    history = history if history is not None else History()
    tables = []
    for race_laps in iterate_races(laps):
        total = int(race_laps.lap.max())
        if fractions is None:
            first, final = round(total * 0.1), round(total * 0.9)
            points = [(lap / total, lap) for lap in range(first, final + 1)]
        else:
            points = [(fraction, round(total * fraction)) for fraction in fractions]
        for fraction, lap in points:
            rows = describe(race_laps, lap, total, history)
            if rows is None:
                continue
            order = finishing_order(race_laps, rows.driver_id).set_index("driver_id")
            order = order.loc[rows.driver_id]
            tables.append(
                rows.assign(
                    year=int(race_laps.year.iloc[0]),
                    race=race_laps.race.iloc[0],
                    fraction=fraction,
                    lap=lap,
                    actual=order.actual.to_numpy(),
                    finished=order.finished.to_numpy(),
                )
            )
        history.update(race_laps)
    return pd.concat(tables, ignore_index=True)
