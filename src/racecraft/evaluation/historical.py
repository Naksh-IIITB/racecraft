"""Backtest the all-car twin against real races.

At a decision lap we rebuild the race exactly as it stood, forecast the finishing
order, and compare it with the order in which the cars actually finished. Only
laps completed by the decision lap are ever shown to the forecaster.

Lap data: TracingInsights (https://github.com/TracingInsights), Apache-2.0,
derived from FastF1. Nothing is bundled with this repository.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from racecraft.simulation.engine import BASE_DEGRADATION

SOURCE = "https://raw.githubusercontent.com/TracingInsights/{year}/main/{race}/Race/{file}"
DRY = frozenset(BASE_DEGRADATION)

# Race name in the data source -> circuit preset in racecraft.circuits.
RACES: dict[str, str | None] = {
    "Australian": "Australia — Melbourne",
    "Chinese": "China — Shanghai",
    "Japanese": "Japan — Suzuka",
    "Bahrain": "Bahrain — Sakhir",
    "Saudi Arabian": "Saudi Arabia — Jeddah",
    "Miami": "Miami",
    "Emilia Romagna": None,  # Imola is not on the 2026 calendar, so has no preset
    "Monaco": "Monaco",
    "Spanish": "Spain — Barcelona-Catalunya",
    "Canadian": "Canada — Montreal",
    "Austrian": "Austria — Spielberg",
    "British": "Great Britain — Silverstone",
    "Belgian": "Belgium — Spa-Francorchamps",
    "Hungarian": "Hungary — Budapest",
    "Dutch": "Netherlands — Zandvoort",
    "Italian": "Italy — Monza",
    "Azerbaijan": "Azerbaijan — Baku",
    "Singapore": "Singapore",
    "United States": "United States — Austin",
    "Mexico City": "Mexico — Mexico City",
    "São Paulo": "Brazil — São Paulo",
    "Las Vegas": "United States — Las Vegas",
    "Qatar": "Qatar — Lusail",
    "Abu Dhabi": "Abu Dhabi — Yas Marina",
}
# Earlier and later calendars used other names, too.
OTHER_RACES = ["French", "German", "Portuguese", "Styrian", "Tuscan", "Eifel", "Sakhir", "Turkish", "Russian", "Mexican", "Brazilian", "Barcelona"] + ["70th Anniversary"]
LAP_FIELDS = {
    "lap": "lap",
    "time": "lap_seconds",
    "compound": "compound",
    "life": "tyre_age",
    "status": "track_status",
    "sesT": "session_seconds",
    "pin": "pit_in",
    "pout": "pit_out",
    "team": "team",
    "wR": "raining",
    "lSD": "started",
}


def _get(url: str, attempts: int = 4) -> dict | None:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
        except OSError:
            pass
        time.sleep(2 * (attempt + 1))
    raise ConnectionError(f"could not download {url}")


def laps_from_source(drivers: dict[str, dict], *, year: int, race: str) -> pd.DataFrame:
    """Turn the source's per-driver column lists into one tidy lap table."""
    frames = []
    for driver, columns in drivers.items():
        frame = pd.DataFrame(
            {new: columns[old] for old, new in LAP_FIELDS.items() if old in columns}
        )
        frames.append(frame.assign(driver_id=driver))
    laps = pd.concat(frames, ignore_index=True).replace("None", np.nan)
    for column in ("lap", "lap_seconds", "tyre_age", "session_seconds"):
        laps[column] = pd.to_numeric(laps[column], errors="coerce")
    for column in ("team", "raining", "started"):
        if column not in laps:
            laps[column] = np.nan
    laps["raining"] = laps.raining.map({True: 1.0, False: 0.0})
    laps["started"] = pd.to_datetime(laps.started, errors="coerce")
    laps["track_status"] = laps.track_status.fillna("").astype(str)
    laps["pitted"] = laps.pit_in.notna()
    laps["out_lap"] = laps.pit_out.notna()
    laps = laps.drop(columns=["pit_in", "pit_out"]).dropna(
        subset=["lap", "session_seconds"]
    )
    laps["lap"] = laps.lap.astype(int)
    return laps.assign(year=year, race=race)


def download_race(year: int, race: str) -> pd.DataFrame | None:
    """Download one race, or return None if it was not held or is not published."""
    folder = urllib.parse.quote(f"{race} Grand Prix")
    entry_list = _get(SOURCE.format(year=year, race=folder, file="drivers.json"))
    if entry_list is None:
        return None
    drivers = {}
    for entry in entry_list["drivers"]:
        name = entry["driver"]
        columns = _get(
            SOURCE.format(year=year, race=folder, file=f"{name}/laptimes.json")
        )
        if columns:
            drivers[name] = columns
    return laps_from_source(drivers, year=year, race=race)


def load_seasons(years: Iterable[int], cache: Path) -> pd.DataFrame:
    """Load whole seasons, downloading each race once into `cache`."""
    cache.mkdir(parents=True, exist_ok=True)

    def one(job: tuple[int, str]) -> pd.DataFrame | None:
        path = cache / f"{job[0]}_{job[1].replace(' ', '_')}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        laps = download_race(*job)
        if laps is not None:
            laps.to_parquet(path)
        return laps

    jobs = [(year, race) for year in years for race in [*RACES, *OTHER_RACES]]
    with ThreadPoolExecutor(6) as pool:
        found = [laps for laps in pool.map(one, jobs) if laps is not None]
    if not found:
        raise ValueError("no races found for those seasons")
    return pd.concat(found, ignore_index=True)


def degradation_seconds(compound: str, tyre_age: float) -> float:
    return BASE_DEGRADATION[compound] * tyre_age + 0.0012 * tyre_age**2


def snapshot_at(
    laps: pd.DataFrame, lap: int, *, window: int = 8, wear_scale: float = 1.0
) -> pd.DataFrame | None:
    """Rebuild the field after `lap`, using nothing that happened later.

    Returns None when a car is on wet-weather tyres, which the twin cannot model.
    """
    past = laps[laps.lap <= lap]
    now = past[past.lap == lap].sort_values("session_seconds")
    if len(now) < 2 or not set(now.compound.dropna()) <= DRY or now.compound.isna().any():
        return None
    clean = past[
        (past.track_status == "1")
        & ~past.pitted
        & ~past.out_lap
        & (past.lap > 1)
        & past.compound.isin(DRY)
        & past.lap_seconds.notna()
        & past.tyre_age.notna()
    ].copy()
    if clean.empty:
        return None
    # The twin adds tyre wear to a fresh-tyre pace, so take the modelled wear off.
    clean["fresh_pace"] = clean.lap_seconds - [
        wear_scale * degradation_seconds(c, a)
        for c, a in zip(clean.compound, clean.tyre_age)
    ]
    used = past.groupby("driver_id").compound.nunique()
    pace = clean.sort_values("lap").groupby("driver_id").tail(window)
    pace = pace.groupby("driver_id").fresh_pace.median()
    return pd.DataFrame(
        {
            "driver_id": now.driver_id.to_numpy(),
            "position": np.arange(1, len(now) + 1),
            "gap_to_leader_seconds": (
                now.session_seconds - now.session_seconds.min()
            ).to_numpy(),
            "clean_lap_seconds": now.driver_id.map(pace).fillna(pace.median()).to_numpy(),
            "tyre_age": now.tyre_age.fillna(1).astype(int).to_numpy(),
            "compound": now.compound.to_numpy(),
            "must_stop": (now.driver_id.map(used) < 2).to_numpy(),
        }
    )


def finishing_order(laps: pd.DataFrame, field: Iterable[str]) -> pd.DataFrame:
    """On-track finishing order of `field`; retirements rank behind the finishers.

    Post-race time penalties and disqualifications are not applied.
    """
    last = laps.sort_values("lap").groupby("driver_id").tail(1).set_index("driver_id")
    last = last.loc[list(field)].sort_values(
        ["lap", "session_seconds"], ascending=[False, True]
    )
    return pd.DataFrame(
        {
            "driver_id": last.index,
            "actual": np.arange(1, len(last) + 1),
            # Classification needs 90% of the distance.
            "finished": (last.lap >= 0.9 * laps.lap.max()).to_numpy(),
        }
    )
