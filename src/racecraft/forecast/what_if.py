"""Compare pit stops for one car by simulating the whole field with each of them.

The finish forecast is tested against real results. These comparisons are not, because
nobody can see how a race would have gone with a different stop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from racecraft.simulation.calibrated import COMPOUNDS, PitPlan, forecast_positions


def compare_stops(
    snapshot: pd.DataFrame,
    driver: str,
    *,
    current_lap: int,
    total_laps: int,
    pit_loss: float,
    delays: tuple[int, ...] = (1, 5, 10, 15),
    n_simulations: int = 1500,
) -> pd.DataFrame:
    """Average finish and 80% range for each option, best first.

    Options that break the two-compound rule are left out.
    """
    names = snapshot.driver_id.astype(str).tolist()
    if driver not in names:
        raise ValueError(f"{driver} is not in this race")
    car = names.index(driver)
    on_now = str(snapshot.compound.iloc[car]).upper()
    owes_stop = bool(snapshot.must_stop.iloc[car]) if "must_stop" in snapshot else False
    options = [] if owes_stop else [("Stay out to the finish", PitPlan(None))]
    for lap in (current_lap + delay for delay in delays):
        if lap >= total_laps - 1:
            continue
        for compound in COMPOUNDS:
            if owes_stop and compound == on_now:
                continue
            options.append((f"Stop on lap {lap} for {compound.lower()}s", PitPlan(lap, compound)))
    rows = []
    for label, plan in options:
        places = forecast_positions(
            snapshot,
            current_lap=current_lap,
            total_laps=total_laps,
            pit_loss=pit_loss,
            n_simulations=n_simulations,
            plans={car: plan},
        )[:, car]
        low, high = np.quantile(places, [0.1, 0.9], method="nearest").astype(int)
        rows.append(
            {
                "option": label,
                "average_finish": float(places.mean()),
                "low": low,
                "high": high,
                "points": float((places <= 10).mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("average_finish", ignore_index=True)
