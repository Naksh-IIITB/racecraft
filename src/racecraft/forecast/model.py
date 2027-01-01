"""Learned finish forecast: the chance of every car finishing in every place.

For each car and each place k the model estimates P(finish at k or better). Asking
that one question for every k gives a full distribution and keeps the order of places,
which predicting a single number or 20 unrelated classes would lose.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

NOT_FEATURES = {"driver_id", "year", "race", "fraction", "lap", "actual", "finished", "fresh_lap"}
# Each of these rises with k, so the predicted chance may only rise with them.
RISING = ("k", "k_from_position", "k_from_virtual", "k_from_sim", "k_share")


def season_weights(table: pd.DataFrame, yearly: float = 0.8) -> np.ndarray:
    """Count each season 20% less than the one after it, because the cars change."""
    return yearly ** (table.year.max() - table.year.to_numpy())


def race_groups(table: pd.DataFrame) -> list[np.ndarray]:
    """Row positions of each decision point, in the table's order."""
    keys = [c for c in ("year", "race", "fraction", "lap") if c in table]
    if not keys:
        return [np.arange(len(table))]
    return list(table.reset_index(drop=True).groupby(keys, sort=False).indices.values())


def balance(probabilities: np.ndarray, rounds: int = 30) -> np.ndarray:
    """Make every car and every place add up to one, since no two cars share a place."""
    p = np.clip(probabilities, 1e-6, None)
    for _ in range(rounds):
        p = p / p.sum(axis=0, keepdims=True)
        p = p / p.sum(axis=1, keepdims=True)
    return p


@dataclass
class FinishModel:
    max_iter: int = 450
    learning_rate: float = 0.04
    max_leaf_nodes: int = 32
    min_samples_leaf: int = 300
    l2_regularization: float = 5.0
    features: list[str] | None = None
    seeds: tuple[int, ...] = (0, 1, 2)
    columns: list[str] = field(default_factory=list)
    models: list[HistGradientBoostingClassifier] = field(default_factory=list)

    def _expand(
        self, table: pd.DataFrame, places: np.ndarray, rows: np.ndarray
    ) -> np.ndarray:
        base = table[self.columns].to_numpy(np.float32)[rows]
        part = table.iloc[rows]
        k = places.astype(np.float32)
        return np.column_stack(
            [
                base,
                k,
                k - part.position.to_numpy(np.float32),
                k - part.virtual_position.to_numpy(np.float32),
                k - part.sim_median.to_numpy(np.float32),
                k / part.field_size.to_numpy(np.float32),
            ]
        )

    def fit(self, table: pd.DataFrame, weights: np.ndarray | None = None) -> FinishModel:
        self.columns = self.features or [c for c in table if c not in NOT_FEATURES]
        # Some scikit-learn versions cannot fit a column that has no values at all.
        self.columns = [c for c in self.columns if table[c].notna().any()]
        size = table.field_size.to_numpy(int)
        rows = np.repeat(np.arange(len(table)), size - 1)
        places = np.concatenate([np.arange(1, n) for n in size])
        x = self._expand(table, places, rows)
        y = (table.actual.to_numpy()[rows] <= places).astype(int)
        w = None if weights is None else weights[rows]
        rising = [0] * len(self.columns) + [1] * len(RISING)
        self.models = [
            HistGradientBoostingClassifier(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                monotonic_cst=rising,
                max_features=0.5,
                early_stopping=False,
                random_state=seed,
            ).fit(x, y, sample_weight=w)
            for seed in self.seeds
        ]
        return self

    def predict(self, table: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """(rows, probabilities) for each decision point; probabilities are cars x places."""
        out = []
        table = table.reset_index(drop=True)
        for rows in race_groups(table):
            size = len(rows)
            car = np.repeat(rows, size - 1)
            k = np.tile(np.arange(1, size), size)
            x = self._expand(table, k, car)
            chance = np.mean([m.predict_proba(x)[:, 1] for m in self.models], axis=0)
            cdf = np.column_stack([chance.reshape(size, size - 1), np.ones(size)])
            out.append((rows, balance(np.diff(cdf, axis=1, prepend=0))))
        return out


def place_reached(cdf: np.ndarray, chance: float) -> np.ndarray:
    """The best place each car reaches with at least this chance."""
    return (cdf >= chance - 1e-9).argmax(axis=1) + 1


def score_table(
    table: pd.DataFrame, predictions: list[tuple[np.ndarray, np.ndarray]]
) -> pd.DataFrame:
    """Error measures for every car that reached the finish."""
    table = table.reset_index(drop=True)
    frames = []
    for rows, p in predictions:
        part = table.iloc[rows]
        actual = part.actual.to_numpy()
        places = np.arange(1, len(rows) + 1)
        cdf = p.cumsum(axis=1)
        happened = places[None, :] >= actual[:, None]
        low, median, high = (place_reached(cdf, q) for q in (0.1, 0.5, 0.9))
        frame = pd.DataFrame(
            {
                "race": part.year.astype(str) + " " + part.race,
                "fraction": part.fraction,
                "dry": part.sim_median.notna(),
                "abs_error": np.abs(median - actual),
                "rps": ((cdf - happened) ** 2).sum(axis=1),
                "in_80": (actual >= low) & (actual <= high),
                "width_80": high - low + 1,
                "points_brier": (p[:, :10].sum(axis=1) - (actual <= 10)) ** 2,
                "podium_brier": (p[:, :3].sum(axis=1) - (actual <= 3)) ** 2,
            }
        )
        frames.append(frame[part.finished.to_numpy()])
    return pd.concat(frames, ignore_index=True)
