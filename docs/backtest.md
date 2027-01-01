# How accurate is RaceCraft?

**On the 2026 season, it was off by 1.45 places on average.** Assuming every car finishes where it is was off by 1.83. The model was trained on 2019 to 2025 and frozen before the 2026 data was opened.

## The 2026 test

23 races, each forecast at 25%, 50% and 75% distance: 1,248 car forecasts. Lower is better, except for the two shares.

| | RaceCraft | Usual movement | Everyone holds place |
| --- | --- | --- | --- |
| Average error (places) | **1.45** | 1.72 | 1.83 |
| Within two places | **86%** | 78% | 76% |
| RPS, which grades the whole forecast | **1.12** | 1.33 | 1.83 |
| Points-finish Brier score | **0.076** | 0.092 | 0.122 |
| Podium Brier score | **0.053** | 0.066 | 0.086 |
| Result inside the 80% range | 88% | 89% | does not apply |

"Usual movement" moves each car by as much as cars near its place moved in the training seasons.

RaceCraft's advantage in average error, with 95% intervals from resampling whole races:

- against holding place: **0.38 places** (0.29 to 0.48)
- against usual movement: **0.27 places** (0.16 to 0.39)
- against its own simulator, in dry conditions: **0.15 places** (0.08 to 0.23)

Average error by race distance:

| | 25% | 50% | 75% |
| --- | --- | --- | --- |
| **RaceCraft** | **1.75** | **1.48** | **1.11** |
| Usual movement | 2.27 | 1.68 | 1.22 |
| Everyone holds place | 2.50 | 1.80 | 1.19 |

Holding place is hard to beat late in a race. At 75% distance it names the exact finishing place slightly more often than RaceCraft (47% against 46%), but its misses are bigger.

## Why the test is fair

- **Frozen first.** Commit `e400b43` holds the final model. The 2026 result was added after it, and the model has not changed since.
- **Chosen on the past.** Every design choice was judged by training on earlier seasons and predicting 2023, 2024 or 2025. Those scores are in [`validation_2023_2025.json`](../results/validation_2023_2025.json).
- **No look-ahead.** A test changes everything after the decision lap and checks that the inputs stay identical. Form and track history come only from earlier races.

## What helped

Average error over 2023 to 2025, in dry conditions, while developing:

| Version | Average error |
| --- | --- |
| Simulator alone | about 1.6 |
| First learned model | 1.37 |
| Without driver and team form | 1.41 |
| Without the simulator's output | 1.38 |
| With comparisons to the cars ahead and behind | 1.36 |

The learned model does most of the work, and the simulator's output adds very little to it. The simulator is still needed for comparing pit stops, which a model trained on what happened can't do.

## What to keep in mind

- **Pit stop advice is untested.** Nobody can observe how a race would have gone with a different stop.
- **Race length is taken as known,** including for races that were cut short.
- **Cars that retire are not scored,** although the forecast doesn't know who will retire.
- **The order is the one on the road,** before penalties and disqualifications.
- **A lapped car is described on its own lap,** which it completes slightly later than the leader does.
- **The 80% ranges are a little wide:** they held the result 88% of the time.
- **The simulator's settings were fitted on 2023 and 2024,** so its development scores for those two seasons are slightly flattering. This does not affect 2026.

## Repeat it

```bash
pip install -e '.[dev]'
python -m racecraft.evaluation.season_test --test 2026
```

Full results: [`season_2026.json`](../results/season_2026.json).

## The earlier version

RaceCraft's first calibrated simulator was fitted on 2023 and 2024 and tested on dry 2025 races. It averaged 1.65 places of error, against 1.95 for holding place. Those results are in [`backtest_2025.json`](../results/backtest_2025.json) and can be repeated with `python -m racecraft.evaluation.backtest_history`.
