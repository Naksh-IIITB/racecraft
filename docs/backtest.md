# Backtest on real races

**Question:** given the race as it stands at 25%, 50% or 75% distance, how well does RaceCraft forecast where each car finishes?

**Answer:** on the 2025 season, which was not used for fitting, the calibrated forecast was off by **1.65 places** on average. Assuming every car finishes where it is now was off by 1.95. The original twin, still used by the dashboard, was off by 2.12.

## Results on 2025

23 races, 64 decision points, 1,161 car forecasts. Lower is better, except for the 80% range, which should contain the result about 80% of the time.

| Forecast | Average error (places) | RPS | Result inside 80% range | Points-finish Brier score |
| --- | --- | --- | --- | --- |
| **Calibrated forecast** | **1.65** | **1.21** | 89% | **0.088** |
| Usual movement from each place, 2023–24 | 1.84 | 1.39 | 85% | 0.104 |
| Everyone holds position | 1.95 | 1.95 | does not apply | 0.140 |
| Original twin | 2.12 | 1.92 | 40% | 0.139 |

RPS, the ranked probability score, grades the whole forecast distribution and not just its middle.

| Average error by race distance | 25% | 50% | 75% |
| --- | --- | --- | --- |
| **Calibrated forecast** | **1.92** | **1.60** | 1.45 |
| Usual movement from each place | 2.22 | 2.01 | **1.32** |
| Everyone holds position | 2.45 | 2.07 | 1.37 |

**The gain is early and mid-race.** By 75% distance most stops are done, and the simple baselines are slightly better.

The calibrated forecast's advantage in average error, with a 95% interval from resampling whole races:

- against holding position: 0.30 places (0.16 to 0.44)
- against usual movement: 0.19 places (0.05 to 0.34)
- against the original twin: 0.47 places (0.34 to 0.60)

## How it was done

1. **Rebuild the race** after the decision lap: gaps, tyres, and each car's recent clean pace. A test checks that changing later laps does not change this snapshot.
2. **Simulate every car to the flag** 1,000 times.
3. **Compare** with the order on the road at the finish.

The original twin did poorly because it ignored the two-compound rule, did not close the field up under a safety car, and never retired a car. `simulation/calibrated.py` adds those three things.

Its eight parameters were chosen on 2023 and 2024 only, by random search followed by local refinement on RPS. The saved values are the defaults of `TwinParameters`.

## What to keep in mind

- **Only forecasting is tested.** What would have happened under a different strategy was never observed, so this does not show that the recommended pit calls are right.
- **2025 was not entirely unseen.** The original twin was scored on 2023 to 2025 before the new version was designed. The new version's parameters never used 2025.
- **Wet moments are left out.** Decision points where any car is on intermediate or wet tyres are skipped.
- **Race length is taken as known,** including for races that were cut short.
- **Retired cars are not scored,** although the forecast does not know in advance who will retire.
- **The finishing order is the one on the road.** Later penalties and disqualifications are not applied.
- **The ranges are slightly too wide:** they contain the result 89% of the time, not 80%.

## Reproduce it

```bash
pip install -e '.[dev]'
python -m racecraft.evaluation.backtest_history                     # a few minutes
python -m racecraft.evaluation.backtest_history --fit --trials 500  # refit as well
```

The first run downloads the lap data. Full results are saved in [`results/backtest_2025.json`](../results/backtest_2025.json).

Lap data comes from [TracingInsights](https://github.com/TracingInsights) (Apache-2.0), which is built on FastF1. It is not stored in this repository.
