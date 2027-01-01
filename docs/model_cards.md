# Model cards

## FinishModel

**Purpose:** the chance of each running car finishing in each place, after any lap from 10% to 90% of the race.

**Model:** three averaged histogram gradient boosting classifiers on an ordinal target, followed by balancing across cars. See [the method](methodology.md).

**Training data:** 152 races from 2019 to 2025, each at 11 points, which gives about 31,000 car situations.

**Result:** 1.45 places of average error on the unseen 2026 season. See [the full test](backtest.md).

**Limitations:** it knows nothing about penalties under investigation, car damage, team orders or tyre sets left. New drivers and teams start with no form. It forecasts what usually follows a situation, so it can't say what a different strategy would have done.

## PaceModel

**Purpose:** estimate the next clean lap time conditional on the state known after the prior lap.

**Baseline:** CPU-friendly histogram gradient boosting quantile regression, with tyre age, race progress, and rolling pre-decision lap median.

**Metrics:** rolling-season MAE/RMSE, per-circuit error, and interval coverage after training p10/p50/p90 variants.

**Limitations:** fuel mass, setup, component state, wind, red flags, and unobserved traffic are not fully identified from public timing data.

## SafetyCarModel

**Purpose:** calibrated probability of a VSC/safety-car-related neutralisation in the next five laps.

**Baseline:** calibrated histogram-gradient-boosted classifier. Report Brier score and calibration curve; do not report raw accuracy as the principal metric for rare events.

**Limitations:** public race-control labels are sparse, track-specific samples are limited, and causality is not implied.
