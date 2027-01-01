# RaceCraft

**Forecasts how a Formula 1 race will finish, from any point in the race.** It combines a race simulator with a machine learning model trained on seven seasons, and shows how sure it is about every car.

[Try it in your browser](https://naksh-iiitb.github.io/naksh-sharma-portfolio/#racecraft), or run the full dashboard below.

![The RaceCraft dashboard replaying the 2026 Italian Grand Prix](docs/dashboard.png)

## How accurate is it?

I trained it on 2019 to 2025, froze it, and then tested it once on the 2026 season. That was 23 races it had never seen, under new car rules.

| Average error, in places | All | At 25% distance | At 50% | At 75% |
| --- | --- | --- | --- | --- |
| **RaceCraft** | **1.45** | **1.75** | **1.48** | **1.11** |
| Usual movement from each place | 1.72 | 2.27 | 1.68 | 1.22 |
| Everyone stays where they are | 1.83 | 2.50 | 1.80 | 1.19 |

Its forecast was within two places for 86% of cars. [Method, full results and limits](docs/backtest.md).

## What you can do with it

- **Replay any 2026 race.** Pick a lap, see the forecast for every car, then reveal what really happened.
- **Try a pit stop.** Compare stopping now, later or not at all for any car.
- **Use your own timing data** from a CSV file or, on a Mac, a screenshot.

## Run it

Needs Python 3.10 or newer. The 2026 forecasts are included, so nothing else has to be downloaded.

```bash
git clone https://github.com/Naksh-IIITB/racecraft.git && cd racecraft
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
streamlit run app/streamlit_app.py
```

Run the tests with `pytest`. To repeat the 2026 test from scratch, which downloads the lap data and takes several minutes:

```bash
python -m racecraft.evaluation.season_test --test 2026
```

## How it works

1. **Rebuild the race** as it stood after a given lap: gaps, pace, tyres, stops, flags and weather.
2. **Simulate it to the flag** hundreds of times, with pit stops, safety cars and retirements.
3. **Learn from real races.** A gradient-boosted model takes the race state, the simulation and recent form, and estimates each car's chance of finishing in each place.
4. **Make the forecast consistent,** so that no two cars are given the same place.

Pit stop comparisons use the simulator alone. They can't be checked against history, because nobody knows how a race would have gone with a different stop.

## Where things are

| Folder | Contents |
| --- | --- |
| `app/` | The dashboard |
| `src/racecraft/forecast/` | The learned forecast, its inputs and the pit stop comparison |
| `src/racecraft/simulation/` | The race simulators |
| `src/racecraft/evaluation/` | Tests against real races |
| `results/` | Saved scores |
| `docs/` | [Accuracy](docs/backtest.md), [method](docs/methodology.md), [model cards](docs/model_cards.md) and [data sources](docs/data_sources.md) |

## Credits

Lap data comes from [TracingInsights](https://github.com/TracingInsights) (Apache-2.0), built on [FastF1](https://github.com/theOehrly/Fast-F1). RaceCraft is a student project and is not affiliated with Formula 1.
