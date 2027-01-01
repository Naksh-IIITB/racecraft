# Data sources and attribution

Raw lap data is downloaded into a local folder that Git ignores. The repository includes one derived table, `data/season_2026.parquet`. It holds RaceCraft's forecasts with the gaps, tyres and results they were made from, taken from TracingInsights.

| Source | Used for | Scope |
|---|---|---|
| [TracingInsights](https://github.com/TracingInsights) | training and testing the finish forecast: lap times, gaps, tyres, stops, flags and weather | 2019 to 2026. Apache-2.0, built on FastF1. |
| [OpenF1](https://openf1.org/docs/) | sessions, laps, stints, pit stops, race-control events | Historical data from 2023 onward; use filtered API requests and cache responses. |
| [FastF1](https://github.com/theOehrly/Fast-F1/tree/main/docs) | timing, tyre data, weather, track status, optional telemetry | Timing and telemetry are generally available from 2018 onward. Requires the optional project extra. |
| [Jolpica-F1](https://github.com/jolpica/jolpica-f1/tree/main/docs) | historical results, grids, constructors, standings | Use a descriptive User-Agent and respect its terms/rate limits. |

Each public result must name the source and retrieval date. Data licensing and availability may change; check the primary documentation before a public deployment.
