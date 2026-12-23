# TrafficIQ: Smart Transportation & Traffic Analytics

![tests](https://github.com/ELKHOMS/smart-transportation-analytics/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)

A transportation analytics platform that turns hourly traffic counts and road travel times into answers:
when the peaks are, how weather and holidays change traffic, what next week will look like, which road
segments are congested, and which route and departure time are fastest. It ships as a Python package with
a CLI, a REST API (FastAPI), a SQL layer and an interactive dashboard (Streamlit).

**Live demo:** https://elkhoms-traffic.streamlit.app

![Patterns](docs/screenshots/01_patterns.jpg)

## What data it uses (and what it does not)

| Part | Data | Real or synthetic |
|---|---|---|
| Volume, peaks, weather, holidays, forecasting | **Metro Interstate Traffic Volume** (UCI #492, John Hogue, CC BY 4.0): hourly westbound I-94 counts between Minneapolis and St Paul, 2012-2018, with weather and US holidays | **Real**, downloaded on first run |
| Network congestion, routing, travel-time model | "Demo City": a made-up grid of 10 junctions and 28 directed segments, 8 weeks of 15-minute travel times generated from a standard volume-delay curve (BPR) with random incidents | **Synthetic**, labelled in the app and the code |

- **No live traffic.** Nothing here is connected to a real-time feed. The I-94 data is historical (ends 2018-09-30).
  The app says this in a banner on every page.
- If the real file cannot be downloaded, the app falls back to a **labelled** synthetic volume series and says why.
- You can upload your own hourly counts (CSV with `date_time`, `traffic_volume`, optional weather columns)
  and every volume page works on them.

## Results on the real I-94 data

Same numbers in the live demo and in the CI run on GitHub:

- **40,575 hours** of counts, median **3,427 vehicles/h**, busiest hour **7,280**. 11,976 hours are missing from the
  source (mostly a gap in 2014-2015); they are reported, not filled in.
- **Weekday peaks:** AM 07:00-09:00 (busiest 07:00, 6,342 veh/h), PM 16:00-18:00 (busiest 16:00, 6,421 veh/h).
  The busiest weekday hour carries 22x the quietest.
- **Weekend peak:** midday 12:00-15:00 (busiest 13:00, 4,457 veh/h), no commuter peak.
- **Weather** (compared with dry hours at the same weekday and hour, nights excluded):
  snow -14.6% (28 hours), heavy rain -4.3% (245 hours), light rain -0.8% (1,511 hours).
  The snow figure rests on few hours, so treat it as a rough size.

**Forecasting**, rolling-origin back-test (each of the last 4 weeks forecast from the data before it):

| Method | WAPE | MAE (veh/h) |
|---|---|---|
| **Gradient boosting** (lags 1 and 2 weeks + calendar + holidays) | **5.6%** | **184** |
| Weekday-hour profile | 6.7% | 219 |
| Seasonal naive (same hour last week) | 8.8% | 289 |

The forecast page draws the next 7 days hourly with a band from the back-test errors (about 90%).

**Travel-time model** (synthetic network, last 7 days held out, 18,816 observations): gradient boosting on
time of day, day type and segment reaches MAE 12.0 s (MAPE 5.0%, 91% within 10%). The plain
"median for this segment, day type and 15-minute slot" baseline reaches MAE 12.2 s (MAPE 5.0%).
**The model is no better than the baseline here**, because the synthetic travel times follow a fixed daily
shape plus random incidents that no feature can predict. The app shows both and keeps the comparison honest.

## Features

| Area | What it does |
|---|---|
| Ingestion | Downloads the I-94 file, or takes your CSV; checks columns and values with clear messages |
| Cleaning | Removes duplicate hours (the source repeats an hour for each weather tag), 0 K temperatures and impossible rainfall become missing, holiday flag spread to the whole day, missing hours counted |
| Patterns | Weekday x hour heatmap, monthly trend, unusual days by robust z-score (holidays, storms, closures) |
| Peak hours | Peak periods = hours in the top 15% of the typical day, for weekdays and weekends separately |
| Weather & holidays | Effect of snow and rain vs dry hours at the same weekday and hour; holiday vs normal weekdays |
| Forecasting | Seasonal naive, weekday-hour profile and gradient boosting, compared by rolling-origin back-test; 7-day forecast with a band |
| Congestion | Per segment: Travel Time Index, Planning Time Index (95th percentile), buffer index, speed, vehicle-hours of delay, congestion level; network KPIs for any time window |
| Routing | Time-dependent fastest route (Dijkstra where each segment's time depends on when you enter it), median and 90th-percentile trip time, best departure time in a window |
| Travel-time estimation | Gradient boosting on the ratio to free-flow time, evaluated on a time holdout against a historical-median baseline |
| SQL | SQLite/any SQLAlchemy database: counts, segments and observations tables; SQL views for hourly TTI and the worst hours per segment (window function) |
| Reports | Excel workbook (peaks, weather, forecast, congestion) and a one-page HTML summary |
| Interfaces | Streamlit dashboard (9 tabs), FastAPI (5 endpoints), CLI |

## Screenshots

| | |
|---|---|
| ![Peak hours](docs/screenshots/02_peak_hours.jpg) | ![Weather](docs/screenshots/03_weather.jpg) |
| ![Forecast](docs/screenshots/04_forecast.jpg) | ![Network congestion](docs/screenshots/05_network.jpg) |
| ![Routes](docs/screenshots/06_routes.jpg) | |

The network page draws the demo network on a kilometre grid, with each direction offset so both are visible.
It is a made-up city, so there is no street map behind it on purpose.

## Install

```bash
git clone https://github.com/ELKHOMS/smart-transportation-analytics.git
cd smart-transportation-analytics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11 or newer. No API keys or secrets are needed.

## Usage

```bash
python -m trafficiq download            # fetch the real I-94 data
python -m trafficiq peaks               # weekday and weekend peak periods
python -m trafficiq forecast            # back-test the three methods and print the next 24 hours
python -m trafficiq route A J --depart 17:30   # fastest route on the demo network
python -m trafficiq report --out reports   # Excel + HTML report
python -m trafficiq load-db             # store counts and network data in SQLite (TRAFFICIQ_DB to change)

streamlit run app.py                    # dashboard
uvicorn trafficiq.api:app --reload      # API: /health, /volume/peaks, /volume/forecast, /network/segments, /route
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 19 tests, about 20 seconds
ruff check .
```

The tests cover the real file's quirks (duplicate hours, bad temperatures, zip with a gzip inside), input
validation, the labelled synthetic fallback, peak and weather detection on planted patterns, forecast
back-testing, congestion indicator definitions, routing (trip time equals the sum of its legs, Dijkstra finds the
optimum), the travel-time model, SQL aggregations matching pandas, reports, the API and the CLI. CI runs them on every push and also runs a
smoke test that downloads the real I-94 data and runs `peaks` and `forecast` on it.

## Project structure

```
trafficiq/
  volume_data.py   download, clean, synthetic fallback, load
  patterns.py      profiles, peaks, weather and holiday effects, unusual days, trends
  forecast.py      three forecasters, rolling-origin back-test, forecast with band
  network.py       demo network, BPR travel times, congestion indicators, routing
  traveltime.py    travel-time model and baseline
  db.py            SQLAlchemy tables and SQL aggregations
  reports.py       Excel and HTML reports
  api.py, cli.py   FastAPI app and command line
app.py             Streamlit dashboard
docs/ARCHITECTURE.md
```

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations

- One count station (I-94, one direction). Results describe that road, not a city.
- The data ends in 2018; travel patterns since then may differ.
- Weather comes from OpenWeatherMap tags in the source, which are coarse (one tag per hour).
- The road network and its travel times are synthetic. They show the method, not any real city.
- Forecasts assume next week looks like recent weeks; they cannot know about events or closures.

## Roadmap

- Connect a real road-sensor feed (for example a city open-data API) behind the same tables.
- Multi-station volume analysis and origin-destination estimates.
- Map view for real networks (GeoJSON segments).
- Probabilistic forecasts with quantile models.

## Data credit

Metro Interstate Traffic Volume, John Hogue, UCI Machine Learning Repository, 2019,
https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume, licensed CC BY 4.0.

## License

MIT
