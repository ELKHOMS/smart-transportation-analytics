# Architecture

```
            UCI I-94 zip ──► volume_data.download_i94 ──► data/raw/*.csv
                                   │
  your CSV upload ──► volume_data.clean_volume (validate, dedupe hours, fix sensor values, holidays)
                                   │
                    ┌──────────────┼──────────────────┐
                    ▼              ▼                  ▼
              patterns.py     forecast.py        db.load_counts
       (profiles, peaks,   (naive / profile /     (SQL tables)
        weather, holidays,  gradient boosting,
        unusual days)       rolling back-test)

  network.segments + synthetic_observations (labelled "Demo City")
                    │
      ┌─────────────┼──────────────────┬──────────────────┐
      ▼             ▼                  ▼                  ▼
 segment_indicators  slot_profile ──► fastest_route    traveltime.train
 (TTI, PTI, delay)   (15-min medians,  (time-dependent   (GBM vs slot-median
                      p90)              Dijkstra,         baseline, time
                                        best_departure)   holdout)

  reports.py  ──► Excel + HTML       api.py (FastAPI)     cli.py     app.py (Streamlit)
```

## Data flow

1. **Load.** `load_volume()` returns the cleaned real I-94 series when the file is present or downloadable,
   otherwise a synthetic series with `source="synthetic"` and the reason. Every caller shows that source.
2. **Clean.** The source repeats an hour once per weather tag; `clean_volume` keeps one row per hour.
   Temperatures of 0 K and rainfall over 100 mm/h are set to missing. A holiday in the source is only tagged
   at midnight, so the flag is spread to the whole day. Missing hours are counted, not filled.
3. **Analyse.** All pattern functions take a DataFrame and return a DataFrame, so the app, the API, the CLI
   and the reports share one implementation.
4. **Forecast.** `backtest()` cuts the series at 4 origins a week apart and forecasts the following week
   from the data before each origin only. Lags of 1 and 2 weeks are always in the past for a 7-day horizon,
   so the model never sees the future. The forecast band comes from the back-test errors.
5. **Network.** Segments carry length, lanes, capacity and free-flow speed. Travel times come from the BPR
   function `t = t0 (1 + 0.15 (v/c)^4)` with demand shaped by time of day plus random incidents.
   Indicators follow FHWA definitions: TTI = mean / free-flow time, PTI = 95th percentile / free-flow time,
   buffer index = (p95 - mean) / mean.
6. **Routing.** `fastest_route` runs Dijkstra where the cost of a segment is its median travel time in the
   15-minute slot when you enter it, so a trip that starts at 17:30 meets later slots further on.
7. **Storage.** `db.py` defines `segments`, `observations` and `volume_counts` with SQLAlchemy. Two SQL queries
   (hourly TTI per segment, worst hours per segment with `ROW_NUMBER()`) are tested against pandas.

## Design choices

- **Honest baselines everywhere.** Each model is shown next to a simple baseline so a reader can see what it adds.
  The travel-time model does not beat its baseline on this synthetic network, and the app says so.
- **Real and synthetic never mixed silently.** The volume pages use real data; the network pages use a labelled
  synthetic network. The banner at the top of the app states both.
- **No hidden state.** Functions are pure where possible; the Streamlit app caches results but recomputes
  from the same functions the tests cover.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `TRAFFICIQ_DB` | `sqlite:///data/trafficiq.db` | SQLAlchemy URL for `load-db` and the SQL views |
