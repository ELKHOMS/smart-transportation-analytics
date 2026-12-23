"""REST API. Run: uvicorn trafficiq.api:app --reload"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query

from . import __version__
from . import forecast as fc
from . import network as net
from . import patterns as pt
from .volume_data import load_volume

app = FastAPI(title="TrafficIQ API", version=__version__)


@lru_cache(maxsize=1)
def volume():
    return load_volume()


@lru_cache(maxsize=1)
def network():
    seg = net.segments()
    obs = net.synthetic_observations()
    return seg, obs, net.slot_profile(obs)


def _hhmm(s: str) -> int:
    try:
        h, m = s.split(":")
        v = int(h) * 60 + int(m)
    except ValueError as exc:
        raise HTTPException(422, "Use HH:MM") from exc
    if not 0 <= v < 24 * 60:
        raise HTTPException(422, "Time must be between 00:00 and 23:59")
    return v


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/volume/peaks")
def peaks(day_type: str = Query("weekday", pattern="^(weekday|weekend)$")):
    df, log = volume()
    p = pt.detect_peaks(df, day_type)
    return {"data_source": log["dataset"], "periods": p["periods"], "peak_to_offpeak": p["peak_to_offpeak"],
            "profile": {int(k): float(v) for k, v in p["profile"].items()}}


@app.get("/volume/forecast")
def volume_forecast(hours: int = Query(24, ge=1, le=168)):
    df, log = volume()
    f, summary = fc.forecast(df, horizon_hours=168)
    f = f.head(hours)
    return {"data_source": log["dataset"], "backtest": summary.round(4).to_dict(orient="records"),
            "forecast": f.assign(date_time=f["date_time"].astype(str)).round(1).to_dict(orient="records")}


@app.get("/network/segments")
def segment_kpis(start_hour: int = Query(7, ge=0, le=23), end_hour: int = Query(10, ge=1, le=24)):
    if end_hour <= start_hour:
        raise HTTPException(422, "end_hour must be after start_hour")
    seg, obs, _ = network()
    ind = net.segment_indicators(obs, seg, (start_hour, end_hour))
    return {"data_source": "SYNTHETIC demo network", "network": net.network_kpis(ind),
            "segments": ind[["segment_id", "road_class", "tti", "pti", "buffer_index", "avg_speed_kmh", "level"]].round(3).to_dict(orient="records")}


@app.get("/route")
def route(origin: str, destination: str, depart: str = "08:00", day_type: str = Query("weekday", pattern="^(weekday|weekend)$")):
    seg, _, prof = network()
    try:
        r = net.fastest_route(origin.upper(), destination.upper(), seg, prof, _hhmm(depart), day_type)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"data_source": "SYNTHETIC demo network", "path": r["path"], "median_minutes": round(r["median_min"], 1),
            "p90_minutes": round(r["p90_min"], 1)}
