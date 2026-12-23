"""Hourly traffic volume: the real Metro Interstate (I-94) dataset, or a labelled synthetic stand-in.

Real data: hourly westbound traffic volume on Interstate 94 at a Minnesota DOT
automatic traffic recorder between Minneapolis and St Paul, Oct 2012 - Sep 2018,
with hourly weather (OpenWeatherMap) and US holidays. Source: UCI Machine Learning
Repository, dataset 492, licence CC BY 4.0.
"""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import I94_CACHE, I94_URL

COLUMNS = ["holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main", "weather_description", "date_time", "traffic_volume"]


class VolumeDataError(ValueError):
    pass


def download_i94(dest: Path = I94_CACHE, url: str = I94_URL, timeout: int = 60) -> Path:
    """Download the UCI zip once and keep the CSV inside it."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next((n for n in zf.namelist() if n.lower().endswith((".csv", ".csv.gz"))), None)
        if name is None:
            raise VolumeDataError("The downloaded archive has no CSV file.")
        raw = zf.read(name)
    if name.lower().endswith(".gz"):
        raw = gzip.decompress(raw)
    dest.write_bytes(raw)
    return dest


def clean_volume(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and clean the I-94 style table. Returns one row per hour and a cleaning log.

    Known problems in the public file, handled here:
    - several rows for the same hour (one per weather condition): kept once, the
      weather conditions joined;
    - a few temperatures of 0 K and one rainfall of ~9,800 mm/h: set to missing;
    - gaps of hours and of many months (2014-2015): left as gaps, never filled with zeros.
    """
    missing = [c for c in ("date_time", "traffic_volume") if c not in df.columns]
    if missing:
        raise VolumeDataError(f"Missing columns: {', '.join(missing)}")
    d = df.copy()
    d["date_time"] = pd.to_datetime(d["date_time"], errors="coerce")
    d["traffic_volume"] = pd.to_numeric(d["traffic_volume"], errors="coerce")
    log = {"rows_in": int(len(d))}
    bad = d["date_time"].isna() | d["traffic_volume"].isna() | (d["traffic_volume"] < 0)
    log["rows_invalid"] = int(bad.sum())
    d = d[~bad]
    for c in ("temp", "rain_1h", "snow_1h", "clouds_all"):
        if c not in d:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    log["temp_zero_kelvin"] = int((d["temp"] <= 0).sum())
    d.loc[d["temp"] <= 0, "temp"] = np.nan
    log["rain_outliers"] = int((d["rain_1h"] > 100).sum())
    d.loc[d["rain_1h"] > 100, "rain_1h"] = np.nan
    if "holiday" not in d:
        d["holiday"] = "None"
    d["holiday"] = d["holiday"].fillna("None").astype(str)
    for c in ("weather_main", "weather_description"):
        if c not in d:
            d[c] = "Unknown"
    d = d.sort_values("date_time")
    agg = d.groupby("date_time").agg(
        traffic_volume=("traffic_volume", "first"), holiday=("holiday", "first"), temp=("temp", "mean"),
        rain_1h=("rain_1h", "max"), snow_1h=("snow_1h", "max"), clouds_all=("clouds_all", "mean"),
        weather_main=("weather_main", lambda s: "/".join(sorted(set(map(str, s))))),
    )
    log["duplicate_hours_merged"] = int(len(d) - len(agg))
    agg = agg.reset_index()
    agg["temp_c"] = agg["temp"] - 273.15
    # holiday is only filled at midnight in the source; spread it to the whole day
    day = agg["date_time"].dt.normalize()
    hol_days = set(day[agg["holiday"] != "None"])
    agg["is_holiday"] = day.isin(hol_days)
    full = pd.date_range(agg["date_time"].min(), agg["date_time"].max(), freq="h")
    log["missing_hours"] = int(len(full) - len(agg))
    log["rows_out"] = int(len(agg))
    log["first_hour"], log["last_hour"] = str(agg["date_time"].min()), str(agg["date_time"].max())
    return agg.drop(columns=["temp"]), log


def synthetic_volume(start: str = "2016-01-01", weeks: int = 104, seed: int = 3) -> pd.DataFrame:
    """SYNTHETIC hourly volumes in the I-94 schema (for tests and offline use only).
    Weekday double peak, weekend single peak, seasonality, weather and holiday effects."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=weeks * 7 * 24, freq="h")
    h, dow, doy = idx.hour.to_numpy(), idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()
    weekday = (np.exp(-((h - 7.5) ** 2) / 3) * 5200 + np.exp(-((h - 16.5) ** 2) / 4) * 5000
               + np.clip(np.sin((h - 5) / 18 * np.pi), 0, None) * 3800 + 300)
    weekend = np.clip(np.sin((h - 7) / 16 * np.pi), 0, None) * 4200 + 350
    base = np.where(dow < 5, weekday, weekend) * (1 + 0.06 * np.sin(2 * np.pi * (doy - 120) / 365))
    temp_k = 280 + 15 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 3, len(idx))
    rain = np.where(rng.random(len(idx)) < 0.06, rng.gamma(1.5, 1.2, len(idx)), 0.0)
    snow = np.where((temp_k < 271) & (rng.random(len(idx)) < 0.08), rng.gamma(1.2, 0.3, len(idx)), 0.0)
    vol = base * (1 - 0.03 * np.minimum(rain, 5)) * (1 - 0.25 * (snow > 0)) * rng.lognormal(0, 0.06, len(idx))
    days = pd.Series(idx.normalize())
    holidays = {pd.Timestamp(f"{y}-{md}") for y in (2016, 2017, 2018) for md in ("01-01", "07-04", "12-25", "11-24")}
    is_hol = days.isin(holidays).to_numpy()
    vol = np.where(is_hol, vol * 0.55, vol)
    weather = np.where(snow > 0, "Snow", np.where(rain > 0, "Rain", np.where(rng.random(len(idx)) < 0.4, "Clouds", "Clear")))
    df = pd.DataFrame({
        "holiday": np.where(is_hol & (h == 0), "Synthetic Holiday", "None"), "temp": temp_k.round(2), "rain_1h": rain.round(2),
        "snow_1h": snow.round(2), "clouds_all": rng.integers(0, 100, len(idx)), "weather_main": weather,
        "weather_description": weather, "date_time": idx.strftime("%Y-%m-%d %H:%M:%S"), "traffic_volume": vol.round().astype(int),
    })
    # problems found in the real file, so the cleaning step has something to do
    df.loc[rng.choice(len(df), 5, replace=False), "temp"] = 0.0
    df = df.drop(index=rng.choice(len(df), 40, replace=False))
    dup = df.sample(30, random_state=seed).assign(weather_main="Mist")
    return pd.concat([df, dup]).sort_values("date_time").reset_index(drop=True)


def load_volume(prefer_real: bool = True, allow_download: bool = True) -> tuple[pd.DataFrame, dict]:
    """Real I-94 data when available (cached or downloadable), otherwise synthetic. The log says which."""
    if prefer_real:
        try:
            if not I94_CACHE.exists() and allow_download:
                download_i94()
            if I94_CACHE.exists():
                clean, log = clean_volume(pd.read_csv(I94_CACHE))
                return clean, {**log, "source": "real", "dataset": "Metro Interstate Traffic Volume (I-94), UCI #492, CC BY 4.0"}
        except Exception as exc:  # noqa: BLE001 - fall back and say why
            clean, log = clean_volume(synthetic_volume())
            return clean, {**log, "source": "synthetic", "dataset": "SYNTHETIC (real data unavailable)", "fallback_reason": str(exc)[:200]}
    clean, log = clean_volume(synthetic_volume())
    return clean, {**log, "source": "synthetic", "dataset": "SYNTHETIC hourly volumes"}
