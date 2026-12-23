"""Traffic volume patterns: profiles, peak hours, weather and holiday effects, unusual days."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    t = d["date_time"]
    d["hour"], d["dow"], d["month"], d["year"] = t.dt.hour, t.dt.dayofweek, t.dt.month, t.dt.year
    d["day_type"] = np.where(d.get("is_holiday", False), "holiday", np.where(d["dow"] >= 5, "weekend", "weekday"))
    return d


def hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Median volume for each weekday × hour (holidays excluded)."""
    d = add_calendar(df)
    d = d[d["day_type"] != "holiday"]
    p = d.pivot_table(index="dow", columns="hour", values="traffic_volume", aggfunc="median")
    p.index = [DAYS[i] for i in p.index]
    return p


def detect_peaks(df: pd.DataFrame, day_type: str = "weekday", threshold_quantile: float = 0.85) -> dict:
    """Peak hours of the typical day.

    A peak hour is one whose median volume is in the top 15% of that day's hours. Peaks are
    grouped into periods (consecutive hours) and each period's busiest hour is reported."""
    d = add_calendar(df)
    d = d[d["day_type"] == day_type]
    prof = d.groupby("hour")["traffic_volume"].median().reindex(range(24))
    cut = prof.quantile(threshold_quantile)
    hot = prof[prof >= cut].index.tolist()
    periods, cur = [], []
    for h in hot:
        if cur and h != cur[-1] + 1:
            periods.append(cur)
            cur = []
        cur.append(h)
    if cur:
        periods.append(cur)
    out = []
    for p in periods:
        top = int(prof.loc[p].idxmax())
        out.append({"start_hour": p[0], "end_hour": p[-1] + 1, "busiest_hour": top, "median_volume": float(prof.loc[top]),
                    "label": "AM peak" if top < 11 else ("midday peak" if top < 15 else "PM peak")})
    return {"day_type": day_type, "threshold": float(cut), "profile": prof, "periods": out,
            "peak_to_offpeak": float(prof.max() / prof.min()) if prof.min() > 0 else float("nan")}


def weather_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Volume change by weather, compared with dry hours at the same weekday and hour.

    Comparing like-for-like hours matters: rain is more common at some hours, and a raw
    average would mix the weather effect with the time-of-day effect."""
    d = add_calendar(df)
    d = d[d["day_type"] != "holiday"].copy()
    d["condition"] = np.select(
        [d["snow_1h"].fillna(0) > 0, d["rain_1h"].fillna(0) >= 2.5, d["rain_1h"].fillna(0) > 0],
        ["snow", "heavy rain (≥2.5 mm/h)", "light rain"], default="dry")
    base = d[d["condition"] == "dry"].groupby(["dow", "hour"])["traffic_volume"].median().rename("dry_median")
    d = d.join(base, on=["dow", "hour"])
    d = d[d["dry_median"] > 500]  # ratios at night are noisy
    d["ratio"] = d["traffic_volume"] / d["dry_median"]
    out = d.groupby("condition").agg(hours=("ratio", "size"), median_ratio=("ratio", "median"))
    out["change_pct"] = out["median_ratio"] - 1
    return out.drop(columns="median_ratio").reset_index().sort_values("change_pct")


def holiday_effect(df: pd.DataFrame) -> dict:
    d = add_calendar(df)
    daily = d.groupby(d["date_time"].dt.normalize()).agg(volume=("traffic_volume", "sum"), hours=("traffic_volume", "size"),
                                                         holiday=("is_holiday", "max"), dow=("dow", "first"))
    daily = daily[daily["hours"] >= 22]
    wd = daily[daily["dow"] < 5]
    if wd["holiday"].sum() == 0:
        return {"holiday_days": 0}
    return {"holiday_days": int(wd["holiday"].sum()), "weekday_holiday_vs_normal": float(wd[wd["holiday"]]["volume"].median() / wd[~wd["holiday"]]["volume"].median() - 1)}


def unusual_days(df: pd.DataFrame, z: float = 3.0) -> pd.DataFrame:
    """Days whose total volume is far from the usual total for that weekday (robust z-score)."""
    d = add_calendar(df)
    daily = d.groupby(d["date_time"].dt.normalize()).agg(volume=("traffic_volume", "sum"), hours=("traffic_volume", "size"),
                                                         dow=("dow", "first"), holiday=("is_holiday", "max"))
    daily = daily[daily["hours"] >= 22]
    med = daily.groupby("dow")["volume"].transform("median")
    mad = daily.groupby("dow")["volume"].transform(lambda s: (s - s.median()).abs().median()) * 1.4826
    daily["robust_z"] = (daily["volume"] - med) / mad.replace(0, np.nan)
    daily["expected"] = med
    out = daily[daily["robust_z"].abs() >= z].copy()
    out["direction"] = np.where(out["robust_z"] < 0, "low", "high")
    return out.rename_axis("day").reset_index().sort_values("robust_z")


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    d = df.set_index("date_time")["traffic_volume"]
    m = d.resample("MS").agg(["mean", "count"])
    m = m[m["count"] >= 24 * 20]  # months with at least 20 days of data
    return m.rename(columns={"mean": "avg_hourly_volume", "count": "hours"}).reset_index()
