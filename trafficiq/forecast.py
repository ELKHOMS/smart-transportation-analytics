"""Hourly volume forecasting with a rolling-origin back-test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

METHODS = ("seasonal_naive", "profile", "gradient_boosting")


def _regular(df: pd.DataFrame) -> pd.Series:
    s = df.set_index("date_time")["traffic_volume"].astype(float)
    return s.asfreq("h")  # gaps stay NaN


def _features(index: pd.DatetimeIndex, series: pd.Series, holidays: set) -> pd.DataFrame:
    X = pd.DataFrame(index=index)
    X["hour"], X["dow"], X["month"] = index.hour, index.dayofweek, index.month
    X["holiday"] = index.normalize().isin(holidays).astype(int)
    X["lag_168"] = series.reindex(index - pd.Timedelta(hours=168)).to_numpy()
    X["lag_336"] = series.reindex(index - pd.Timedelta(hours=336)).to_numpy()
    return X


def _predict(train: pd.Series, horizon_index: pd.DatetimeIndex, method: str, holidays: set) -> np.ndarray:
    if method == "seasonal_naive":
        return train.reindex(horizon_index - pd.Timedelta(hours=168)).ffill().fillna(train.median()).to_numpy()
    if method == "profile":
        recent = train.iloc[-24 * 7 * 8:].dropna()
        prof = recent.groupby([recent.index.dayofweek, recent.index.hour]).median()
        return np.array([prof.get((t.dayofweek, t.hour), recent.median()) for t in horizon_index])
    if method == "gradient_boosting":
        hist = train.dropna()
        X = _features(hist.index, train, holidays)
        ok = X[["lag_168", "lag_336"]].notna().all(axis=1)
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)
        model.fit(X[ok], hist[ok])
        # lags further than the horizon are known; for a 7-day horizon lag_168 points into the training data
        Xf = _features(horizon_index, train, holidays)
        return np.clip(model.predict(Xf), 0, None)
    raise ValueError(f"Unknown method '{method}'")


def wape(a, p) -> float:
    a, p = np.asarray(a, float), np.asarray(p, float)
    m = ~np.isnan(a)
    return float(np.abs(a[m] - p[m]).sum() / np.abs(a[m]).sum())


def backtest(df: pd.DataFrame, folds: int = 4, horizon_hours: int = 168, methods=METHODS) -> pd.DataFrame:
    """Rolling origin: forecast week 1, then week 2 with week 1 known, ... over the last `folds` weeks."""
    s = _regular(df)
    holidays = set(df.loc[df.get("is_holiday", pd.Series(False, index=df.index)).astype(bool), "date_time"].dt.normalize())
    end = s.index[-1]
    rows = []
    for k in range(folds, 0, -1):
        cut = end - pd.Timedelta(hours=horizon_hours * k)
        train, test = s[s.index <= cut], s[(s.index > cut) & (s.index <= cut + pd.Timedelta(hours=horizon_hours))]
        if train.dropna().shape[0] < 24 * 7 * 6 or test.dropna().empty:
            continue
        for m in methods:
            p = _predict(train, test.index, m, holidays)
            ok = ~np.isnan(test.to_numpy())
            rows.append({"fold_start": cut + pd.Timedelta(hours=1), "method": m, "wape": wape(test, p),
                         "mae": float(np.abs(test.to_numpy()[ok] - p[ok]).mean())})
    if not rows:
        raise ValueError("Not enough history for a back-test (need 6+ weeks before the test weeks).")
    res = pd.DataFrame(rows)
    return res


def forecast(df: pd.DataFrame, horizon_hours: int = 168, method: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    bt = backtest(df)
    summary = bt.groupby("method")[["wape", "mae"]].mean().sort_values("wape")
    chosen = method or summary.index[0]
    s = _regular(df)
    holidays = set(df.loc[df["is_holiday"].astype(bool), "date_time"].dt.normalize()) if "is_holiday" in df else set()
    idx = pd.date_range(s.index[-1] + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")
    pred = _predict(s, idx, chosen, holidays)
    err = bt[bt["method"] == chosen]["mae"].mean()
    fc = pd.DataFrame({"date_time": idx, "forecast": pred, "lower": np.clip(pred - 1.645 * 1.25 * err, 0, None),
                       "upper": pred + 1.645 * 1.25 * err, "method": chosen})
    return fc, summary.reset_index()
