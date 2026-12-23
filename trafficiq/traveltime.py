"""Segment travel-time estimation, evaluated on the last week (time holdout)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def _X(obs: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    d = obs[["segment_id", "ts"]].merge(seg[["segment_id", "free_flow_s", "length_km", "lanes", "road_class"]], on="segment_id", how="left")
    X = pd.DataFrame({
        "segment": d["segment_id"].astype("category").cat.codes,
        "road_class": d["road_class"].map({"local": 0, "arterial": 1, "expressway": 2}),
        "free_flow_s": d["free_flow_s"], "length_km": d["length_km"], "lanes": d["lanes"],
        "time_of_day": d["ts"].dt.hour + d["ts"].dt.minute / 60, "dow": d["ts"].dt.dayofweek,
        "weekend": (d["ts"].dt.dayofweek >= 5).astype(int),
    })
    return X


@dataclass
class TravelTimeModel:
    model: HistGradientBoostingRegressor
    segment_codes: dict
    metrics: dict

    def predict(self, obs_like: pd.DataFrame, seg: pd.DataFrame) -> np.ndarray:
        X = _X(obs_like, seg)
        X["segment"] = obs_like["segment_id"].map(self.segment_codes).fillna(-1).to_numpy()
        # model predicts the ratio to free-flow time, which transfers across segment lengths
        return np.exp(self.model.predict(X)) * X["free_flow_s"].to_numpy()


def train(obs: pd.DataFrame, seg: pd.DataFrame, test_days: int = 7) -> TravelTimeModel:
    cut = obs["ts"].max().normalize() - pd.Timedelta(days=test_days - 1)
    tr, te = obs[obs["ts"] < cut], obs[obs["ts"] >= cut]
    if tr.empty or te.empty:
        raise ValueError("Not enough days for a time holdout.")
    codes = {s: i for i, s in enumerate(sorted(obs["segment_id"].unique()))}

    def frame(d):
        X = _X(d, seg)
        X["segment"] = d["segment_id"].map(codes).to_numpy()
        return X

    Xtr, Xte = frame(tr), frame(te)
    ytr = np.log(tr["travel_time_s"].to_numpy() / Xtr["free_flow_s"].to_numpy())
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, categorical_features=[0], random_state=0).fit(Xtr, ytr)
    pred = np.exp(model.predict(Xte)) * Xte["free_flow_s"].to_numpy()
    # baseline: historical median for the same segment, day type and 15-minute slot
    key = lambda d: (d["segment_id"] + "|" + np.where(d["ts"].dt.dayofweek >= 5, "we", "wd") + "|"  # noqa: E731
                     + ((d["ts"].dt.hour * 60 + d["ts"].dt.minute) // 15).astype(str))
    hist = tr.groupby(key(tr))["travel_time_s"].median()
    base = key(te).map(hist).to_numpy()
    y = te["travel_time_s"].to_numpy()

    def m(p):
        return {"mae_s": float(np.mean(np.abs(y - p))), "mape": float(np.mean(np.abs(y - p) / y)),
                "within_10pct": float(np.mean(np.abs(y - p) / y <= 0.10))}

    metrics = {"test_period": f"{cut:%Y-%m-%d} to {obs['ts'].max():%Y-%m-%d}", "rows_test": int(len(te)),
               "model": m(pred), "baseline_slot_median": m(base)}
    return TravelTimeModel(model, codes, metrics)
