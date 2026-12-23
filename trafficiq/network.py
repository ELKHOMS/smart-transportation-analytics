"""Road network travel times: SYNTHETIC demo network, congestion indicators, routes.

The demo network is a made-up 10-junction city grid ("Demo City"); it is not a real
place. Travel times are generated with the standard BPR volume-delay function
t = t0 · (1 + 0.15 · (v / c)^4) from synthetic demand plus random incidents, so they
behave like probe-vehicle data. You can load real segment data in the same format.
"""

from __future__ import annotations

import heapq

import numpy as np
import pandas as pd

NODES = {  # junction: (x_km, y_km) on a local grid
    "A": (0, 0), "B": (3, 0), "C": (6, 0), "D": (0, 3), "E": (3, 3), "F": (6, 3), "G": (0, 6), "H": (3, 6), "I": (6, 6), "J": (9, 3),
}
LINKS = [  # from, to, free-flow km/h, lanes, road class
    ("A", "B", 60, 2, "arterial"), ("B", "C", 60, 2, "arterial"), ("D", "E", 50, 2, "arterial"), ("E", "F", 50, 2, "arterial"),
    ("G", "H", 60, 2, "arterial"), ("H", "I", 60, 2, "arterial"), ("A", "D", 80, 3, "expressway"), ("D", "G", 80, 3, "expressway"),
    ("B", "E", 40, 1, "local"), ("E", "H", 40, 1, "local"), ("C", "F", 70, 2, "arterial"), ("F", "I", 70, 2, "arterial"),
    ("F", "J", 90, 3, "expressway"), ("C", "J", 50, 1, "local"),
]
CAPACITY_PER_LANE = 1800  # vehicles per hour


def segments() -> pd.DataFrame:
    rows = []
    for i, (a, b, ff, lanes, cls) in enumerate(LINKS):
        for direction, (u, v) in enumerate(((a, b), (b, a))):
            (x1, y1), (x2, y2) = NODES[u], NODES[v]
            length = float(np.hypot(x2 - x1, y2 - y1))
            rows.append({"segment_id": f"S{i:02d}{'ab'[direction]}", "from_node": u, "to_node": v, "road_class": cls,
                         "length_km": length, "free_flow_kmh": ff, "lanes": lanes, "capacity_vph": lanes * CAPACITY_PER_LANE,
                         "free_flow_s": length / ff * 3600, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return pd.DataFrame(rows)


def synthetic_observations(days: int = 56, start: str = "2025-10-06", seed: int = 21, step_min: int = 15) -> pd.DataFrame:
    """SYNTHETIC 15-minute travel times and volumes per segment."""
    rng = np.random.default_rng(seed)
    seg = segments()
    idx = pd.date_range(start, periods=days * 24 * 60 // step_min, freq=f"{step_min}min")
    h = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    weekend = idx.dayofweek.to_numpy() >= 5
    out = []
    for s in seg.itertuples():
        inbound = s.to_node in ("E", "F", "B")  # flows toward the centre peak in the morning
        am = np.exp(-((h - 8.0) ** 2) / 1.2) * (1.0 if inbound else 0.55)
        pm = np.exp(-((h - 17.5) ** 2) / 1.8) * (0.55 if inbound else 1.0)
        midday = np.clip(np.sin((h - 6) / 15 * np.pi), 0, None) * 0.45
        load = np.where(weekend, 0.6 * midday + 0.1, am + pm + midday + 0.08)
        scale = {"expressway": 1.25, "arterial": 1.3, "local": 1.2}[s.road_class] * rng.uniform(0.8, 1.15)
        vc = np.clip(load * scale * rng.lognormal(0, 0.08, len(idx)), 0.02, None)
        tt = s.free_flow_s * (1 + 0.15 * vc**4) * rng.lognormal(0, 0.05, len(idx))
        # incidents: a few random events that add delay for 30-120 minutes
        for _ in range(rng.poisson(days / 10)):
            k = rng.integers(len(idx))
            tt[k:k + rng.integers(2, 9)] *= rng.uniform(1.5, 3.0)
        out.append(pd.DataFrame({"segment_id": s.segment_id, "ts": idx, "travel_time_s": tt.round(1),
                                 "volume_vph": np.round(vc * s.capacity_vph * rng.lognormal(0, 0.05, len(idx)))}))
    return pd.concat(out, ignore_index=True)


LEVELS = [(1.1, "free flow"), (1.3, "light"), (1.6, "moderate"), (np.inf, "heavy")]


def congestion_level(tti: float) -> str:
    return next(name for limit, name in LEVELS if tti < limit)


def segment_indicators(obs: pd.DataFrame, seg: pd.DataFrame, hours: tuple[int, int] | None = None, weekdays_only: bool = True) -> pd.DataFrame:
    """Per segment: Travel Time Index (mean / free flow), Planning Time Index (95th pct / free flow),
    Buffer Index ((95th - mean) / mean), average speed, vehicle-hours of delay per day."""
    d = obs.merge(seg[["segment_id", "free_flow_s", "length_km"]], on="segment_id")
    if weekdays_only:
        d = d[d["ts"].dt.dayofweek < 5]
    if hours:
        d = d[(d["ts"].dt.hour >= hours[0]) & (d["ts"].dt.hour < hours[1])]
    ts = pd.Series(np.sort(obs["ts"].unique()))
    step_h = ts.diff().dropna().mode().iloc[0].total_seconds() / 3600 if len(ts) > 1 else 0.25
    d["delay_vh"] = d["volume_vph"] * step_h * np.clip(d["travel_time_s"] - d["free_flow_s"], 0, None) / 3600
    g = d.groupby("segment_id")
    out = pd.DataFrame({
        "mean_tt_s": g["travel_time_s"].mean(), "p95_tt_s": g["travel_time_s"].quantile(0.95),
        "free_flow_s": g["free_flow_s"].first(), "length_km": g["length_km"].first(),
        "delay_vehicle_hours_per_day": g["delay_vh"].sum() / d["ts"].dt.normalize().nunique(),
    })
    out["tti"] = out["mean_tt_s"] / out["free_flow_s"]
    out["pti"] = out["p95_tt_s"] / out["free_flow_s"]
    out["buffer_index"] = (out["p95_tt_s"] - out["mean_tt_s"]) / out["mean_tt_s"]
    out["avg_speed_kmh"] = out["length_km"] / out["mean_tt_s"] * 3600
    out["level"] = out["tti"].map(congestion_level)
    return seg.merge(out.drop(columns=["free_flow_s", "length_km"]).reset_index(), on="segment_id")


def network_kpis(ind: pd.DataFrame) -> dict:
    w = ind["length_km"]
    return {
        "network_tti": float(np.average(ind["tti"], weights=w)),
        "network_pti": float(np.average(ind["pti"], weights=w)),
        "avg_speed_kmh": float(w.sum() / (ind["mean_tt_s"].sum() / 3600)),
        "share_km_congested": float(w[ind["tti"] >= 1.3].sum() / w.sum()),
        "delay_vehicle_hours_per_day": float(ind["delay_vehicle_hours_per_day"].sum()),
    }


def slot_profile(obs: pd.DataFrame, step_min: int = 15) -> pd.DataFrame:
    """Median and 90th percentile travel time per segment, day type and time slot."""
    d = obs.copy()
    d["day_type"] = np.where(d["ts"].dt.dayofweek >= 5, "weekend", "weekday")
    d["slot"] = (d["ts"].dt.hour * 60 + d["ts"].dt.minute) // step_min
    return d.groupby(["segment_id", "day_type", "slot"])["travel_time_s"].agg(median="median", p90=lambda s: s.quantile(0.9)).reset_index()


def _lookup(profile: pd.DataFrame):
    return {(r.segment_id, r.day_type, r.slot): (r.median, r.p90) for r in profile.itertuples()}


def route_travel_time(path: list[str], seg: pd.DataFrame, profile: pd.DataFrame, depart_minute: int, day_type: str = "weekday",
                      step_min: int = 15) -> dict:
    """Time-dependent travel time along a node path: each segment uses the expected time for
    the moment you reach it, not the moment you left home."""
    look = _lookup(profile)
    by_nodes = seg.set_index(["from_node", "to_node"])["segment_id"]
    t, t90, legs = float(depart_minute * 60), float(depart_minute * 60), []
    for u, v in zip(path[:-1], path[1:], strict=True):
        if (u, v) not in by_nodes.index:
            raise ValueError(f"No road from {u} to {v}")
        sid = by_nodes[(u, v)]
        slot = int(t // 60 // step_min) % (24 * 60 // step_min)
        med, p90 = look[(sid, day_type, slot)]
        legs.append({"segment_id": sid, "from": u, "to": v, "enter_min": t / 60, "median_s": med, "p90_s": p90})
        t += med
        t90 += p90
    return {"path": path, "median_min": (t - depart_minute * 60) / 60, "p90_min": (t90 - depart_minute * 60) / 60, "legs": legs}


def fastest_route(origin: str, dest: str, seg: pd.DataFrame, profile: pd.DataFrame, depart_minute: int,
                  day_type: str = "weekday", step_min: int = 15) -> dict:
    """Time-dependent Dijkstra on median travel times (FIFO network, so Dijkstra is exact)."""
    if origin not in NODES or dest not in NODES:
        raise ValueError("Unknown junction")
    look = _lookup(profile)
    out_links: dict[str, list] = {}
    for r in seg.itertuples():
        out_links.setdefault(r.from_node, []).append((r.to_node, r.segment_id))
    start = depart_minute * 60.0
    best = {origin: start}
    prev: dict[str, str] = {}
    heap = [(start, origin)]
    while heap:
        t, u = heapq.heappop(heap)
        if u == dest:
            break
        if t > best.get(u, np.inf):
            continue
        for v, sid in out_links.get(u, []):
            slot = int(t // 60 // step_min) % (24 * 60 // step_min)
            nt = t + look[(sid, day_type, slot)][0]
            if nt < best.get(v, np.inf):
                best[v], prev[v] = nt, u
                heapq.heappush(heap, (nt, v))
    if dest not in best:
        raise ValueError("No route")
    path = [dest]
    while path[-1] != origin:
        path.append(prev[path[-1]])
    path.reverse()
    return route_travel_time(path, seg, profile, depart_minute, day_type, step_min)


def best_departure(origin: str, dest: str, seg: pd.DataFrame, profile: pd.DataFrame, window: tuple[int, int] = (6 * 60, 10 * 60),
                   step: int = 15, day_type: str = "weekday") -> pd.DataFrame:
    rows = []
    for m in range(window[0], window[1] + 1, step):
        r = fastest_route(origin, dest, seg, profile, m, day_type)
        rows.append({"depart": f"{m // 60:02d}:{m % 60:02d}", "depart_minute": m, "median_min": r["median_min"],
                     "p90_min": r["p90_min"], "path": "→".join(r["path"])})
    return pd.DataFrame(rows)
