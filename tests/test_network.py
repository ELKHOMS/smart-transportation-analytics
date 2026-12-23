import pandas as pd
import pytest
from fastapi.testclient import TestClient

from trafficiq import db
from trafficiq import network as net
from trafficiq import traveltime as tt
from trafficiq.reports import build_sheets, html_report, to_excel_bytes


def test_segments_geometry():
    seg = net.segments()
    assert len(seg) == 2 * len(net.LINKS) and seg["segment_id"].is_unique
    ab = seg[(seg["from_node"] == "A") & (seg["to_node"] == "B")].iloc[0]
    assert ab["length_km"] == 3 and ab["free_flow_s"] == pytest.approx(3 / 60 * 3600)


def test_indicators_definitions(network):
    seg, obs, _ = network
    one = obs[obs["segment_id"] == "S00a"]
    ind = net.segment_indicators(one, seg, None, weekdays_only=False)
    r = ind[ind["segment_id"] == "S00a"].iloc[0]
    assert r["tti"] == pytest.approx(one["travel_time_s"].mean() / r["free_flow_s"])
    assert r["pti"] == pytest.approx(one["travel_time_s"].quantile(0.95) / r["free_flow_s"])
    assert r["pti"] >= r["tti"] >= 0.9
    assert net.congestion_level(1.05) == "free flow" and net.congestion_level(1.7) == "heavy"


def test_peak_is_more_congested_than_night(network):
    seg, obs, _ = network
    peak = net.network_kpis(net.segment_indicators(obs, seg, (16, 19)))
    night = net.network_kpis(net.segment_indicators(obs, seg, (1, 4)))
    assert peak["network_tti"] > night["network_tti"] + 0.2
    assert peak["avg_speed_kmh"] < night["avg_speed_kmh"]


def test_route_time_is_sum_of_legs_and_dijkstra_is_optimal(network):
    seg, _, prof = network
    best = net.fastest_route("A", "I", seg, prof, 8 * 60)
    assert best["path"][0] == "A" and best["path"][-1] == "I"
    assert best["median_min"] == pytest.approx(sum(leg["median_s"] for leg in best["legs"]) / 60)
    for alt in (["A", "B", "C", "F", "I"], ["A", "B", "E", "H", "I"], ["A", "D", "E", "F", "I"]):
        assert best["median_min"] <= net.route_travel_time(alt, seg, prof, 8 * 60)["median_min"] + 1e-9
    with pytest.raises(ValueError):
        net.route_travel_time(["A", "I"], seg, prof, 480)
    with pytest.raises(ValueError):
        net.fastest_route("A", "Z", seg, prof, 480)


def test_rush_hour_trip_slower(network):
    seg, _, prof = network
    bd = net.best_departure("A", "J", seg, prof, (5 * 60, 22 * 60), 60)
    t = bd.set_index("depart")["median_min"]
    assert t["17:00"] > t["05:00"] * 1.2


def test_travel_time_model(network):
    seg, obs, _ = network
    m = tt.train(obs, seg)
    assert m.metrics["model"]["mape"] < 0.15
    p = m.predict(obs.head(50), seg)
    assert (p > 0).all() and len(p) == 50


def test_sql_aggregations_match_pandas(network, tmp_path):
    seg, obs, _ = network
    eng = db.make_engine(f"sqlite:///{tmp_path / 'x.db'}")
    db.load_network(eng, seg, obs)
    hourly = db.query(eng, db.HOURLY_TTI_SQL)
    d = obs[(obs["segment_id"] == "S00a") & (obs["ts"].dt.dayofweek < 5) & (obs["ts"].dt.hour == 17)]
    expected = d["travel_time_s"].mean() / seg.set_index("segment_id").loc["S00a", "free_flow_s"]
    got = hourly[(hourly["segment_id"] == "S00a") & (hourly["hour"] == 17)]["tti"].iloc[0]
    assert got == pytest.approx(expected, rel=1e-6)
    worst = db.query(eng, db.WORST_HOURS_SQL)
    assert len(worst) == len(seg) and worst["worst_tti"].is_monotonic_decreasing


def test_reports(volume, network):
    seg, obs, _ = network
    sheets = build_sheets(volume, obs, seg)
    assert {"Hourly profile", "Peaks (weekday)", "Segments PM peak"} <= set(sheets)
    assert to_excel_bytes(sheets)[:2] == b"PK"
    assert "SYNTHETIC demo network" in html_report(volume, "test", obs, seg)


@pytest.fixture()
def client(volume, network, monkeypatch):
    from trafficiq import api

    monkeypatch.setattr(api, "volume", lambda: (volume, {"dataset": "synthetic test"}))
    monkeypatch.setattr(api, "network", lambda: network)
    return TestClient(api.app)


def test_api(client):
    assert client.get("/health").status_code == 200
    peaks = client.get("/volume/peaks").json()
    assert len(peaks["periods"]) == 2 and len(peaks["profile"]) == 24
    f = client.get("/volume/forecast", params={"hours": 12}).json()
    assert len(f["forecast"]) == 12
    r = client.get("/route", params={"origin": "a", "destination": "j", "depart": "17:30"}).json()
    assert r["path"][0] == "A" and r["median_minutes"] > 0
    assert client.get("/route", params={"origin": "A", "destination": "J", "depart": "25:00"}).status_code == 422
    assert client.get("/route", params={"origin": "A", "destination": "Q"}).status_code == 422
    seg = client.get("/network/segments", params={"start_hour": 7, "end_hour": 10}).json()
    assert len(seg["segments"]) == 28
    assert client.get("/network/segments", params={"start_hour": 10, "end_hour": 7}).status_code == 422


def test_cli_route_and_db(tmp_path, monkeypatch, capsys):
    from trafficiq import cli

    assert cli.main(["route", "A", "I", "--depart", "08:00"]) == 0
    assert "->" in capsys.readouterr().out
    assert cli.main(["route", "A", "Q"]) == 1
    _ = pd  # keep import used
