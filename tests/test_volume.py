import gzip
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from trafficiq import forecast as fc
from trafficiq import patterns as pt
from trafficiq import volume_data as vd

I94_SAMPLE = """holiday,temp,rain_1h,snow_1h,clouds_all,weather_main,weather_description,date_time,traffic_volume
None,288.28,0.0,0.0,40,Clouds,scattered clouds,2012-10-02 09:00:00,5545
None,289.36,0.0,0.0,75,Clouds,broken clouds,2012-10-02 10:00:00,4516
None,289.36,0.0,0.0,75,Mist,mist,2012-10-02 10:00:00,4516
None,0.0,9831.3,0.0,90,Rain,heavy rain,2012-10-02 11:00:00,4767
Columbus Day,273.08,0.0,0.0,20,Clouds,few clouds,2012-10-08 00:00:00,455
None,273.08,0.0,0.0,20,Clouds,few clouds,2012-10-08 08:00:00,4000
"""


def test_clean_handles_real_file_quirks():
    clean, log = vd.clean_volume(pd.read_csv(io.StringIO(I94_SAMPLE)))
    assert log["duplicate_hours_merged"] == 1 and log["temp_zero_kelvin"] == 1 and log["rain_outliers"] == 1
    assert len(clean) == 5
    row10 = clean[clean["date_time"] == pd.Timestamp("2012-10-02 10:00")].iloc[0]
    assert row10["traffic_volume"] == 4516 and row10["weather_main"] == "Clouds/Mist"
    assert np.isnan(clean.iloc[2]["temp_c"]) and np.isnan(clean.iloc[2]["rain_1h"])
    # holiday is spread from midnight to the whole day
    assert clean[clean["date_time"].dt.day == 8]["is_holiday"].all()
    assert log["missing_hours"] > 100  # the 6-day gap is reported, not filled


def test_clean_rejects_bad_input():
    with pytest.raises(vd.VolumeDataError, match="traffic_volume"):
        vd.clean_volume(pd.DataFrame({"date_time": ["2020-01-01"]}))
    out, log = vd.clean_volume(pd.DataFrame({"date_time": ["2020-01-01 00:00", "bad"], "traffic_volume": [10, 5]}))
    assert log["rows_invalid"] == 1 and len(out) == 1


def test_download_reads_zip_with_gz_inside(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Metro_Interstate_Traffic_Volume.csv.gz", gzip.compress(I94_SAMPLE.encode()))

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=60: Resp(buf.getvalue()))
    dest = vd.download_i94(tmp_path / "i94.csv")
    assert pd.read_csv(dest).shape == (6, 9)


def test_load_volume_falls_back_to_labelled_synthetic(monkeypatch, tmp_path):
    monkeypatch.setattr(vd, "I94_CACHE", tmp_path / "missing.csv")
    monkeypatch.setattr(vd, "download_i94", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    df, log = vd.load_volume()
    assert log["source"] == "synthetic" and "offline" in log["fallback_reason"] and len(df) > 1000


def test_peaks_found_where_planted(volume):
    wd = pt.detect_peaks(volume, "weekday")
    labels = {p["label"]: p for p in wd["periods"]}
    assert "AM peak" in labels and "PM peak" in labels
    assert 7 <= labels["AM peak"]["busiest_hour"] <= 8 and 15 <= labels["PM peak"]["busiest_hour"] <= 17
    we = pt.detect_peaks(volume, "weekend")
    assert all(p["label"] != "AM peak" for p in we["periods"])  # no commuter morning peak at weekends


def test_weather_and_holiday_effects_have_right_sign(volume):
    w = pt.weather_effect(volume).set_index("condition")
    assert w.loc["dry", "change_pct"] == 0
    assert w.loc["snow", "change_pct"] < w.loc["heavy rain (≥2.5 mm/h)", "change_pct"] < 0
    h = pt.holiday_effect(volume)
    assert h["weekday_holiday_vs_normal"] < -0.3


def test_unusual_days_are_the_holidays(volume):
    u = pt.unusual_days(volume)
    assert len(u) >= 1 and u["holiday"].all() and (u["direction"] == "low").all()


def test_profile_shape(volume):
    p = pt.hourly_profile(volume)
    assert p.shape == (7, 24) and p.loc["Mon", 8] > p.loc["Mon", 3]


def test_forecast_backtest_and_output(volume):
    bt = fc.backtest(volume, folds=2)
    assert set(bt["method"]) == set(fc.METHODS) and (bt["wape"] > 0).all()
    f, summary = fc.forecast(volume)
    assert len(f) == 168 and (f["lower"] <= f["forecast"]).all() and (f["forecast"] <= f["upper"]).all()
    assert f["date_time"].iloc[0] == volume["date_time"].max() + pd.Timedelta(hours=1)
    best = summary.iloc[0]
    naive = summary.set_index("method").loc["seasonal_naive", "wape"]
    assert best["wape"] <= naive
    with pytest.raises(ValueError):
        fc.backtest(volume.head(24 * 20))
