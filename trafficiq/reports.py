"""Excel and HTML reports."""

from __future__ import annotations

import html
import io

import pandas as pd

from . import network as net
from . import patterns as pt


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=isinstance(df.index, pd.MultiIndex) or df.index.name is not None)
            xw.sheets[name[:31]].freeze_panes = "A2"
    return buf.getvalue()


def build_sheets(volume: pd.DataFrame, obs: pd.DataFrame, seg: pd.DataFrame) -> dict[str, pd.DataFrame]:
    peaks = pt.detect_peaks(volume)
    return {
        "Hourly profile": pt.hourly_profile(volume).round(0).rename_axis("day"),
        "Peaks (weekday)": pd.DataFrame(peaks["periods"]),
        "Weather effect": pt.weather_effect(volume).round(4),
        "Unusual days": pt.unusual_days(volume).round(2),
        "Monthly": pt.monthly_trend(volume).round(1),
        "Segments AM peak": net.segment_indicators(obs, seg, (7, 10)).round(3),
        "Segments PM peak": net.segment_indicators(obs, seg, (16, 19)).round(3),
    }


def html_report(volume: pd.DataFrame, volume_source: str, obs: pd.DataFrame, seg: pd.DataFrame) -> str:
    peaks = pt.detect_peaks(volume)
    kp = net.network_kpis(net.segment_indicators(obs, seg, (16, 19)))
    rows = "".join(f"<tr><td>{p['label']}</td><td>{p['start_hour']:02d}:00-{p['end_hour']:02d}:00</td><td>{p['busiest_hour']:02d}:00</td>"
                   f"<td>{p['median_volume']:,.0f}</td></tr>" for p in peaks["periods"])
    wx = pt.weather_effect(volume).to_html(index=False, float_format=lambda x: f"{x:+.1%}" if abs(x) < 5 else f"{x:,.0f}", border=0)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Traffic report</title>
<style>body{{font-family:system-ui,Arial;max-width:900px;margin:2rem auto}}td,th{{padding:4px 10px;border-bottom:1px solid #ddd}}</style></head>
<body><h1>Traffic analytics report</h1><p>Volume data: {html.escape(volume_source)}. Road network: SYNTHETIC demo network.</p>
<h2>Weekday peak periods</h2><table><tr><th>Peak</th><th>Period</th><th>Busiest hour</th><th>Median vehicles/hour</th></tr>{rows}</table>
<h2>Weather effect (vs dry hours at the same weekday and hour)</h2>{wx}
<h2>Network in the PM peak (16:00-19:00)</h2><ul><li>Travel Time Index {kp['network_tti']:.2f}</li>
<li>Planning Time Index {kp['network_pti']:.2f}</li><li>Average speed {kp['avg_speed_kmh']:.1f} km/h</li>
<li>Congested length {kp['share_km_congested']:.0%}</li></ul>
<p style="color:#666;font-size:12px">Historical data. No live traffic feed is connected.</p></body></html>"""
