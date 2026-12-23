"""TrafficIQ dashboard. Run: streamlit run app.py"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from trafficiq import forecast as fc
from trafficiq import network as net
from trafficiq import patterns as pt
from trafficiq import traveltime as tt
from trafficiq.reports import build_sheets, html_report, to_excel_bytes
from trafficiq.volume_data import VolumeDataError, clean_volume, load_volume

st.set_page_config(page_title="TrafficIQ", page_icon="🚦", layout="wide")
LEVEL_COLORS = {"free flow": "#2e7d32", "light": "#9ccc65", "moderate": "#fb8c00", "heavy": "#c62828"}


@st.cache_data(show_spinner="Loading traffic counts (first run downloads the public I-94 dataset)...")
def get_volume():
    return load_volume()


@st.cache_data
def get_network():
    seg = net.segments()
    obs = net.synthetic_observations()
    return seg, obs, net.slot_profile(obs)


@st.cache_data(show_spinner="Back-testing forecast methods...")
def get_forecast(df: pd.DataFrame):
    return fc.forecast(df)


@st.cache_resource(show_spinner="Training the travel-time model...")
def get_tt_model():
    seg, obs, _ = get_network()
    return tt.train(obs, seg)


st.title("🚦 TrafficIQ: transportation & traffic analytics")
with st.sidebar:
    st.header("Traffic counts")
    up = st.file_uploader("Use your own hourly counts (CSV with date_time, traffic_volume; optional weather columns)", type=["csv"])
volume, log = get_volume()
if up is not None:
    try:
        volume, log = clean_volume(pd.read_csv(up))
        log = {**log, "source": "upload", "dataset": f"Uploaded file {up.name}"}
    except VolumeDataError as exc:
        st.sidebar.error(str(exc))
seg, obs, prof = get_network()

if log["source"] == "real":
    st.success(f"Counts: **{log['dataset']}**. Westbound I-94 between Minneapolis and St Paul, hourly, "
               f"{log['first_hour'][:10]} to {log['last_hour'][:10]}. Historical data, not live traffic.", icon="✅")
elif log["source"] == "synthetic":
    st.warning(f"Counts: **{log['dataset']}**. The public I-94 file could not be downloaded here"
               + ", so synthetic counts are shown. Run `python -m trafficiq download` where the internet is reachable.", icon="🧪")
else:
    st.info(f"Counts: {log['dataset']}")
st.caption("Road-network travel times come from a **synthetic** demo network (a made-up city grid). No live traffic feed is connected.")

tabs = st.tabs(["Patterns", "Peak hours", "Weather & holidays", "Forecast", "Network congestion", "Routes & travel time",
                "Travel-time model", "Data quality", "Reports"])

with tabs[0]:
    c = st.columns(4)
    c[0].metric("Hours of data", f"{len(volume):,}")
    c[1].metric("Median vehicles / hour", f"{volume['traffic_volume'].median():,.0f}")
    c[2].metric("Busiest hour recorded", f"{volume['traffic_volume'].max():,.0f}")
    c[3].metric("Missing hours", f"{log['missing_hours']:,}")
    prof_tbl = pt.hourly_profile(volume)
    st.plotly_chart(px.imshow(prof_tbl, aspect="auto", color_continuous_scale="YlOrRd", labels={"x": "hour", "y": "", "color": "vehicles/h"},
                              title="Median vehicles per hour by weekday and hour").update_layout(height=380), width="stretch")
    mt = pt.monthly_trend(volume)
    st.plotly_chart(px.line(mt, x="date_time", y="avg_hourly_volume", markers=True, title="Average hourly volume by month (months with 20+ days of data)")
                    .update_layout(height=340), width="stretch")

with tabs[1]:
    left, right = st.columns(2)
    for col, day_type in ((left, "weekday"), (right, "weekend")):
        p = pt.detect_peaks(volume, day_type)
        fig = go.Figure(go.Bar(x=p["profile"].index, y=p["profile"].values, marker_color=[
            "#c62828" if v >= p["threshold"] else "#90a4ae" for v in p["profile"].values]))
        fig.add_hline(y=p["threshold"], line_dash="dot", annotation_text="peak threshold (top 15% of hours)")
        col.plotly_chart(fig.update_layout(title=f"Typical {day_type}: median vehicles per hour", xaxis_title="hour", height=360), width="stretch")
        for per in p["periods"]:
            col.write(f"**{per['label']}**: {per['start_hour']:02d}:00-{per['end_hour']:02d}:00, busiest at {per['busiest_hour']:02d}:00 "
                      f"({per['median_volume']:,.0f} vehicles/h)")
        col.caption(f"Busiest hour carries {p['peak_to_offpeak']:.0f}× the quietest hour.")

with tabs[2]:
    w = pt.weather_effect(volume)
    st.plotly_chart(px.bar(w, x="condition", y="change_pct", text_auto=".1%", title="Volume vs a dry hour at the same weekday and hour")
                    .update_layout(yaxis_tickformat=".0%", height=360), width="stretch")
    st.dataframe(w, hide_index=True)
    h = pt.holiday_effect(volume)
    if h.get("holiday_days"):
        st.metric("Weekday holidays vs normal weekdays (daily volume)", f"{h['weekday_holiday_vs_normal']:+.0%}", f"{h['holiday_days']} holiday weekdays",
                  delta_color="off")
    st.subheader("Unusual days")
    st.dataframe(pt.unusual_days(volume).round(2), hide_index=True, width="stretch")

with tabs[3]:
    f, summary = get_forecast(volume)
    st.dataframe(summary.style.format({"wape": "{:.1%}", "mae": "{:,.0f}"}), hide_index=True)
    st.caption("Rolling-origin back-test: each of the last 4 weeks is forecast from the data before it. WAPE = total absolute error ÷ total volume.")
    hist = volume[volume["date_time"] > volume["date_time"].max() - pd.Timedelta(days=14)]
    fig = go.Figure()
    fig.add_scatter(x=hist["date_time"], y=hist["traffic_volume"], name="actual", line=dict(color="#607d8b"))
    fig.add_scatter(x=f["date_time"], y=f["upper"], line=dict(width=0), showlegend=False)
    fig.add_scatter(x=f["date_time"], y=f["lower"], fill="tonexty", line=dict(width=0), name="≈90% band", fillcolor="rgba(30,136,229,0.2)")
    fig.add_scatter(x=f["date_time"], y=f["forecast"], name=f"forecast ({f['method'].iloc[0]})", line=dict(color="#1e88e5"))
    st.plotly_chart(fig.update_layout(title="Next 7 days, hourly", height=420), width="stretch")
    st.download_button("Download forecast (CSV)", f.to_csv(index=False).encode(), "volume_forecast.csv")

with tabs[4]:
    a, b = st.columns(2)
    hours = a.slider("Time window", 0, 24, (16, 19))
    weekdays = b.toggle("Weekdays only", True)
    ind = net.segment_indicators(obs, seg, hours, weekdays)
    k = net.network_kpis(ind)
    c = st.columns(5)
    c[0].metric("Travel Time Index", f"{k['network_tti']:.2f}", help="Average travel time ÷ free-flow time (1.0 = no delay)")
    c[1].metric("Planning Time Index", f"{k['network_pti']:.2f}", help="95th percentile travel time ÷ free-flow time")
    c[2].metric("Average speed", f"{k['avg_speed_kmh']:.0f} km/h")
    c[3].metric("Congested length", f"{k['share_km_congested']:.0%}", help="Share of km with TTI ≥ 1.3")
    c[4].metric("Delay (vehicle-hours/day)", f"{k['delay_vehicle_hours_per_day']:,.0f}")
    fig = go.Figure()
    for r in ind.itertuples():
        # draw the two directions side by side: shift each to its right-hand side
        vx, vy = r.x2 - r.x1, r.y2 - r.y1
        norm = (vx**2 + vy**2) ** 0.5 or 1
        dx, dy = vy / norm * 0.12, -vx / norm * 0.12
        fig.add_scatter(x=[r.x1 + dx, r.x2 + dx], y=[r.y1 + dy, r.y2 + dy], mode="lines", line=dict(width=6, color=LEVEL_COLORS[r.level]),
                        hovertext=f"{r.segment_id} {r.from_node}→{r.to_node}: TTI {r.tti:.2f}, {r.avg_speed_kmh:.0f} km/h", hoverinfo="text", showlegend=False)
    for name, (x, y) in net.NODES.items():
        fig.add_annotation(x=x, y=y, text=f"<b>{name}</b>", showarrow=False, bgcolor="white")
    for lvl, col in LEVEL_COLORS.items():
        fig.add_scatter(x=[None], y=[None], mode="lines", line=dict(color=col, width=6), name=lvl)
    st.plotly_chart(fig.update_layout(title="Congestion by segment (demo network, km grid)", height=520, xaxis_title="km", yaxis_title="km",
                                      yaxis_scaleanchor="x"), width="stretch")
    st.dataframe(ind[["segment_id", "from_node", "to_node", "road_class", "length_km", "tti", "pti", "buffer_index", "avg_speed_kmh",
                      "level", "delay_vehicle_hours_per_day"]].sort_values("tti", ascending=False).round(2), hide_index=True, width="stretch")

with tabs[5]:
    a, b, c3, d4 = st.columns(4)
    o = a.selectbox("From", list(net.NODES), 0)
    d = b.selectbox("To", list(net.NODES), list(net.NODES).index("J"))
    dep = c3.time_input("Departure", pd.Timestamp("2025-01-01 17:30").time(), step=900)
    day_type = d4.selectbox("Day", ["weekday", "weekend"])
    if o == d:
        st.info("Pick two different junctions.")
    else:
        r = net.fastest_route(o, d, seg, prof, dep.hour * 60 + dep.minute, day_type)
        c = st.columns(3)
        c[0].metric("Fastest route", " → ".join(r["path"]))
        c[1].metric("Expected travel time", f"{r['median_min']:.1f} min")
        c[2].metric("Plan for (90th percentile)", f"{r['p90_min']:.1f} min")
        st.dataframe(pd.DataFrame(r["legs"]).round(1), hide_index=True)
        bd = net.best_departure(o, d, seg, prof, (5 * 60, 22 * 60), 15, day_type)
        fig = px.line(bd, x="depart", y=["median_min", "p90_min"], markers=True, title="Travel time by departure time (fastest route at each time)")
        st.plotly_chart(fig.update_layout(height=380, yaxis_title="minutes"), width="stretch")
        st.caption("Each segment uses the expected time for the moment you reach it (time-dependent Dijkstra), so a trip that "
                   "starts before the peak but runs into it is priced correctly.")

with tabs[6]:
    m = get_tt_model()
    mt = m.metrics
    st.write(f"Test period: {mt['test_period']} ({mt['rows_test']:,} segment-intervals, never seen in training)")
    st.dataframe(pd.DataFrame({"gradient boosting": mt["model"], "baseline: same slot median": mt["baseline_slot_median"]}).T
                 .style.format({"mae_s": "{:.1f}", "mape": "{:.1%}", "within_10pct": "{:.1%}"}), width="stretch")
    st.caption("On this demo network the model only matches the simple slot-median baseline: the synthetic travel times follow a "
               "repeating daily pattern, so there is little left to learn. The comparison is kept to show that.")

with tabs[7]:
    st.json(log)

with tabs[8]:
    st.download_button("Excel report", to_excel_bytes(build_sheets(volume, obs, seg)), "traffic_report.xlsx")
    st.download_button("HTML report", html_report(volume, log["dataset"], obs, seg).encode(), "traffic_report.html", "text/html")
