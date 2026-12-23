"""python -m trafficiq <command>"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="trafficiq")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="Download the real I-94 volume data from UCI")
    sub.add_parser("peaks", help="Weekday and weekend peak periods")
    sub.add_parser("forecast", help="Back-test and next-24h forecast")
    r = sub.add_parser("route", help="Fastest route on the demo network")
    r.add_argument("origin")
    r.add_argument("destination")
    r.add_argument("--depart", default="08:00")
    rep = sub.add_parser("report", help="Excel + HTML report")
    rep.add_argument("--out", type=Path, default=Path("reports"))
    sub.add_parser("load-db", help="Store counts and network observations in the database")
    a = p.parse_args(argv)
    try:
        from . import network as net
        from .volume_data import download_i94, load_volume

        if a.cmd == "download":
            print(f"Saved {download_i94()}")
            return 0
        if a.cmd == "route":
            seg, obs = net.segments(), net.synthetic_observations()
            h, m = map(int, a.depart.split(":"))
            res = net.fastest_route(a.origin.upper(), a.destination.upper(), seg, net.slot_profile(obs), h * 60 + m)
            print(f"{' -> '.join(res['path'])}: median {res['median_min']:.1f} min, 90th percentile {res['p90_min']:.1f} min (synthetic network)")
            return 0
        vol, log = load_volume()
        print(f"Volume data: {log['dataset']}", file=sys.stderr)
        if a.cmd == "peaks":
            from .patterns import detect_peaks

            for dt in ("weekday", "weekend"):
                print(dt, json.dumps(detect_peaks(vol, dt)["periods"]))
        elif a.cmd == "forecast":
            from .forecast import forecast

            f, summary = forecast(vol)
            print(summary.round(4).to_string(index=False))
            print(f.head(24).round({"forecast": 0, "lower": 0, "upper": 0}).to_string(index=False))
        elif a.cmd == "report":
            from .reports import build_sheets, html_report, to_excel_bytes

            seg, obs = net.segments(), net.synthetic_observations()
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / "traffic_report.xlsx").write_bytes(to_excel_bytes(build_sheets(vol, obs, seg)))
            (a.out / "traffic_report.html").write_text(html_report(vol, log["dataset"], obs, seg), encoding="utf-8")
            print(f"Wrote reports to {a.out}")
        elif a.cmd == "load-db":
            from .config import DB_URL
            from .db import load_counts, load_network, make_engine

            eng = make_engine(DB_URL)
            load_network(eng, net.segments(), net.synthetic_observations())
            load_counts(eng, vol, "I-94 ATR 301" if log["source"] == "real" else "synthetic")
            print(f"Loaded into {DB_URL}")
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
