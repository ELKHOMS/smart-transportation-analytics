from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SAMPLE_DIR = DATA_DIR / "sample"
DB_URL = os.environ.get("TRAFFICIQ_DB", f"sqlite:///{(DATA_DIR / 'trafficiq.db').as_posix()}")

# UCI Machine Learning Repository, dataset 492, CC BY 4.0
I94_URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
I94_CACHE = RAW_DIR / "metro_interstate_traffic_volume.csv"
