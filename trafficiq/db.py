"""Relational storage and SQL aggregations for counts and travel-time observations."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, create_engine, insert, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Segment(Base):
    __tablename__ = "segments"
    segment_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    from_node: Mapped[str] = mapped_column(String(20))
    to_node: Mapped[str] = mapped_column(String(20))
    road_class: Mapped[str] = mapped_column(String(20))
    length_km: Mapped[float] = mapped_column(Float)
    free_flow_kmh: Mapped[float] = mapped_column(Float)
    lanes: Mapped[int] = mapped_column(Integer)
    capacity_vph: Mapped[float] = mapped_column(Float)
    free_flow_s: Mapped[float] = mapped_column(Float)
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)


class Observation(Base):
    __tablename__ = "observations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    segment_id: Mapped[str] = mapped_column(ForeignKey("segments.segment_id"), index=True)
    ts: Mapped[object] = mapped_column(DateTime, index=True)
    travel_time_s: Mapped[float] = mapped_column(Float)
    volume_vph: Mapped[float] = mapped_column(Float)


class VolumeCount(Base):
    __tablename__ = "volume_counts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    station: Mapped[str] = mapped_column(String(60), index=True)
    date_time: Mapped[object] = mapped_column(DateTime, index=True)
    traffic_volume: Mapped[float] = mapped_column(Float)
    temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    rain_1h: Mapped[float | None] = mapped_column(Float, nullable=True)
    snow_1h: Mapped[float | None] = mapped_column(Float, nullable=True)
    weather_main: Mapped[str | None] = mapped_column(String(80), nullable=True)
    is_holiday: Mapped[bool] = mapped_column(default=False)


def make_engine(url: str):
    eng = create_engine(url, future=True)
    Base.metadata.create_all(eng)
    return eng


def _records(df: pd.DataFrame) -> list[dict]:
    df = df.astype(object).where(df.notna(), None)
    return df.to_dict(orient="records")


def load_network(eng, seg: pd.DataFrame, obs: pd.DataFrame) -> None:
    with eng.begin() as c:
        c.execute(Observation.__table__.delete())
        c.execute(Segment.__table__.delete())
        c.execute(insert(Segment), _records(seg[[col.name for col in Segment.__table__.columns]]))
        o = obs[["segment_id", "ts", "travel_time_s", "volume_vph"]].copy()
        o["ts"] = o["ts"].dt.to_pydatetime()
        c.execute(insert(Observation), _records(o))


def load_counts(eng, df: pd.DataFrame, station: str) -> None:
    cols = ["date_time", "traffic_volume", "temp_c", "rain_1h", "snow_1h", "weather_main", "is_holiday"]
    d = df[cols].copy()
    d["date_time"] = d["date_time"].dt.to_pydatetime()
    d["station"] = station
    with eng.begin() as c:
        c.execute(VolumeCount.__table__.delete().where(VolumeCount.station == station))
        c.execute(insert(VolumeCount), _records(d))


HOURLY_TTI_SQL = """
SELECT o.segment_id,
       CAST(strftime('%H', o.ts) AS INTEGER)            AS hour,
       AVG(o.travel_time_s) / s.free_flow_s              AS tti,
       AVG(s.length_km / o.travel_time_s * 3600.0)       AS avg_speed_kmh,
       COUNT(*)                                          AS observations
FROM observations o
JOIN segments s ON s.segment_id = o.segment_id
WHERE CAST(strftime('%w', o.ts) AS INTEGER) BETWEEN 1 AND 5      -- Monday..Friday
GROUP BY o.segment_id, hour
ORDER BY o.segment_id, hour
"""

WORST_HOURS_SQL = """
WITH hourly AS (
    SELECT o.segment_id, CAST(strftime('%H', o.ts) AS INTEGER) AS hour,
           AVG(o.travel_time_s) / s.free_flow_s AS tti
    FROM observations o JOIN segments s ON s.segment_id = o.segment_id
    WHERE CAST(strftime('%w', o.ts) AS INTEGER) BETWEEN 1 AND 5
    GROUP BY o.segment_id, hour
), ranked AS (
    SELECT segment_id, hour, tti,
           ROW_NUMBER() OVER (PARTITION BY segment_id ORDER BY tti DESC) AS rn
    FROM hourly
)
SELECT segment_id, hour AS worst_hour, ROUND(tti, 3) AS worst_tti
FROM ranked WHERE rn = 1 ORDER BY worst_tti DESC
"""


def query(eng, sql: str) -> pd.DataFrame:
    with eng.connect() as c:
        return pd.read_sql(text(sql), c)
