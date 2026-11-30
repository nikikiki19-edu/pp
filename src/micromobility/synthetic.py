from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ensure_dirs, load_config, path_from_config


def generate_sources(config: dict | None = None, force: bool = False) -> dict[str, int]:
    """Create reproducible open-style demo sources.

    The project is runnable without credentials or personal data. The files mimic
    the shape of public bike-share feeds: trips, weather, station status and
    weakly structured event/incident logs.
    """
    config = config or load_config()
    ensure_dirs(config)
    source_dir = path_from_config(config, "source")
    expected = [
        source_dir / "trips.csv",
        source_dir / "weather.csv",
        source_dir / "station_status.csv",
        source_dir / "event_logs.jsonl",
    ]
    if not force and all(path.exists() for path in expected):
        counts = {}
        for path in expected[:3]:
            with path.open("r", encoding="utf-8") as handle:
                counts[path.name] = sum(1 for _ in handle) - 1
        return counts

    seed = int(config["seed"])
    rng = np.random.default_rng(seed)
    dates = pd.date_range(config["start_date"], config["end_date"], freq="D")
    districts = list(config["districts"])
    district_base = {name: value for name, value in zip(districts, [520, 330, 290, 260, 410])}
    district_stations = {name: value for name, value in zip(districts, [42, 30, 26, 24, 35])}

    weather_rows: list[dict] = []
    trip_rows: list[dict] = []
    status_rows: list[dict] = []
    event_rows: list[dict] = []
    event_id = 1

    for date in dates:
        day_of_year = int(date.dayofyear)
        seasonal_temp = 9 + 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        temp = float(seasonal_temp + rng.normal(0, 3.2))
        rain = float(max(0, rng.gamma(1.4, 2.0) - 0.8))
        wind = float(max(0, rng.normal(15, 6)))
        weather_rows.append(
            {"date": date.date().isoformat(), "temp_c": round(temp, 2), "rain_mm": round(rain, 2), "wind_kmh": round(wind, 2)}
        )
        weekend = date.dayofweek >= 5
        holiday = date.strftime("%m-%d") in {"01-01", "01-02", "01-07", "02-23", "03-08", "05-01", "05-09", "06-12", "11-04"}
        for district in districts:
            base = district_base[district]
            weekend_multiplier = 1.12 if weekend else 1.0
            holiday_multiplier = 1.10 if holiday else 1.0
            weather_multiplier = max(0.35, 1 + 0.018 * (temp - 12) - 0.055 * rain - 0.012 * max(wind - 20, 0))
            station_count = district_stations[district] + int(rng.integers(-2, 3))

            event_boost = 0.0
            # Events are deliberately recorded as text logs and later parsed by the pipeline.
            if rng.random() < 0.035:
                event_boost += rng.uniform(0.10, 0.35)
                event_type = rng.choice(["концерт", "фестиваль", "матч", "ярмарка"])
                event_rows.append(
                    {
                        "event_id": f"EV-{event_id:06d}",
                        "timestamp": f"{date.date().isoformat()}T18:00:00",
                        "district": district,
                        "text": f"В районе {district} проходит {event_type}; ожидается повышенный спрос на велосипеды.",
                    }
                )
                event_id += 1
            if rng.random() < 0.012:
                event_boost -= rng.uniform(0.08, 0.22)
                event_rows.append(
                    {
                        "event_id": f"EV-{event_id:06d}",
                        "timestamp": f"{date.date().isoformat()}T09:30:00",
                        "district": district,
                        "text": f"Инцидент: станция в районе {district} временно закрыта из-за технических работ.",
                    }
                )
                event_id += 1

            expected = base * weekend_multiplier * holiday_multiplier * weather_multiplier * (1 + event_boost)
            trips = int(max(0, rng.poisson(max(expected, 2))))
            # A few missing and extreme source observations exercise data-quality rules.
            if rng.random() < 0.0015:
                trips = np.nan
            if rng.random() < 0.0008:
                trips = int(trips * 4)
            trip_rows.append({"date": date.date().isoformat(), "district": district, "trips": trips, "source": "bike_share_daily"})

            available = int(max(0, station_count * 18 + rng.normal(0, 12)))
            closed = int(max(0, round(station_count * (0.02 if rng.random() > 0.03 else rng.uniform(0.15, 0.4)))))
            status_rows.append(
                {
                    "date": date.date().isoformat(),
                    "district": district,
                    "available_bikes": available,
                    "closed_stations": closed,
                    "station_count": station_count,
                }
            )

    pd.DataFrame(trip_rows).to_csv(source_dir / "trips.csv", index=False)
    pd.DataFrame(weather_rows).to_csv(source_dir / "weather.csv", index=False)
    pd.DataFrame(status_rows).to_csv(source_dir / "station_status.csv", index=False)
    with (source_dir / "event_logs.jsonl").open("w", encoding="utf-8") as handle:
        for row in event_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "trips.csv": len(trip_rows),
        "weather.csv": len(weather_rows),
        "station_status.csv": len(status_rows),
        "event_logs.jsonl": len(event_rows),
    }


if __name__ == "__main__":
    print(generate_sources(force=True))
