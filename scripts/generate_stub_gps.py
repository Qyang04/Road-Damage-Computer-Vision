"""Generate the Day 0 synthetic GPS CSV fixture."""

from __future__ import annotations

import csv
from pathlib import Path


def generate_synthetic_gps_log(
    output_csv: str = "data/stub_gps/drive_stub.csv",
    duration_s: int = 30,
    hz: float = 1.0,
    start_lat: float = 3.1390,
    start_lon: float = 101.6869,
) -> None:
    """Create a simple deterministic GPS trace for integration smoke tests."""

    n_points = int(duration_s * hz)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as gps_file:
        writer = csv.writer(gps_file)
        writer.writerow(["timestamp_ms", "latitude", "longitude", "altitude_m", "speed_kmh"])

        for point_idx in range(n_points):
            timestamp_ms = int(point_idx * (1000 / hz))
            latitude = start_lat + point_idx * 0.00001
            longitude = start_lon + point_idx * 0.000012
            writer.writerow(
                [
                    timestamp_ms,
                    round(latitude, 6),
                    round(longitude, 6),
                    42.0,
                    15.0,
                ]
            )

    print(f"[ok] Synthetic GPS log: {n_points} points -> {output_path}")


if __name__ == "__main__":
    generate_synthetic_gps_log()
