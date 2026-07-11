"""Parse dashcam GPS logs."""

import pandas as pd

def parse_gps_log(csv_path: str) -> pd.DataFrame:
    """
    Reads a GPS CSV log and returns a sorted DataFrame.
    Required columns: timestamp_ms, latitude, longitude.
    """
    df = pd.read_csv(csv_path)
    required = {"timestamp_ms", "latitude", "longitude"}
    missing = required - set(df.columns)
    assert not missing, f"GPS log missing columns: {missing}"
    return df.sort_values("timestamp_ms").reset_index(drop=True)