"""Interpolate GPS coordinates for video frames."""

import numpy as np
import pandas as pd

def interpolate_gps(gps_df: pd.DataFrame, frame_timestamp_ms: float) -> tuple:
    """
    Linearly interpolates lat/lon for a given frame timestamp.
    Clamps to nearest endpoint if timestamp is outside the GPS log range.
    Report Section III-E-1.
    """
    ts = gps_df["timestamp_ms"].values
    lat = gps_df["latitude"].values
    lon = gps_df["longitude"].values

    frame_ts = float(np.clip(frame_timestamp_ms, ts[0], ts[-1]))

    interp_lat = float(np.interp(frame_ts, ts, lat))
    interp_lon = float(np.interp(frame_ts, ts, lon))

    return interp_lat, interp_lon