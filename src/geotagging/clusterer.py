"""Cluster spatially duplicated detections."""

import numpy as np
from scipy.spatial import cKDTree


def cluster_detections(records: list, radius_m: float = 10.0) -> list:
    """
    Merges detections within radius_m of each other.
    Keeps the single highest-severity record per cluster.
    Never averages coordinates. Report Section III-E-2.
    """
    if not records:
        return []

    coords = np.array([[r["lat"], r["lon"]] for r in records])

    # Convert degrees to approximate metres
    coords_m = coords * np.array([
        111_320,
        111_320 * np.cos(np.radians(coords[:, 0].mean()))
    ])

    tree = cKDTree(coords_m)
    visited = [False] * len(records)
    clusters = []

    for i in range(len(records)):
        if visited[i]:
            continue
        neighbours = tree.query_ball_point(coords_m[i], r=radius_m)
        best_idx = max(neighbours, key=lambda j: records[j]["severity"]["score"])
        clusters.append(records[best_idx])
        for j in neighbours:
            visited[j] = True

    return clusters