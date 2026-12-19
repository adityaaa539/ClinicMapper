"""Geographic helpers: haversine distances, nearest-site and neighbour counts."""

from __future__ import annotations

import math

import numpy as np

from utils.constants import EARTH_RADIUS_KM


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in kilometres between two points.

    Args:
        lat1, lon1: First point in decimal degrees.
        lat2, lon2: Second point in decimal degrees.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, a)))


def haversine_matrix(
    lats_a: np.ndarray, lons_a: np.ndarray, lats_b: np.ndarray, lons_b: np.ndarray
) -> np.ndarray:
    """Vectorised haversine: distances (km) from every point in A to every point in B.

    Returns an array of shape ``(len(A), len(B))``.
    """
    la = np.radians(np.asarray(lats_a, dtype=float))[:, None]
    lo = np.radians(np.asarray(lons_a, dtype=float))[:, None]
    lb = np.radians(np.asarray(lats_b, dtype=float))[None, :]
    lob = np.radians(np.asarray(lons_b, dtype=float))[None, :]
    a = np.sin((lb - la) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin((lob - lo) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def nearest_distance_km(
    lats: np.ndarray, lons: np.ndarray, site_lats: np.ndarray, site_lons: np.ndarray
) -> np.ndarray:
    """Distance from each point to its nearest site. ``inf`` when there are no sites."""
    lats = np.asarray(lats, dtype=float)
    if len(site_lats) == 0:
        return np.full(len(lats), np.inf)
    return haversine_matrix(lats, lons, site_lats, site_lons).min(axis=1)


def count_within_km(
    lats: np.ndarray,
    lons: np.ndarray,
    ref_lats: np.ndarray,
    ref_lons: np.ndarray,
    radius_km: float,
    exclude_self: np.ndarray | None = None,
) -> np.ndarray:
    """Count reference points within ``radius_km`` of each point.

    Args:
        lats, lons: Points to count around.
        ref_lats, ref_lons: Reference points that are counted.
        radius_km: Search radius.
        exclude_self: Optional boolean mask (len == len(lats)); where True the
            point is itself one of the reference points and is subtracted once.
    """
    lats = np.asarray(lats, dtype=float)
    if len(ref_lats) == 0 or len(lats) == 0:
        return np.zeros(len(lats), dtype=int)
    counts = (haversine_matrix(lats, lons, ref_lats, ref_lons) <= radius_km).sum(axis=1)
    if exclude_self is not None:
        counts = counts - np.asarray(exclude_self, dtype=int)
    return np.clip(counts, 0, None).astype(int)
