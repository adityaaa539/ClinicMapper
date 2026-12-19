"""Tests for haversine and neighbour helpers."""

import numpy as np
import pytest

from utils.geo import count_within_km, haversine_km, haversine_matrix, nearest_distance_km

DELHI = (28.6139, 77.2090)
MUMBAI = (19.0760, 72.8777)


def test_haversine_zero_distance() -> None:
    assert haversine_km(*DELHI, *DELHI) == pytest.approx(0.0)


def test_haversine_delhi_mumbai() -> None:
    # Published great-circle distance is ~1,150 km.
    assert haversine_km(*DELHI, *MUMBAI) == pytest.approx(1150, rel=0.01)


def test_haversine_symmetric() -> None:
    assert haversine_km(*DELHI, *MUMBAI) == pytest.approx(haversine_km(*MUMBAI, *DELHI))


def test_one_degree_latitude_is_about_111_km() -> None:
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.2, abs=0.2)


def test_matrix_matches_scalar() -> None:
    m = haversine_matrix(np.array([DELHI[0]]), np.array([DELHI[1]]), np.array([MUMBAI[0]]), np.array([MUMBAI[1]]))
    assert m.shape == (1, 1)
    assert m[0, 0] == pytest.approx(haversine_km(*DELHI, *MUMBAI))


def test_nearest_distance_no_sites_is_inf() -> None:
    d = nearest_distance_km(np.array([1.0]), np.array([1.0]), np.array([]), np.array([]))
    assert np.isinf(d[0])


def test_count_within_excludes_self() -> None:
    lats = np.array([0.0, 0.0, 0.0])
    lons = np.array([0.0, 0.01, 1.0])  # 0 and 1 are ~1.1 km apart, 2 is far
    counts = count_within_km(lats, lons, lats, lons, 3.0, exclude_self=np.array([True, True, True]))
    assert counts.tolist() == [1, 1, 0]
