"""Tests for weight normalisation, scoring and tiers."""

import pandas as pd
import pytest

from utils.clean import clean
from utils.constants import COMP_PROXIMITY, COMPONENTS, DEFAULT_WEIGHTS
from utils.score import assign_tiers, effective_weights, normalize_weights, score_facilities


def test_weights_sum_to_one() -> None:
    w = normalize_weights({"specialty_fit": 50, "size": 10, "reachability": 20, "proximity": 5, "cluster_density": 15})
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["specialty_fit"] == pytest.approx(0.5)


def test_all_zero_weights_become_equal() -> None:
    w = normalize_weights({c: 0 for c in COMPONENTS})
    assert all(v == pytest.approx(1 / len(COMPONENTS)) for v in w.values())


def test_negative_weights_are_clipped() -> None:
    w = normalize_weights({"specialty_fit": -10, "size": 10})
    assert w["specialty_fit"] == 0 and w["size"] == pytest.approx(1.0)


def test_proximity_dropped_without_sites() -> None:
    w = effective_weights(DEFAULT_WEIGHTS, has_sites=False)
    assert w[COMP_PROXIMITY] == 0
    assert sum(w.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("n, a, b", [(10, 2, 3), (100, 20, 30), (1, 1, 0), (7, 2, 2)])
def test_tier_shares(n: int, a: int, b: int) -> None:
    tiers = assign_tiers(pd.Series(range(n), dtype=float))
    assert (tiers == "A").sum() == a
    assert (tiers == "B").sum() == b
    assert (tiers == "C").sum() == n - a - b


def test_tiers_follow_score_order() -> None:
    tiers = assign_tiers(pd.Series([10.0, 90.0, 50.0, 70.0, 30.0]))
    assert tiers.tolist() == ["C", "A", "B", "B", "C"]


def _facilities() -> pd.DataFrame:
    return clean(
        pd.DataFrame(
            {
                "name": ["Mind Clinic", "Neuro Centre", "City Hospital", "Dr. Rao Clinic"],
                "lat": [26.90, 26.905, 26.91, 27.00],
                "lon": [75.80, 75.805, 75.80, 75.90],
                "phone": ["1", "", "3", ""],
                "website": ["x", "", "", ""],
                "speciality_raw": [None, None, None, None],
                "amenity": ["clinic", "clinic", "hospital", "doctors"],
                "healthcare": [None] * 4,
                "beds": [None, None, "200", None],
                "address": [""] * 4,
                "operator": [""] * 4,
                "area": ["X"] * 4,
            }
        )
    )


def test_score_in_range_and_contributions_add_up() -> None:
    sites = pd.DataFrame({"name": ["s"], "lat": [26.9], "lon": [75.8]})
    out = score_facilities(_facilities(), DEFAULT_WEIGHTS, sites)
    assert out["score"].between(0, 100).all()
    contrib = out[[f"contrib_{c}" for c in COMPONENTS]].sum(axis=1)
    assert (contrib.round(1) - out["score"]).abs().max() < 0.06
    assert out["score"].is_monotonic_decreasing
    assert out["rank"].tolist() == [1, 2, 3, 4]


def test_specialty_clinic_outranks_general_practice() -> None:
    out = score_facilities(_facilities(), DEFAULT_WEIGHTS, pd.DataFrame())
    assert out.iloc[0]["category"] in {"psychiatry", "neurology"}
    assert out.iloc[-1]["name"] == "Dr. Rao Clinic"


def test_perfect_facility_scores_100() -> None:
    weights = {c: (100 if c == "specialty_fit" else 0) for c in COMPONENTS}
    out = score_facilities(_facilities(), weights, pd.DataFrame())
    assert out.iloc[0]["score"] == pytest.approx(100.0)
