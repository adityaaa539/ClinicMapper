"""Tests for category inference and de-duplication."""

import pandas as pd
import pytest

from utils.clean import categorize, category_from_name, clean, deduplicate, drop_unusable, normalize_name, parse_beds
from utils.constants import (
    CAT_DEADDICTION,
    CAT_GENERAL,
    CAT_MULTISPECIALTY,
    CAT_NEUROLOGY,
    CAT_OTHER,
    CAT_PSYCHIATRY,
    CATEGORY_SOURCE_INFERRED,
    CATEGORY_SOURCE_TAGGED,
)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Shanti Psychiatric Centre", CAT_PSYCHIATRY),
        ("Mind Care Clinic", CAT_PSYCHIATRY),
        ("Manas Hospital", CAT_PSYCHIATRY),
        ("City Neuro Hospital", CAT_NEUROLOGY),
        ("Navjeevan De-Addiction Centre", CAT_DEADDICTION),
        ("Nasha Mukti Kendra", CAT_DEADDICTION),
        ("Hope Rehab Centre", CAT_DEADDICTION),
        ("Sunrise Multispeciality Hospital", CAT_MULTISPECIALTY),
        ("Sharma Nursing Home", CAT_MULTISPECIALTY),
        ("Dr. Gupta's Clinic", CAT_GENERAL),
        ("Krishna Medicals", None),
    ],
)
def test_category_from_name(name: str, expected: str | None) -> None:
    assert category_from_name(name) == expected


def test_physio_rehab_is_not_deaddiction() -> None:
    assert category_from_name("Physio Rehab Centre") != CAT_DEADDICTION


def test_mind_needs_word_boundary() -> None:
    assert category_from_name("Mindtree Office") is None


def test_tag_beats_name() -> None:
    assert categorize("Apollo Clinic", "psychiatry", "clinic", None) == (CAT_PSYCHIATRY, CATEGORY_SOURCE_TAGGED)


def test_target_name_beats_generic_hospital_tag() -> None:
    assert categorize("City Neuro Hospital", None, "hospital", None) == (CAT_NEUROLOGY, CATEGORY_SOURCE_INFERRED)


def test_hospital_tag_is_multispecialty_tagged() -> None:
    assert categorize("Fortis", None, "hospital", None) == (CAT_MULTISPECIALTY, CATEGORY_SOURCE_TAGGED)


def test_untagged_unknown_is_other_inferred() -> None:
    assert categorize("Krishna Medicals", None, None, None) == (CAT_OTHER, CATEGORY_SOURCE_INFERRED)


def test_normalize_name() -> None:
    assert normalize_name("  Dr. Rao's  CLINIC!! ") == "dr rao s clinic"


def test_drop_unusable_removes_missing_name_and_coords() -> None:
    df = pd.DataFrame({"name": ["A", "", None, "D"], "lat": [1.0, 1.0, 1.0, None], "lon": [1.0, 1.0, 1.0, 1.0]})
    assert drop_unusable(df)["name"].tolist() == ["A"]


def test_deduplicate_by_name_and_rounded_coords() -> None:
    df = pd.DataFrame(
        {
            "name": ["Asha Clinic", "ASHA CLINIC.", "Asha Clinic", "Other Clinic"],
            "lat": [26.91201, 26.91204, 26.95, 26.91201],
            "lon": [75.80001, 75.80003, 75.80, 75.80001],
            "phone": [None, "123", None, None],
        }
    )
    out = deduplicate(df)
    assert len(out) == 3  # first two collapse; far-away namesake and different name stay
    assert "123" in out["phone"].tolist()  # the more complete duplicate is kept


def test_parse_beds() -> None:
    assert parse_beds("120") == 120
    assert parse_beds("100-150") == 125
    assert pd.isna(parse_beds(None))


def test_clean_empty_frame() -> None:
    df = pd.DataFrame(columns=["name", "lat", "lon", "speciality_raw", "amenity", "healthcare",
                               "beds", "phone", "website", "address", "operator", "area"])
    out = clean(df)
    assert out.empty and "category" in out.columns


def test_addiction_tag_beats_psychiatry_tag() -> None:
    assert categorize("Sukoon Kendra", "psychiatry;addiction", "clinic", None)[0] == CAT_DEADDICTION


@pytest.mark.parametrize(
    "name, speciality, amenity, healthcare, expected",
    [
        ("Jain Eye Clinic and Hospital", None, "hospital", "hospital", (CAT_OTHER, CATEGORY_SOURCE_INFERRED)),
        ("City Hospital", "ophthalmology", "hospital", None, (CAT_OTHER, CATEGORY_SOURCE_TAGGED)),
        ("Laxmi Homoeo Clinic", None, "clinic", None, (CAT_OTHER, CATEGORY_SOURCE_INFERRED)),
        ("Gupta Fracture Clinic and Spine Centre", None, "clinic", None, (CAT_OTHER, CATEGORY_SOURCE_INFERRED)),
        ("Brainwonders", None, None, "psychotherapist", (CAT_PSYCHIATRY, CATEGORY_SOURCE_TAGGED)),
        ("Advanced Neurology and Superspeciality Hospital", None, "hospital", None,
         (CAT_NEUROLOGY, CATEGORY_SOURCE_INFERRED)),
    ],
)
def test_non_target_and_healthcare_values(name, speciality, amenity, healthcare, expected) -> None:
    assert categorize(name, speciality, amenity, healthcare) == expected
