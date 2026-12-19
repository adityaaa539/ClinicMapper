"""Cleaning: drop unusable rows, de-duplicate, and assign specialty categories."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from utils.constants import (
    CAT_DEADDICTION,
    CAT_GENERAL,
    CAT_MULTISPECIALTY,
    CAT_OTHER,
    CATEGORY_SOURCE_INFERRED,
    CATEGORY_SOURCE_TAGGED,
    DEADDICTION_EXCLUDE_PATTERN,
    DEDUPE_COORD_DECIMALS,
    FT_CLINIC,
    FT_DOCTORS,
    FT_HOSPITAL,
    FT_UNKNOWN,
    HEALTHCARE_VALUE_CATEGORIES,
    NON_TARGET_NAME_PATTERN,
    NON_TARGET_SPECIALITY_KEYWORDS,
    NAME_KEYWORD_PATTERNS,
    SPECIALITY_TAG_KEYWORDS,
    UNKNOWN_AREA,
)

_COMPILED_NAME_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in NAME_KEYWORD_PATTERNS.items()
}
_DEADDICTION_EXCLUDE = re.compile(DEADDICTION_EXCLUDE_PATTERN, re.IGNORECASE)
_NON_TARGET_NAME = re.compile(NON_TARGET_NAME_PATTERN, re.IGNORECASE)
_TARGET_NAME_CATEGORIES: list[str] = [
    c for c in NAME_KEYWORD_PATTERNS if c not in (CAT_MULTISPECIALTY, CAT_GENERAL)
]


def _text(value: object) -> str:
    """Return ``value`` as a stripped string, mapping NaN/None to ''."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def normalize_name(name: object) -> str:
    """Lower-case, strip punctuation and collapse whitespace for duplicate matching."""
    text = re.sub(r"[^a-z0-9 ]+", " ", _text(name).lower())
    return re.sub(r"\s+", " ", text).strip()


def drop_unusable(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows without a name or with missing/invalid coordinates."""
    out = df.copy()
    out["name"] = out["name"].map(_text)
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    valid = (
        (out["name"] != "")
        & out["lat"].between(-90, 90)
        & out["lon"].between(-180, 180)
    )
    return out[valid].reset_index(drop=True)


def deduplicate(df: pd.DataFrame, decimals: int = DEDUPE_COORD_DECIMALS) -> pd.DataFrame:
    """Drop duplicates by (normalized name, rounded lat, rounded lon).

    When duplicates exist the row with the most filled-in fields is kept.
    """
    if df.empty:
        return df.copy()
    out = df.copy()
    out["_key_name"] = out["name"].map(normalize_name)
    out["_key_lat"] = out["lat"].round(decimals)
    out["_key_lon"] = out["lon"].round(decimals)
    out["_filled"] = out.notna().sum(axis=1)
    out = out.sort_values("_filled", ascending=False, kind="stable")
    out = out.drop_duplicates(subset=["_key_name", "_key_lat", "_key_lon"], keep="first")
    return out.drop(columns=["_key_name", "_key_lat", "_key_lon", "_filled"]).sort_index().reset_index(
        drop=True
    )


def facility_type(amenity: object, healthcare: object, name: object = "") -> str:
    """Classify a facility as hospital / clinic / doctors / unknown from its tags."""
    tags = {_text(amenity).lower(), _text(healthcare).lower()}
    if "hospital" in tags:
        return FT_HOSPITAL
    if "clinic" in tags or "centre" in tags:
        return FT_CLINIC
    if "doctors" in tags or "doctor" in tags:
        return FT_DOCTORS
    if re.search(r"hospital|nursing home", _text(name), re.IGNORECASE):
        return FT_HOSPITAL
    if re.search(r"clinic|centre|center", _text(name), re.IGNORECASE):
        return FT_CLINIC
    return FT_UNKNOWN


def category_from_tags(speciality: object) -> str | None:
    """Map a ``healthcare:speciality``-style tag to a target category, if it names one."""
    text = _text(speciality).lower()
    if not text:
        return None
    for category, keywords in SPECIALITY_TAG_KEYWORDS.items():
        if any(k in text for k in keywords):
            return category
    return None


def category_from_name(name: object, categories: list[str] | None = None) -> str | None:
    """Infer a category from keywords in the facility name.

    Args:
        name: Facility name.
        categories: Restrict the search to these categories (in priority order).
    """
    text = _text(name)
    if not text:
        return None
    for category in categories or list(_COMPILED_NAME_PATTERNS):
        if category == CAT_DEADDICTION and _DEADDICTION_EXCLUDE.search(text):
            continue
        if any(p.search(text) for p in _COMPILED_NAME_PATTERNS[category]):
            return category
    return None


def is_non_target_speciality(speciality: object) -> bool:
    """True if a speciality tag names a single non-target field (e.g. ophthalmology)."""
    text = _text(speciality).lower()
    return bool(text) and any(k in text for k in NON_TARGET_SPECIALITY_KEYWORDS)


def is_non_target_name(name: object) -> bool:
    """True if the name signals a non-target specialty (dental, eye, homoeopathy, ...)."""
    return bool(_NON_TARGET_NAME.search(_text(name)))


def categorize(
    name: object, speciality: object, amenity: object, healthcare: object
) -> tuple[str, str]:
    """Assign a category and say whether it came from OSM tags or was inferred.

    Priority:
      1. A speciality or healthcare tag naming a target specialty (tagged).
      2. Name keywords for psychiatry / neurology / de-addiction (inferred);
         more specific than a generic hospital tag.
      3. Tags naming a non-target field, e.g. ophthalmology, dentist (tagged -> other).
      4. Name keywords for non-target fields, e.g. "Eye", "Homoeo" (inferred -> other).
      5. Facility-type tag: hospital -> multispecialty, clinic/doctors -> general (tagged).
      6. Name keywords for hospital / clinic (inferred).
      7. Otherwise "other" (inferred).
    """
    hc_value = _text(healthcare).lower()
    hc_category = HEALTHCARE_VALUE_CATEGORIES.get(hc_value)
    tagged = category_from_tags(speciality)
    if tagged:
        return tagged, CATEGORY_SOURCE_TAGGED
    if hc_category and hc_category != CAT_OTHER:
        return hc_category, CATEGORY_SOURCE_TAGGED
    inferred_target = category_from_name(name, _TARGET_NAME_CATEGORIES)
    if inferred_target:
        return inferred_target, CATEGORY_SOURCE_INFERRED
    if hc_category == CAT_OTHER or is_non_target_speciality(speciality):
        return CAT_OTHER, CATEGORY_SOURCE_TAGGED
    if is_non_target_name(name):
        return CAT_OTHER, CATEGORY_SOURCE_INFERRED
    tags = {_text(amenity).lower(), hc_value}
    if "hospital" in tags:
        return CAT_MULTISPECIALTY, CATEGORY_SOURCE_TAGGED
    if tags & {"clinic", "doctors", "doctor", "centre"}:
        return CAT_GENERAL, CATEGORY_SOURCE_TAGGED
    inferred = category_from_name(name, [CAT_MULTISPECIALTY, CAT_GENERAL])
    if inferred:
        return inferred, CATEGORY_SOURCE_INFERRED
    return CAT_OTHER, CATEGORY_SOURCE_INFERRED


def parse_beds(value: object) -> float:
    """Parse an OSM ``beds`` tag ("120", "~50", "100-150") into a number, NaN if unknown."""
    numbers = re.findall(r"\d+", _text(value))
    if not numbers:
        return float("nan")
    return float(np.mean([int(n) for n in numbers[:2]]))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline and add derived columns.

    Adds: ``category``, ``category_source``, ``facility_type``, ``beds_num``,
    ``has_phone``, ``has_website``. Never mixes sources: it only transforms ``df``.
    """
    out = deduplicate(drop_unusable(df))
    if out.empty:
        for col in ("category", "category_source", "facility_type"):
            out[col] = pd.Series(dtype=str)
        out["beds_num"] = pd.Series(dtype=float)
        for col in ("has_phone", "has_website"):
            out[col] = pd.Series(dtype=bool)
        return out
    cats = [
        categorize(r.name, r.speciality_raw, r.amenity, r.healthcare)
        for r in out[["name", "speciality_raw", "amenity", "healthcare"]].itertuples(index=False)
    ]
    out["category"] = [c for c, _ in cats]
    out["category_source"] = [s for _, s in cats]
    out["facility_type"] = [
        facility_type(a, h, n) for a, h, n in zip(out["amenity"], out["healthcare"], out["name"])
    ]
    out["beds_num"] = out["beds"].map(parse_beds)
    for col in ("phone", "website", "address", "operator"):
        out[col] = out[col].map(_text)
    out["area"] = out["area"].map(_text).replace("", UNKNOWN_AREA)
    out["has_phone"] = out["phone"] != ""
    out["has_website"] = out["website"] != ""
    return out
