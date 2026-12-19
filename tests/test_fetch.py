"""Offline tests for Overpass parsing, retries and schema handling (no network)."""

import io

import pandas as pd
import pytest

from utils import fetch
from utils.constants import UNKNOWN_AREA

PAYLOAD = {
    "elements": [
        {"type": "node", "id": 1, "lat": 26.9, "lon": 75.8,
         "tags": {"amenity": "clinic", "name": "Asha Mind Clinic", "phone": "+91 1",
                  "addr:street": "MG Road", "addr:city": "Jaipur"}},
        {"type": "way", "id": 2, "center": {"lat": 26.95, "lon": 75.85},
         "tags": {"amenity": "hospital", "name": "City Hospital", "beds": "120",
                  "healthcare:speciality": "general;neurology"}},
        {"type": "node", "id": 3, "lat": 26.9005, "lon": 75.8005,
         "tags": {"place": "suburb", "name": "C-Scheme"}},
        {"type": "relation", "id": 4, "tags": {"amenity": "clinic"}},  # no coordinates
    ]
}


def test_parse_elements_splits_facilities_and_places() -> None:
    fac, places = fetch.parse_overpass_elements(PAYLOAD)
    assert fac["osm_id"].tolist() == ["node/1", "way/2"]
    assert fac.loc[1, "lat"] == 26.95  # way centre used
    assert fac.loc[0, "address"] == "MG Road, Jaipur"
    assert places["name"].tolist() == ["C-Scheme"]


def test_assign_areas_nearest_place_within_limit() -> None:
    fac, places = fetch.parse_overpass_elements(PAYLOAD)
    out = fetch.assign_areas(fac, places, max_km=2)
    assert out.loc[0, "area"] == "C-Scheme"
    assert out.loc[1, "area"] == UNKNOWN_AREA  # ~7 km away


def test_query_contains_all_tag_filters() -> None:
    q = fetch.build_overpass_query((1, 2, 3, 4))
    for needle in ("clinic|hospital|doctors", '["healthcare"]', "out center", "place"):
        assert needle in q


def test_fetch_overpass_raises_after_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def boom(*args, **kwargs):
        calls.append(args[0])
        raise fetch.requests.ConnectionError("down")

    monkeypatch.setattr(fetch.requests, "post", boom)
    with pytest.raises(fetch.OverpassError):
        fetch.fetch_overpass("q", endpoints=["https://a", "https://b"], retries=2, sleep=lambda s: None)
    assert calls == ["https://a", "https://a", "https://b", "https://b"]


def test_load_live_city_uses_cache_without_network(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    pd.DataFrame({"name": ["X"], "lat": [1.0], "lon": [2.0]}).to_csv(tmp_path / "jaipur.csv", index=False)
    monkeypatch.setattr(fetch, "fetch_city_from_osm", lambda city: pytest.fail("network used"))
    result = fetch.load_live_city("Jaipur", cache_dir=tmp_path)
    assert result.from_cache and result.df["name"].tolist() == ["X"]


def test_upload_requires_columns() -> None:
    with pytest.raises(fetch.DataValidationError):
        fetch.load_upload(io.StringIO("name,lat\nA,1\n"))


def test_upload_fills_optional_columns() -> None:
    df = fetch.load_upload(io.StringIO("Name,Lat,Lon\nA,1,2\n"))
    assert {"phone", "website", "beds"} <= set(df.columns)
    assert df.loc[0, "source"] == fetch.SOURCE_UPLOAD
