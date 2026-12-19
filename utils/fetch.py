"""Data loading: OpenStreetMap (Overpass API) with on-disk cache, sample data and uploads."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Callable

import numpy as np
import pandas as pd
import requests

from utils.constants import (
    ALL_COLUMNS,
    AREA_MAX_DISTANCE_KM,
    AREA_PLACE_TYPES,
    CACHE_DIR,
    CITY_BBOXES,
    EXCLUDED_HEALTHCARE_VALUES,
    HTTP_BACKOFF_BASE_S,
    HTTP_RETRIES_PER_ENDPOINT,
    HTTP_TIMEOUT_S,
    OVERPASS_ENDPOINTS,
    OVERPASS_QUERY_TIMEOUT_S,
    REQUIRED_COLUMNS,
    SAMPLE_CSV,
    SOURCE_OSM,
    SOURCE_SAMPLE,
    SOURCE_UPLOAD,
    UNKNOWN_AREA,
    USER_AGENT,
)
from utils.geo import haversine_matrix


class OverpassError(RuntimeError):
    """Raised when every Overpass endpoint failed."""


class DataValidationError(ValueError):
    """Raised when a CSV is missing required columns."""


@dataclass
class FetchResult:
    """Outcome of loading live data for a city."""

    df: pd.DataFrame
    from_cache: bool
    fetched_at: str | None
    warning: str | None = None


# ---------------------------------------------------------------------------
# Overpass
# ---------------------------------------------------------------------------
def build_overpass_query(bbox: tuple[float, float, float, float]) -> str:
    """Build the Overpass QL query for healthcare facilities and area labels.

    Args:
        bbox: (south, west, north, east) in decimal degrees.
    """
    b = ",".join(f"{v:.5f}" for v in bbox)
    excluded = "|".join(EXCLUDED_HEALTHCARE_VALUES)
    places = "|".join(AREA_PLACE_TYPES)
    return f"""
[out:json][timeout:{OVERPASS_QUERY_TIMEOUT_S}];
(
  nwr["amenity"~"^(clinic|hospital|doctors)$"]({b});
  nwr["healthcare"]["healthcare"!~"^({excluded})$"]({b});
);
out center tags;
node["place"~"^({places})$"]({b});
out body;
""".strip()


def fetch_overpass(
    query: str,
    endpoints: list[str] | None = None,
    retries: int = HTTP_RETRIES_PER_ENDPOINT,
    timeout: int = HTTP_TIMEOUT_S,
    backoff: float = HTTP_BACKOFF_BASE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """POST a query to Overpass, retrying with exponential backoff and endpoint fallback.

    Raises:
        OverpassError: if every attempt on every endpoint failed.
    """
    endpoints = endpoints or OVERPASS_ENDPOINTS
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    errors: list[str] = []
    for url in endpoints:
        for attempt in range(retries):
            try:
                resp = requests.post(url, data={"data": query}, headers=headers, timeout=timeout)
                if resp.status_code == 200 and "json" in resp.headers.get("Content-Type", ""):
                    return resp.json()
                errors.append(f"{url}: HTTP {resp.status_code}")
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"{url}: {type(exc).__name__}")
            if attempt < retries - 1:
                sleep(backoff * 2**attempt)
    raise OverpassError(
        "Could not reach the OpenStreetMap Overpass API (tried "
        f"{len(endpoints)} server(s)). Last errors: {'; '.join(errors[-3:])}"
    )


def _first_tag(tags: dict[str, str], *keys: str) -> str | None:
    """Return the first non-empty tag value among ``keys``."""
    for key in keys:
        value = tags.get(key)
        if value and str(value).strip():
            return str(value).strip()
    return None


def _build_address(tags: dict[str, str]) -> str | None:
    """Assemble a readable address from OSM ``addr:*`` tags."""
    full = _first_tag(tags, "addr:full")
    if full:
        return full
    parts = [
        " ".join(p for p in (tags.get("addr:housenumber"), tags.get("addr:street")) if p),
        _first_tag(tags, "addr:neighbourhood", "addr:suburb"),
        _first_tag(tags, "addr:city", "addr:district"),
        tags.get("addr:postcode"),
    ]
    text = ", ".join(p for p in parts if p)
    return text or None


def parse_overpass_elements(payload: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split an Overpass JSON payload into facilities and area-label places.

    Returns:
        (facilities, places). ``places`` has columns name, lat, lon.
    """
    facilities: list[dict[str, Any]] = []
    places: list[dict[str, Any]] = []
    for el in payload.get("elements", []):
        tags = el.get("tags", {}) or {}
        lat = el.get("lat", (el.get("center") or {}).get("lat"))
        lon = el.get("lon", (el.get("center") or {}).get("lon"))
        if lat is None or lon is None:
            continue
        if "place" in tags and "amenity" not in tags and "healthcare" not in tags:
            if tags.get("name"):
                places.append({"name": tags.get("name:en") or tags["name"], "lat": lat, "lon": lon})
            continue
        facilities.append(
            {
                "osm_id": f"{el.get('type', 'node')}/{el.get('id')}",
                "name": _first_tag(tags, "name:en", "name", "official_name"),
                "lat": float(lat),
                "lon": float(lon),
                "address": _build_address(tags),
                "area": _first_tag(tags, "addr:neighbourhood", "addr:suburb"),
                "phone": _first_tag(tags, "phone", "contact:phone", "contact:mobile"),
                "website": _first_tag(tags, "website", "contact:website", "url"),
                "speciality_raw": _first_tag(
                    tags, "healthcare:speciality", "medical_specialty", "speciality"
                ),
                "amenity": tags.get("amenity"),
                "healthcare": tags.get("healthcare"),
                "operator": tags.get("operator"),
                "beds": tags.get("beds"),
                "emergency": tags.get("emergency"),
            }
        )
    fac_df = pd.DataFrame(facilities, columns=[c for c in ALL_COLUMNS if c != "city"])
    return fac_df, pd.DataFrame(places, columns=["name", "lat", "lon"])


def assign_areas(
    facilities: pd.DataFrame, places: pd.DataFrame, max_km: float = AREA_MAX_DISTANCE_KM
) -> pd.DataFrame:
    """Fill missing ``area`` with the nearest OSM suburb/neighbourhood within ``max_km``."""
    df = facilities.copy()
    if "area" not in df:
        df["area"] = None
    missing = df["area"].isna() | (df["area"].astype(str).str.strip() == "")
    if missing.any() and not places.empty:
        dist = haversine_matrix(
            df.loc[missing, "lat"].to_numpy(),
            df.loc[missing, "lon"].to_numpy(),
            places["lat"].to_numpy(),
            places["lon"].to_numpy(),
        )
        idx = dist.argmin(axis=1)
        nearest = places["name"].to_numpy()[idx]
        ok = dist[np.arange(len(idx)), idx] <= max_km
        df.loc[missing, "area"] = np.where(ok, nearest, UNKNOWN_AREA)
    df["area"] = df["area"].fillna(UNKNOWN_AREA)
    return df


def cache_path(city: str, cache_dir: Path = CACHE_DIR) -> Path:
    """Path of the CSV cache for ``city``."""
    return cache_dir / f"{city.lower()}.csv"


def fetch_city_from_osm(city: str) -> pd.DataFrame:
    """Download and lightly structure facilities for ``city`` from Overpass (no cache)."""
    if city not in CITY_BBOXES:
        raise ValueError(f"Unknown city: {city}")
    payload = fetch_overpass(build_overpass_query(CITY_BBOXES[city]))
    facilities, places = parse_overpass_elements(payload)
    facilities = assign_areas(facilities, places)
    facilities["city"] = city
    return facilities


def load_live_city(
    city: str, force_refresh: bool = False, cache_dir: Path = CACHE_DIR
) -> FetchResult:
    """Load live OSM data for ``city``, using/refreshing the on-disk cache.

    If the API fails but a cache exists, the cache is returned with a warning.

    Raises:
        OverpassError: if the API fails and there is no cache to fall back on.
    """
    path = cache_path(city, cache_dir)
    if path.exists() and not force_refresh:
        return FetchResult(_read_csv(path), from_cache=True, fetched_at=_mtime(path))
    try:
        df = fetch_city_from_osm(city)
    except OverpassError as exc:
        if path.exists():
            return FetchResult(
                _read_csv(path),
                from_cache=True,
                fetched_at=_mtime(path),
                warning=f"Refresh failed, showing cached data instead. {exc}",
            )
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return FetchResult(df, from_cache=False, fetched_at=_mtime(path))


def _mtime(path: Path) -> str:
    """Human-readable UTC modification time of ``path``."""
    ts = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return ts.strftime("%Y-%m-%d %H:%M UTC")


# ---------------------------------------------------------------------------
# CSV sources
# ---------------------------------------------------------------------------
def _read_csv(source: Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Read a CSV keeping identifiers like phone numbers as text."""
    return pd.read_csv(source, dtype={"phone": str, "osm_id": str, "beds": str})


def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and add any missing optional columns as empty.

    Raises:
        DataValidationError: if a required column is missing.
    """
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise DataValidationError(f"CSV is missing required column(s): {', '.join(missing)}")
    for col in ALL_COLUMNS:
        if col not in out.columns:
            out[col] = None
    return out


def load_sample(city: str, path: Path = SAMPLE_CSV) -> pd.DataFrame:
    """Load fictional sample clinics for ``city``. Empty frame if the file is missing."""
    if not path.exists():
        return ensure_schema(pd.DataFrame(columns=REQUIRED_COLUMNS))
    df = ensure_schema(_read_csv(path))
    df = df[df["city"] == city].reset_index(drop=True)
    df["source"] = SOURCE_SAMPLE
    return df


def load_upload(file: IO[bytes] | IO[str]) -> pd.DataFrame:
    """Load and validate a user-uploaded CSV."""
    df = ensure_schema(_read_csv(file))
    df["source"] = SOURCE_UPLOAD
    return df


def tag_live(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise schema and mark rows as OpenStreetMap-sourced."""
    out = ensure_schema(df)
    out["source"] = SOURCE_OSM
    return out
