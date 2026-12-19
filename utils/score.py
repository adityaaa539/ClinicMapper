"""Transparent priority scoring: five normalised components, weighted, 0-100.

    score = 100 * sum_i( w_i * c_i ),   c_i in [0, 1],   sum_i w_i = 1

Each component's contribution (``contrib_<component>``) is stored so the UI can
explain any individual score.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from utils.constants import (
    BEDS_SATURATION,
    CLUSTER_RADIUS_KM,
    CLUSTER_SATURATION,
    COMP_CLUSTER,
    COMP_PROXIMITY,
    COMP_REACH,
    COMP_SIZE,
    COMP_SPECIALTY,
    COMPONENT_SHORT,
    COMPONENTS,
    FT_UNKNOWN,
    PROXIMITY_MAX_KM,
    REACH_PHONE_POINTS,
    REACH_WEBSITE_POINTS,
    SIZE_BY_FACILITY_TYPE,
    SPECIALTY_FIT,
    TARGET_CATEGORIES,
    TIER_A_SHARE,
    TIER_B_SHARE,
)
from utils.geo import count_within_km, nearest_distance_km


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Scale non-negative weights so they sum to 1 (equal weights if all are zero).

    Unknown keys are ignored; missing components get weight 0.
    """
    raw = {c: max(0.0, float(weights.get(c, 0.0))) for c in COMPONENTS}
    total = sum(raw.values())
    if total <= 0:
        return {c: 1.0 / len(COMPONENTS) for c in COMPONENTS}
    return {c: v / total for c, v in raw.items()}


def effective_weights(weights: dict[str, float], has_sites: bool) -> dict[str, float]:
    """Normalise weights, dropping proximity when no existing sites are defined.

    Without sites, proximity is undefined; rather than giving everyone the same
    meaningless value we redistribute its weight proportionally.
    """
    w = dict(weights)
    if not has_sites:
        w[COMP_PROXIMITY] = 0.0
    return normalize_weights(w)


# ---------------------------------------------------------------------------
# Components (each returns values in [0, 1])
# ---------------------------------------------------------------------------
def specialty_component(categories: pd.Series) -> pd.Series:
    """How well the facility's specialty matches the device's use cases."""
    return categories.map(SPECIALTY_FIT).fillna(min(SPECIALTY_FIT.values())).astype(float)


def size_component(beds: pd.Series, facility_types: pd.Series) -> pd.Series:
    """Bed count on a log scale when known, else a facility-type prior."""
    prior = facility_types.map(SIZE_BY_FACILITY_TYPE).fillna(SIZE_BY_FACILITY_TYPE[FT_UNKNOWN])
    beds = pd.to_numeric(beds, errors="coerce")
    from_beds = np.log1p(beds.clip(lower=0)) / math.log1p(BEDS_SATURATION)
    return from_beds.clip(upper=1.0).where(beds.notna(), prior).astype(float)


def reach_component(has_phone: pd.Series, has_website: pd.Series) -> pd.Series:
    """Points for having a listed phone and/or website."""
    return (
        has_phone.astype(float) * REACH_PHONE_POINTS + has_website.astype(float) * REACH_WEBSITE_POINTS
    ).clip(upper=1.0)


def proximity_component(
    lats: pd.Series, lons: pd.Series, sites: pd.DataFrame, max_km: float = PROXIMITY_MAX_KM
) -> tuple[pd.Series, pd.Series]:
    """Linear decay with distance to the nearest existing deployment.

    Returns:
        (component, distance_km). Component is 0 everywhere if there are no sites.
    """
    if sites.empty:
        nan = pd.Series(np.nan, index=lats.index)
        return pd.Series(0.0, index=lats.index), nan
    dist = nearest_distance_km(
        lats.to_numpy(), lons.to_numpy(), sites["lat"].to_numpy(), sites["lon"].to_numpy()
    )
    comp = np.clip(1.0 - dist / max_km, 0.0, 1.0)
    return pd.Series(comp, index=lats.index), pd.Series(dist, index=lats.index)


def cluster_component(
    df: pd.DataFrame,
    radius_km: float = CLUSTER_RADIUS_KM,
    saturation: int = CLUSTER_SATURATION,
) -> tuple[pd.Series, pd.Series]:
    """Number of *other* target-specialty facilities within ``radius_km``.

    Returns:
        (component, neighbour_count).
    """
    is_target = df["category"].isin(TARGET_CATEGORIES).to_numpy()
    targets = df[is_target]
    counts = count_within_km(
        df["lat"].to_numpy(),
        df["lon"].to_numpy(),
        targets["lat"].to_numpy(),
        targets["lon"].to_numpy(),
        radius_km,
        exclude_self=is_target,
    )
    comp = np.clip(counts / saturation, 0.0, 1.0)
    return pd.Series(comp, index=df.index), pd.Series(counts, index=df.index)


# ---------------------------------------------------------------------------
# Combining
# ---------------------------------------------------------------------------
def assign_tiers(scores: pd.Series) -> pd.Series:
    """A = top 20 %, B = next 30 %, C = rest (by rank; ties broken by order)."""
    n = len(scores)
    if n == 0:
        return pd.Series(dtype=str, index=scores.index)
    rank = scores.rank(method="first", ascending=False)  # 1 = best
    a_cut = max(1, math.ceil(n * TIER_A_SHARE))
    b_cut = math.ceil(n * (TIER_A_SHARE + TIER_B_SHARE))
    return pd.Series(np.where(rank <= a_cut, "A", np.where(rank <= b_cut, "B", "C")), index=scores.index)


def breakdown_text(row: pd.Series) -> str:
    """Compact one-line breakdown, e.g. 'Spec 40 · Size 9 · Reach 15 · ...'."""
    return " · ".join(f"{COMPONENT_SHORT[c]} {row[f'contrib_{c}']:.0f}" for c in COMPONENTS)


def score_facilities(
    df: pd.DataFrame, weights: dict[str, float], sites: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Score cleaned facilities.

    Args:
        df: Output of ``utils.clean.clean``.
        weights: Raw slider weights per component (any scale).
        sites: Existing deployments with ``lat``/``lon`` columns (may be empty).

    Returns:
        Copy of ``df`` sorted by score with component, contribution, score,
        rank, tier and breakdown columns added.
    """
    sites = valid_sites(sites)
    out = df.copy()
    if out.empty:
        for col in ["score", "rank", "tier", "breakdown"] + COMPONENTS:
            out[col] = pd.Series(dtype=object)
        return out

    out[COMP_SPECIALTY] = specialty_component(out["category"])
    out[COMP_SIZE] = size_component(out["beds_num"], out["facility_type"])
    out[COMP_REACH] = reach_component(out["has_phone"], out["has_website"])
    out[COMP_PROXIMITY], out["nearest_site_km"] = proximity_component(out["lat"], out["lon"], sites)
    out[COMP_CLUSTER], out["target_neighbours"] = cluster_component(out)

    w = effective_weights(weights, has_sites=not sites.empty)
    for comp in COMPONENTS:
        out[f"contrib_{comp}"] = 100.0 * w[comp] * out[comp]
    out["score"] = out[[f"contrib_{c}" for c in COMPONENTS]].sum(axis=1).round(1)
    out["tier"] = assign_tiers(out["score"])
    out = out.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["breakdown"] = out.apply(breakdown_text, axis=1)
    return out


def valid_sites(sites: pd.DataFrame | None) -> pd.DataFrame:
    """Keep only site rows with numeric, in-range coordinates."""
    if sites is None or sites.empty or not {"lat", "lon"} <= set(sites.columns):
        return pd.DataFrame(columns=["name", "lat", "lon"])
    s = sites.copy()
    s["lat"] = pd.to_numeric(s["lat"], errors="coerce")
    s["lon"] = pd.to_numeric(s["lon"], errors="coerce")
    return s[s["lat"].between(-90, 90) & s["lon"].between(-180, 180)].reset_index(drop=True)
