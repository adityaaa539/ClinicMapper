"""ClinicMapper: rank clinics & hospitals in Indian cities as outreach targets.

Run:  streamlit run app.py
"""

from __future__ import annotations

from datetime import date

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium

from utils.clean import clean
from utils.constants import (
    ALL_COLUMNS,
    AREA_CHART_TOP,
    CALL_SHEET_SIZE,
    CATEGORIES,
    CATEGORY_COLORS,
    CITIES,
    CITY_BBOXES,
    COMPONENT_LABELS,
    COMPONENTS,
    COMP_PROXIMITY,
    DEFAULT_TOP_N,
    DEFAULT_WEIGHTS,
    MAP_DEFAULT_ZOOM,
    MAP_MAX_MARKERS,
    MAP_TILES,
    MAX_TOP_N,
    SOURCE_OSM,
    SOURCE_SAMPLE,
    SOURCE_UPLOAD,
    TIER_COLORS,
    UNKNOWN_AREA,
)
from utils.fetch import (
    DataValidationError,
    OverpassError,
    load_live_city,
    load_sample,
    load_upload,
    tag_live,
)
from utils.score import effective_weights, normalize_weights, score_facilities, valid_sites

MODE_LIVE = "Live data (OpenStreetMap)"
MODE_SAMPLE = "Sample data (fictional)"
MODE_UPLOAD = "Upload my CSV"
TIER_ORDER = ["A", "B", "C"]

st.set_page_config(page_title="ClinicMapper", page_icon="🧭", layout="wide")


# ---------------------------------------------------------------------------
# Cached data access
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_live(city: str, refresh_token: int) -> tuple[pd.DataFrame, str, bool, str | None]:
    """Load live OSM data (``refresh_token`` > 0 forces a re-download)."""
    result = load_live_city(city, force_refresh=refresh_token > 0)
    return tag_live(result.df), result.fetched_at or "", result.from_cache, result.warning


@st.cache_data(show_spinner=False)
def get_sample(city: str) -> pd.DataFrame:
    """Load fictional sample data for one city."""
    return load_sample(city)


@st.cache_data(show_spinner=False)
def get_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Cached cleaning step."""
    return clean(df)


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------
def badge(text: str, color: str) -> str:
    """HTML pill badge."""
    return (
        f"<span style='background:{color};color:white;padding:3px 10px;border-radius:12px;"
        f"font-size:0.8rem;font-weight:600'>{text}</span>"
    )


def default_sites(city: str) -> pd.DataFrame:
    """One editable example deployment at the city centre."""
    s, w, n, e = CITY_BBOXES.get(city, CITY_BBOXES[CITIES[0]])
    return pd.DataFrame(
        {"name": ["Example site (edit or delete)"], "lat": [round((s + n) / 2, 4)], "lon": [round((w + e) / 2, 4)]}
    )


def sidebar() -> dict[str, object]:
    """Render the sidebar and return the user's choices."""
    sb = st.sidebar
    sb.title("🧭 ClinicMapper")
    mode = sb.radio("Data source", [MODE_LIVE, MODE_SAMPLE, MODE_UPLOAD], index=1)
    if mode == MODE_SAMPLE:
        sb.markdown(badge("SAMPLE DATA · fictional clinics", "#d9534f"), unsafe_allow_html=True)
    city = sb.selectbox("City", CITIES, disabled=mode == MODE_UPLOAD)
    upload = None
    if mode == MODE_UPLOAD:
        upload = sb.file_uploader("CSV with at least name, lat, lon", type=["csv"])
        sb.download_button(
            "Download CSV template",
            ",".join(ALL_COLUMNS) + "\n",
            file_name="clinicmapper_template.csv",
            mime="text/csv",
        )
    refresh = False
    if mode == MODE_LIVE:
        refresh = sb.button("↻ Re-download from OpenStreetMap", help="Ignore the local cache")

    sb.subheader("Scoring weights")
    raw_weights = {
        c: sb.slider(COMPONENT_LABELS[c], 0, 100, DEFAULT_WEIGHTS[c], step=5, key=f"w_{c}")
        for c in COMPONENTS
    }
    norm = normalize_weights(raw_weights)
    sb.caption("Normalised: " + " · ".join(f"{COMPONENT_LABELS[c].split()[0]} {norm[c]:.0%}" for c in COMPONENTS))

    sb.subheader("Existing deployments")
    sb.caption("Used for the proximity score. Add rows with lat/lon; delete all rows to disable.")
    sites_key = f"sites_{city if mode != MODE_UPLOAD else 'upload'}"
    sites = sb.data_editor(
        default_sites(city),
        num_rows="dynamic",
        key=sites_key,
        column_config={
            "name": st.column_config.TextColumn("Name"),
            "lat": st.column_config.NumberColumn("Lat", format="%.4f", min_value=-90.0, max_value=90.0),
            "lon": st.column_config.NumberColumn("Lon", format="%.4f", min_value=-180.0, max_value=180.0),
        },
        hide_index=True,
        width="stretch",
    )

    sb.subheader("Filters")
    min_score = sb.slider("Minimum score", 0, 100, 0)
    specialties = sb.multiselect("Specialties", CATEGORIES, default=CATEGORIES)
    return {
        "mode": mode,
        "city": city,
        "upload": upload,
        "refresh": refresh,
        "weights": raw_weights,
        "sites": valid_sites(sites),
        "min_score": min_score,
        "specialties": specialties,
    }


def load_data(opts: dict[str, object]) -> tuple[pd.DataFrame | None, str]:
    """Load raw data for the chosen mode. Returns (df or None, source label)."""
    mode, city = opts["mode"], str(opts["city"])
    if mode == MODE_SAMPLE:
        df = get_sample(city)
        if df.empty:
            st.warning("No sample data found. Run `python seed.py` to generate it.")
            return None, SOURCE_SAMPLE
        return df, SOURCE_SAMPLE

    if mode == MODE_UPLOAD:
        if opts["upload"] is None:
            st.info("Upload a CSV in the sidebar to get started (use the template for the column names).")
            return None, SOURCE_UPLOAD
        try:
            return load_upload(opts["upload"]), SOURCE_UPLOAD
        except (DataValidationError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(f"Couldn't read that CSV: {exc}")
            return None, SOURCE_UPLOAD

    if opts["refresh"]:
        st.session_state["refresh_token"] = st.session_state.get("refresh_token", 0) + 1
    token = st.session_state.get("refresh_token", 0)
    try:
        with st.spinner(f"Fetching facilities in {city} from OpenStreetMap (first time can take ~1 min)…"):
            df, fetched_at, from_cache, warning = get_live(city, token)
    except OverpassError as exc:
        st.error(
            "😕 OpenStreetMap's Overpass API is unreachable or busy right now and there is no "
            f"cached copy for {city} yet. Try again in a minute, or switch to **Sample data** "
            "in the sidebar.\n\n"
            f"Details: {exc}"
        )
        return None, SOURCE_OSM
    if warning:
        st.warning(warning)
    st.caption(
        f"{'Cached' if from_cache else 'Fresh'} OpenStreetMap data · fetched {fetched_at} · "
        "© OpenStreetMap contributors (ODbL)"
    )
    return df, SOURCE_OSM


# ---------------------------------------------------------------------------
# Main sections
# ---------------------------------------------------------------------------
def kpi_row(view: pd.DataFrame) -> None:
    """Headline numbers for the filtered set."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Facilities (filtered)", f"{len(view):,}")
    c2.metric("Tier A", f"{(view['tier'] == 'A').sum():,}")
    c3.metric("Average score", f"{view['score'].mean():.1f}" if len(view) else "–")
    reach = (view["has_phone"] | view["has_website"]).mean() if len(view) else 0
    c4.metric("With phone or website", f"{reach:.0%}")


def popup_html(row: pd.Series) -> str:
    """HTML for a facility's map popup."""
    site = f"<a href='{row['website']}' target='_blank'>website</a>" if row["website"] else "—"
    return (
        f"<b>{row['name']}</b><br>{row['category']} ({row['category_source']})<br>"
        f"Score <b>{row['score']:.0f}</b> · Tier {row['tier']}<br>"
        f"📞 {row['phone'] or '—'}<br>🌐 {site}"
    )


def render_map(view: pd.DataFrame, sites: pd.DataFrame, city: str) -> None:
    """Folium map with tier-coloured markers, existing sites and optional heatmap."""
    show_heat = st.toggle("Show score heatmap", value=False)
    if view.empty:
        center = [(CITY_BBOXES[city][0] + CITY_BBOXES[city][2]) / 2, (CITY_BBOXES[city][1] + CITY_BBOXES[city][3]) / 2]
    else:
        center = [view["lat"].mean(), view["lon"].mean()]
    fmap = folium.Map(location=center, zoom_start=MAP_DEFAULT_ZOOM, tiles=MAP_TILES)
    shown = view.head(MAP_MAX_MARKERS)
    if len(view) > MAP_MAX_MARKERS:
        st.caption(f"Showing the top {MAP_MAX_MARKERS:,} of {len(view):,} facilities on the map.")
    for tier in reversed(TIER_ORDER):  # draw A last so it sits on top
        layer = folium.FeatureGroup(name=f"Tier {tier}")
        for _, row in shown[shown["tier"] == tier].iterrows():
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=7 if tier == "A" else 5,
                color=TIER_COLORS[tier],
                fill=True,
                fill_opacity=0.85,
                weight=1,
                popup=folium.Popup(popup_html(row), max_width=260),
                tooltip=f"{row['name']} · {row['score']:.0f}",
            ).add_to(layer)
        layer.add_to(fmap)
    site_layer = folium.FeatureGroup(name="Existing deployments")
    for _, s in sites.iterrows():
        folium.Marker(
            [s["lat"], s["lon"]],
            tooltip=f"Existing: {s.get('name') or 'site'}",
            icon=folium.Icon(color="darkblue", icon="star"),
        ).add_to(site_layer)
    site_layer.add_to(fmap)
    if show_heat and not view.empty:
        HeatMap(view[["lat", "lon", "score"]].values.tolist(), name="Score heatmap", radius=18).add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    st_folium(fmap, height=560, use_container_width=True, returned_objects=[])
    legend = " ".join(badge(f"Tier {t}", TIER_COLORS[t]) for t in TIER_ORDER)
    st.markdown(legend + " &nbsp; ⭐ existing deployment", unsafe_allow_html=True)


def call_sheet_markdown(view: pd.DataFrame, city: str, source: str) -> str:
    """One-page markdown call sheet for the top facilities."""
    top = view.head(CALL_SHEET_SIZE)
    lines = [
        f"# ClinicMapper call sheet: {city}",
        "",
        f"Generated {date.today().isoformat()} · Source: {source} · Top {len(top)} by priority score",
        "",
        "| # | Clinic | Category | Score | Tier | Address | Phone | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in top.iterrows():
        cells = [str(r["rank"]), r["name"], r["category"], f"{r['score']:.0f}", r["tier"],
                 r["address"] or "—", r["phone"] or "—", " "]
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
    if source == SOURCE_SAMPLE:
        lines += ["", "> ⚠️ SAMPLE DATA: these clinics are fictional."]
    return "\n".join(lines) + "\n"


def why_this_score(view: pd.DataFrame, weights: dict[str, float]) -> None:
    """Contribution bar chart for one selected facility."""
    st.subheader("Why this score?")
    labels = [f"#{r} · {n}" for r, n in zip(view["rank"], view["name"])]
    choice = st.selectbox("Pick a facility", labels, index=0)
    row = view.iloc[labels.index(choice)]
    parts = pd.DataFrame(
        {
            "component": [COMPONENT_LABELS[c] for c in COMPONENTS],
            "points": [row[f"contrib_{c}"] for c in COMPONENTS],
            "max_points": [100 * weights[c] for c in COMPONENTS],
            "raw (0-1)": [row[c] for c in COMPONENTS],
        }
    )
    left, right = st.columns([3, 2])
    fig = px.bar(parts, x="points", y="component", orientation="h", text_auto=".1f",
                 range_x=[0, max(parts["max_points"].max(), 1)])
    fig.add_scatter(x=parts["max_points"], y=parts["component"], mode="markers",
                    marker={"symbol": "line-ns-open", "size": 18, "color": "#555"}, name="max possible")
    fig.update_layout(height=300, margin={"l": 0, "r": 0, "t": 30, "b": 0},
                      title=f"{row['name']}: {row['score']:.1f} / 100", showlegend=False)
    left.plotly_chart(fig, width="stretch")
    with right:
        st.markdown(
            f"**Category:** {row['category']} ({row['category_source']})  \n"
            f"**Facility type:** {row['facility_type']}"
            + (f" · {row['beds_num']:.0f} beds" if pd.notna(row["beds_num"]) else "") + "  \n"
            f"**Target-specialty neighbours ≤3 km:** {row['target_neighbours']}  \n"
            + (f"**Nearest existing site:** {row['nearest_site_km']:.1f} km  \n"
               if pd.notna(row.get("nearest_site_km")) else "**Nearest existing site:** none defined  \n")
            + f"**Area:** {row['area']}"
        )
        st.dataframe(parts.round(2), hide_index=True, width="stretch")


def render_ranked(view: pd.DataFrame, weights: dict[str, float], city: str, source: str) -> None:
    """Sortable ranked table, downloads and score explainer."""
    limit = min(MAX_TOP_N, len(view))
    top_n = st.slider("Show top N", 1, limit, min(DEFAULT_TOP_N, limit)) if limit > 1 else limit
    cols = ["rank", "tier", "name", "category", "category_source", "score", "breakdown",
            "area", "phone", "website", "address", "facility_type", "beds_num",
            "target_neighbours", "nearest_site_km"]
    st.dataframe(
        view[cols].head(top_n),
        hide_index=True,
        width="stretch",
        height=480,
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
            "breakdown": st.column_config.TextColumn("Score breakdown (points)", width="large"),
            "website": st.column_config.LinkColumn("Website"),
            "category_source": st.column_config.TextColumn("Cat. source"),
            "beds_num": st.column_config.NumberColumn("Beds", format="%.0f"),
            "target_neighbours": st.column_config.NumberColumn("Cluster (≤3 km)"),
            "nearest_site_km": st.column_config.NumberColumn("Nearest site km", format="%.1f"),
        },
    )
    slug = city.lower() if source != SOURCE_UPLOAD else "upload"
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Ranked list (CSV)", view[cols].to_csv(index=False),
                       file_name=f"clinicmapper_{slug}_ranked.csv", mime="text/csv", width="stretch")
    d2.download_button(f"⬇ Call sheet: top {CALL_SHEET_SIZE} (Markdown)",
                       call_sheet_markdown(view, city if source != SOURCE_UPLOAD else "uploaded data", source),
                       file_name=f"clinicmapper_{slug}_call_sheet.md", mime="text/markdown",
                       width="stretch")
    st.divider()
    why_this_score(view, weights)


def render_insights(view: pd.DataFrame) -> None:
    """Distribution, category mix and area charts."""
    c1, c2 = st.columns(2)
    hist = px.histogram(view, x="score", color="tier", nbins=25, color_discrete_map=TIER_COLORS,
                        category_orders={"tier": TIER_ORDER}, title="Score distribution")
    hist.update_layout(bargap=0.05, height=380)
    c1.plotly_chart(hist, width="stretch")
    mix = view.groupby(["tier", "category"]).size().reset_index(name="count")
    bar = px.bar(mix, x="tier", y="count", color="category", title="Category mix per tier",
                 color_discrete_map=CATEGORY_COLORS,
                 category_orders={"tier": TIER_ORDER, "category": CATEGORIES})
    bar.update_layout(barnorm="percent", yaxis_title="% of tier", height=380)
    c2.plotly_chart(bar, width="stretch")

    tier_a = view[view["tier"] == "A"]
    known = tier_a[tier_a["area"] != UNKNOWN_AREA]
    areas = known.groupby("area").agg(tier_a=("name", "size"), avg_score=("score", "mean"))
    areas = areas.sort_values(["tier_a", "avg_score"], ascending=False).head(AREA_CHART_TOP).reset_index()
    if areas.empty:
        st.info("No tier A facilities with a known area in the current view.")
    else:
        fig = px.bar(areas.iloc[::-1], x="tier_a", y="area", orientation="h", color="avg_score",
                     color_continuous_scale="Greens", title="Areas ranked by number of tier A facilities",
                     labels={"tier_a": "Tier A facilities", "avg_score": "Avg score"})
        fig.update_layout(height=max(300, 28 * len(areas)))
        st.plotly_chart(fig, width="stretch")
    unknown = (tier_a["area"] == UNKNOWN_AREA).sum()
    if unknown:
        st.caption(f"{unknown} tier A facilities have no area label (no nearby OSM suburb/neighbourhood).")
    src = view["category_source"].value_counts(normalize=True)
    st.caption(f"Category provenance: {src.get('tagged', 0):.0%} from OSM tags, "
               f"{src.get('inferred', 0):.0%} inferred from names.")


def main() -> None:
    """Page entry point."""
    opts = sidebar()
    title_city = opts["city"] if opts["mode"] != MODE_UPLOAD else "your data"
    st.title(f"ClinicMapper · {title_city}")
    st.caption("Ranks clinics and hospitals as outreach targets for a portable brain-stimulation "
               "device used in psychiatric and neurological care.")
    if opts["mode"] == MODE_SAMPLE:
        st.markdown(badge("SAMPLE DATA: fictional clinics, not real facilities", "#d9534f"),
                    unsafe_allow_html=True)

    raw, source = load_data(opts)
    if raw is None:
        return
    data = get_clean(raw)
    if data.empty:
        st.warning("No usable facilities (every row was missing a name or coordinates). "
                   "Try another city or data source.")
        return

    sites: pd.DataFrame = opts["sites"]  # type: ignore[assignment]
    weights = effective_weights(opts["weights"], has_sites=not sites.empty)  # type: ignore[arg-type]
    if sites.empty:
        st.info("No existing deployments defined, so the proximity weight is shared out across the other components.")
    scored = score_facilities(data, opts["weights"], sites)  # type: ignore[arg-type]
    view = scored[(scored["score"] >= opts["min_score"]) & scored["category"].isin(opts["specialties"])]

    kpi_row(view)
    if view.empty:
        st.warning("No facilities match the current filters. Lower the minimum score or add specialties.")
        return
    tab_map, tab_list, tab_ins = st.tabs(["🗺️ Map", "📋 Ranked list", "📊 Insights"])
    with tab_map:
        render_map(view, sites, str(opts["city"]))
    with tab_list:
        render_ranked(view, weights, str(opts["city"]), source)
    with tab_ins:
        render_insights(view)
    st.caption(f"{len(scored):,} facilities scored · tiers are relative to the whole dataset · "
               f"proximity weight {'active' if weights[COMP_PROXIMITY] > 0 else 'off'}")


main()
