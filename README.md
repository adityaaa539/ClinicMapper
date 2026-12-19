# ClinicMapper

**Find and rank clinics and hospitals in Indian cities as outreach targets for a portable brain-stimulation device used in psychiatric and neurological care.**

A founder selling a clinical device has to decide whom to call first. ClinicMapper pulls real facilities from OpenStreetMap, sorts them into specialty categories, and ranks them with a transparent score whose weights you can adjust. The result is a tiered outreach list, a map, and a one-page call sheet you can print.

> Built with Streamlit, pandas, plotly and folium. No paid APIs, no API keys, no scraping.

---

## Features

- **Three data sources, never mixed**
  - **Live data:** facilities from OpenStreetMap through the free Overpass API for Jaipur, Delhi, Pune, Bangalore, Mumbai or Hyderabad. Results are cached in `data/cache/<city>.csv`, so repeat runs are instant and work offline.
  - **Sample data:** about 80 fictional clinics per city, made by `seed.py`. A red **SAMPLE DATA** badge is shown whenever this mode is on.
  - **Upload:** your own CSV with the same columns (a template can be downloaded from the sidebar).
- **Cleaning:** drops rows without a name or coordinates, de-duplicates on (normalised name, lat/lon rounded to about 110 m), and maps each facility to *psychiatry, neurology, de-addiction, multispecialty hospital, general clinic* or *other*. A `category_source` column says whether the category came from OSM tags (`tagged`) or from keywords in the name (`inferred`).
- **Adjustable scoring:** five weighted components on 0–1 scales, combined into a 0–100 score. Every score has a "Why this score?" breakdown.
- **Tiers:** A (top 20 %), B (next 30 %), C (rest).
- **UI:**
  - KPI row.
  - Map: markers coloured by tier, optional heatmap, existing sites shown as stars.
  - Ranked list: sortable, with CSV and Markdown call-sheet downloads.
  - Insights: score distribution, category mix per tier, and areas ranked by number of tier A facilities.

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11+ is recommended. The sample data is already included. To regenerate it:

```bash
python seed.py
```

Run the tests:

```bash
pytest
```

The first live fetch for a city can take 30–90 s while Overpass answers. After that the city loads from `data/cache/`. Use **↻ Re-download** in the sidebar to refresh it.

## Architecture

```
app.py               Streamlit UI: sidebar, KPIs, Map / Ranked list / Insights tabs
seed.py              Generates fictional sample clinics -> data/sample/clinics.csv
utils/
  constants.py       Every tunable number: bboxes, weights, category keywords, tier shares
  fetch.py           Overpass query + retries + endpoint fallback, CSV cache, sample/upload loaders
  clean.py           Drop unusable rows, de-duplicate, categorise (tagged vs inferred), parse beds
  geo.py             Haversine (scalar + vectorised), nearest-site distance, neighbour counts
  score.py           Component functions, weight normalisation, tiers, breakdown text
data/
  cache/             Live OSM results per city (git-ignored, regenerated on demand)
  sample/            Fictional sample data (committed)
tests/               pytest: geo, cleaning, scoring/tiers, offline fetch/parse
```

Data flow: **load** (`fetch`) → **clean** (`clean`) → **score** (`score` + `geo`) → **filter and display** (`app`). Tiers are computed on the whole dataset before the sidebar filters are applied, so a tier keeps the same meaning while you filter.

### The Overpass query

The query asks for `nwr` (nodes, ways and relations) inside the city's bounding box that are tagged `amenity=clinic|hospital|doctors` or carry any `healthcare=*` tag. A short list of non-targets (pharmacy, dentist, optometrist, laboratory and similar; see `EXCLUDED_HEALTHCARE_VALUES`) is left out. Ways and relations are reduced to their centre point. The same request also fetches `place=suburb|neighbourhood|quarter` nodes. Each facility without an `addr:suburb` tag is given the name of the nearest place node within 4 km, and that label drives the "areas" chart.

Requests send a descriptive User-Agent, retry with exponential backoff, and fall back to public mirrors. If every attempt fails, the app uses the cached copy when there is one. Otherwise it shows a friendly message suggesting Sample mode.

## How scoring works

Each facility *i* gets five components, each scaled to [0, 1]:

| Component | Definition |
|---|---|
| **Specialty fit** `c_spec` | psychiatry 1.0, neurology 1.0, de-addiction 0.9, multispecialty hospital 0.6, general clinic 0.25, other 0.1 |
| **Size signal** `c_size` | If beds are known: `min(1, ln(1+beds) / ln(1+500))`. Otherwise a facility-type prior: hospital 0.7, clinic 0.4, doctor's practice 0.25, unknown 0.2 |
| **Reachability** `c_reach` | 0.6 if a phone is listed, plus 0.4 if a website is listed |
| **Proximity** `c_prox` | `max(0, 1 − d / 25 km)`, where *d* is the haversine distance to the nearest existing deployment |
| **Cluster density** `c_clust` | `min(1, n / 5)`, where *n* is the number of *other* psychiatry, neurology or de-addiction facilities within 3 km |

The sidebar weights `w_k` are normalised to sum to 1, and then:

```
score_i = 100 × Σ_k  w_k · c_k,i          (Σ_k w_k = 1, so 0 ≤ score ≤ 100)
```

- If no existing deployments are defined, proximity is undefined. Its weight is set to 0 and the other weights are re-normalised, rather than giving every facility the same meaningless value.
- Each component's contribution `100 · w_k · c_k,i` is stored. These contributions are what the "Score breakdown" column and the "Why this score?" chart show.
- **Tiers** come from rank: the top ⌈20 % · N⌉ are A, the next 30 % are B, and the rest are C.

All the numbers above live in `utils/constants.py`.

## Limitations (please read)

- **OSM completeness varies a lot.** Many Indian clinics are missing from OpenStreetMap, or listed without phone, website, speciality or beds. A missing facility can't be ranked, and a sparse listing scores lower on reachability and size than it may deserve.
- **Categories are partly inferred.** When `healthcare:speciality` is absent (it usually is), the category comes from keywords in the name ("psychiatric", "mind", "manas", "neuro", "nasha mukti", "rehab", "hospital", ...). That's a heuristic. "Sunrise Hospital" may well have a strong psychiatry department that the name doesn't reveal. The `category_source` column shows which rows were inferred.
- **The score is a heuristic, not ground truth.** The weights encode assumptions about what makes a good target. They haven't been learned from real sales outcomes.
- **Areas are approximate.** They come from the nearest OSM place node, not from administrative boundaries.
- **Bounding boxes are rectangles**, so they include some peri-urban areas and cut off others.
- **Sample data is fictional.** Facility names, phone numbers (`+91-000-555-XXXX`) and websites (`example.com`) are invented. Only the neighbourhood names and approximate coordinates are real.
- Public Overpass servers are rate-limited and sometimes overloaded. If a fetch fails, wait a minute and retry.

## Screenshots

All screenshots use live OpenStreetMap data for Jaipur (833 facilities after cleaning), default weights and one example existing site.

### Map
Markers coloured by tier (green A, orange B, grey C). The star is an existing deployment. Click a marker for name, category, score, phone and website.

![Map tab](docs/map.jpg)

### Ranked list
A sortable table with a per-component score breakdown, plus CSV and call-sheet downloads.

![Ranked list tab](docs/ranked.png)

### Why this score?
Pick any facility to see how many points each component contributed, against the maximum that component can give.

![Why this score breakdown](docs/why_score.png)

### Insights
Score distribution by tier and the category mix within each tier:

![Insights tab](docs/insights.png)

Areas ranked by number of tier A facilities:

![Areas chart](docs/areas.png)

## What I'd do next

1. **Better source data:** add facility and specialist data from official exports, such as the National Medical Commission (NMC) registry and Practo's partner or official data feeds where licensing allows. Match those records to OSM facilities so specialty and doctor counts come from records rather than guesses.
2. **Learn the weights:** log outreach outcomes (contacted → demo → pilot → purchase) and fit the weights, or a simple logistic model, to real conversions instead of hand-set priors.
3. Add psychiatrist and neurologist head-counts per facility as a stronger size and fit signal.
4. Add a CRM-style status column (called / follow-up / not interested) that persists between sessions.
5. Use administrative ward boundaries for area roll-ups and drive-time isochrones instead of straight-line distance.
6. Extend to more cities (bounding boxes from OSM boundary relations rather than hand-set boxes).

## Data licence

Live data © OpenStreetMap contributors, available under the [Open Database License (ODbL)](https://www.openstreetmap.org/copyright).
