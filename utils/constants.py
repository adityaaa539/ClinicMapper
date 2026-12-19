"""Central place for every tunable number and label used by ClinicMapper.

Keeping these here (instead of scattered through the code) makes the scoring
heuristic auditable: a reviewer can read this one file to see every assumption.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
CACHE_DIR: Path = DATA_DIR / "cache"
SAMPLE_DIR: Path = DATA_DIR / "sample"
SAMPLE_CSV: Path = SAMPLE_DIR / "clinics.csv"

# ---------------------------------------------------------------------------
# Cities: bounding boxes as (south, west, north, east) and a map centre.
# Boxes are deliberately generous so they cover the urban agglomeration.
# ---------------------------------------------------------------------------
CITY_BBOXES: dict[str, tuple[float, float, float, float]] = {
    "Jaipur": (26.77, 75.65, 27.03, 75.95),
    "Delhi": (28.40, 76.84, 28.88, 77.35),
    "Pune": (18.42, 73.74, 18.64, 73.98),
    "Bangalore": (12.83, 77.46, 13.14, 77.78),
    "Mumbai": (18.89, 72.77, 19.27, 72.99),
    "Hyderabad": (17.28, 78.30, 17.56, 78.62),
}
CITIES: list[str] = list(CITY_BBOXES)

# ---------------------------------------------------------------------------
# Overpass API
# ---------------------------------------------------------------------------
OVERPASS_ENDPOINTS: list[str] = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
OVERPASS_QUERY_TIMEOUT_S: int = 120  # server-side [timeout:] setting
HTTP_TIMEOUT_S: int = 150  # client-side; must exceed the server timeout
HTTP_RETRIES_PER_ENDPOINT: int = 2
HTTP_BACKOFF_BASE_S: float = 3.0  # wait = base * 2**attempt
USER_AGENT: str = "ClinicMapper/0.1 (open-source healthcare outreach planning tool)"

# healthcare=* values that are never outreach targets for a clinical device.
EXCLUDED_HEALTHCARE_VALUES: list[str] = [
    "pharmacy",
    "dentist",
    "optometrist",
    "laboratory",
    "blood_donation",
    "blood_bank",
    "sample_collection",
    "audiologist",
    "podiatrist",
    "dialysis",
    "birthing_centre",
    "vaccination_centre",
]
# Place types used to label facilities with a neighbourhood/area name.
AREA_PLACE_TYPES: list[str] = ["suburb", "neighbourhood", "quarter"]
AREA_MAX_DISTANCE_KM: float = 4.0  # beyond this we don't trust the nearest place label
UNKNOWN_AREA: str = "Unknown area"

# ---------------------------------------------------------------------------
# Data schema
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS: list[str] = ["name", "lat", "lon"]
OPTIONAL_COLUMNS: list[str] = [
    "osm_id",
    "city",
    "address",
    "area",
    "phone",
    "website",
    "speciality_raw",
    "amenity",
    "healthcare",
    "operator",
    "beds",
    "emergency",
]
ALL_COLUMNS: list[str] = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

SOURCE_OSM: str = "OpenStreetMap"
SOURCE_SAMPLE: str = "Sample (fictional)"
SOURCE_UPLOAD: str = "Uploaded CSV"

# ---------------------------------------------------------------------------
# Cleaning / categories
# ---------------------------------------------------------------------------
DEDUPE_COORD_DECIMALS: int = 3  # ~110 m at Indian latitudes

CAT_PSYCHIATRY: str = "psychiatry"
CAT_NEUROLOGY: str = "neurology"
CAT_DEADDICTION: str = "de-addiction"
CAT_MULTISPECIALTY: str = "multispecialty hospital"
CAT_GENERAL: str = "general clinic"
CAT_OTHER: str = "other"
CATEGORIES: list[str] = [
    CAT_PSYCHIATRY,
    CAT_NEUROLOGY,
    CAT_DEADDICTION,
    CAT_MULTISPECIALTY,
    CAT_GENERAL,
    CAT_OTHER,
]
TARGET_CATEGORIES: set[str] = {CAT_PSYCHIATRY, CAT_NEUROLOGY, CAT_DEADDICTION}

CATEGORY_COLORS: dict[str, str] = {
    CAT_PSYCHIATRY: "#6a3d9a",
    CAT_NEUROLOGY: "#1f78b4",
    CAT_DEADDICTION: "#e31a1c",
    CAT_MULTISPECIALTY: "#33a02c",
    CAT_GENERAL: "#fdbf6f",
    CAT_OTHER: "#b2b2b2",
}

CATEGORY_SOURCE_TAGGED: str = "tagged"
CATEGORY_SOURCE_INFERRED: str = "inferred"

# Values of healthcare:speciality (or similar) mapped to categories.
# Order matters: earlier categories win when a facility lists several.
# De-addiction comes first: "psychiatry;addiction" is a de-addiction centre.
SPECIALITY_TAG_KEYWORDS: dict[str, list[str]] = {
    CAT_DEADDICTION: ["addiction", "substance"],
    CAT_PSYCHIATRY: ["psychiatr", "psycholog", "psychotherap", "mental"],
    CAT_NEUROLOGY: ["neurolog", "neurosurg", "neuro"],
}
# Regexes applied to the facility *name* when tags don't settle the category.
NAME_KEYWORD_PATTERNS: dict[str, list[str]] = {
    CAT_DEADDICTION: [
        r"de-?addiction",
        r"nasha\s*mukti",
        r"\brehab",
        r"recovery",
        r"sober",
    ],
    CAT_PSYCHIATRY: [
        r"psychiatr",
        r"psycholog",
        r"\bmind\b",
        r"mental",
        r"\bmanas",
        r"behaviou?ral",
        r"wellbeing",
    ],
    CAT_NEUROLOGY: [r"neuro", r"brain", r"stroke", r"epilep", r"parkinson"],
    CAT_MULTISPECIALTY: [
        r"hospital",
        r"multi\s*-?\s*speciality",
        r"multi\s*-?\s*specialty",
        r"medical college",
        r"nursing home",
        r"\bAIIMS\b",
        r"medical institute",
    ],
    CAT_GENERAL: [
        r"clinic",
        r"dispensary",
        r"polyclinic",
        r"health cent(re|er)",
        r"medical cent(re|er)",
        r"\bdr\.?\s",
        r"doctor",
    ],
}

# healthcare=* values that settle the category on their own (tagged).
HEALTHCARE_VALUE_CATEGORIES: dict[str, str] = {
    "psychotherapist": CAT_PSYCHIATRY,
    "counselling": CAT_PSYCHIATRY,
    "psychiatrist": CAT_PSYCHIATRY,
    "alternative": CAT_OTHER,
    "physiotherapist": CAT_OTHER,
    "dentist": CAT_OTHER,
    "hospice": CAT_OTHER,
    "optometrist": CAT_OTHER,
}
# Single-specialty fields that are not targets for a neuro-psychiatric device.
# Matched against speciality tags (tagged) and names (inferred) once no target
# specialty matched; they map the facility to "other".
NON_TARGET_SPECIALITY_KEYWORDS: list[str] = [
    "ophthalm", "optometr", "homeopath", "homoeopath", "otolaryng", "dent", "orthodont",
    "dermat", "cosmet", "physio", "fertility", "ayurved", "unani", "siddha", "dialysis",
]
NON_TARGET_NAME_PATTERN: str = (
    r"dental|dentist|\beye\b|ophthalm|optic|\bskin\b|derma|cosmetic|\bhair\b|laser|"
    r"ayur|homo?eo|homeopath|unani|siddha|physio|\bENT\b|child|paediat|pediat|"
    r"gyn|maternity|\bIVF\b|fertility|fracture|ortho|dialysis|veterinar|\bpet\b|"
    r"path(ology)? lab|\blab\b|diagnostic"
)

# "Rehab" in these contexts is physical rehabilitation, not de-addiction.
DEADDICTION_EXCLUDE_PATTERN: str = r"physio|ortho|cardiac|spine|stroke"

# Facility type, derived from amenity / healthcare tags.
FT_HOSPITAL: str = "hospital"
FT_CLINIC: str = "clinic"
FT_DOCTORS: str = "doctors"
FT_UNKNOWN: str = "unknown"

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
COMP_SPECIALTY: str = "specialty_fit"
COMP_SIZE: str = "size"
COMP_REACH: str = "reachability"
COMP_PROXIMITY: str = "proximity"
COMP_CLUSTER: str = "cluster_density"
COMPONENTS: list[str] = [COMP_SPECIALTY, COMP_SIZE, COMP_REACH, COMP_PROXIMITY, COMP_CLUSTER]
COMPONENT_LABELS: dict[str, str] = {
    COMP_SPECIALTY: "Specialty fit",
    COMP_SIZE: "Size signal",
    COMP_REACH: "Reachability",
    COMP_PROXIMITY: "Proximity to existing sites",
    COMP_CLUSTER: "Cluster density",
}
COMPONENT_SHORT: dict[str, str] = {
    COMP_SPECIALTY: "Spec",
    COMP_SIZE: "Size",
    COMP_REACH: "Reach",
    COMP_PROXIMITY: "Prox",
    COMP_CLUSTER: "Clust",
}
# Default slider positions (percent). They are re-normalised to sum to 1.
DEFAULT_WEIGHTS: dict[str, int] = {
    COMP_SPECIALTY: 40,
    COMP_SIZE: 15,
    COMP_REACH: 15,
    COMP_PROXIMITY: 15,
    COMP_CLUSTER: 15,
}

SPECIALTY_FIT: dict[str, float] = {
    CAT_PSYCHIATRY: 1.0,
    CAT_NEUROLOGY: 1.0,
    CAT_DEADDICTION: 0.9,
    CAT_MULTISPECIALTY: 0.6,
    CAT_GENERAL: 0.25,
    CAT_OTHER: 0.1,
}

# Size: if beds are known we use a log scale saturating at BEDS_SATURATION.
BEDS_SATURATION: int = 500
SIZE_BY_FACILITY_TYPE: dict[str, float] = {
    FT_HOSPITAL: 0.7,
    FT_CLINIC: 0.4,
    FT_DOCTORS: 0.25,
    FT_UNKNOWN: 0.2,
}

REACH_PHONE_POINTS: float = 0.6
REACH_WEBSITE_POINTS: float = 0.4

# Proximity decays linearly to zero at this distance from the nearest site.
PROXIMITY_MAX_KM: float = 25.0

CLUSTER_RADIUS_KM: float = 3.0
CLUSTER_SATURATION: int = 5  # this many target-specialty neighbours = full score

# Tiers: A = top 20 %, B = next 30 %, C = rest.
TIER_A_SHARE: float = 0.20
TIER_B_SHARE: float = 0.30
TIER_COLORS: dict[str, str] = {"A": "#1a9850", "B": "#fdae61", "C": "#9e9e9e"}

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
EARTH_RADIUS_KM: float = 6371.0088
CALL_SHEET_SIZE: int = 25
DEFAULT_TOP_N: int = 50
MAX_TOP_N: int = 500
MAP_MAX_MARKERS: int = 1500
MAP_DEFAULT_ZOOM: int = 12
MAP_TILES: str = "OpenStreetMap"  # free; CartoDB tiles now need an API key
AREA_CHART_TOP: int = 15
