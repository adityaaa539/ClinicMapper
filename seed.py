"""Generate fictional sample clinics for every supported city.

Run:  python seed.py

Writes ``data/sample/clinics.csv``. Every facility is invented: names are
assembled from generic words, phone numbers use the non-dialable pattern
``+91-000-555-XXXX`` and websites use the reserved ``example.com`` domain.
Neighbourhood names and rough coordinates are real so the map looks sensible.
A couple of duplicate rows per city are added on purpose so the cleaning step
has something to do.
"""

from __future__ import annotations

import random
import re

import pandas as pd

from utils.constants import (
    ALL_COLUMNS,
    CAT_DEADDICTION,
    CAT_GENERAL,
    CAT_MULTISPECIALTY,
    CAT_NEUROLOGY,
    CAT_OTHER,
    CAT_PSYCHIATRY,
    SAMPLE_CSV,
)

RANDOM_SEED = 42
CLINICS_PER_CITY = 80
DUPLICATES_PER_CITY = 2
JITTER_DEG = 0.018  # ~2 km scatter around a neighbourhood centre
P_SPECIALITY_TAGGED = 0.4
P_AMENITY_MISSING = 0.1
P_PHONE = 0.7
P_WEBSITE = 0.4
P_BEDS_KNOWN_HOSPITAL = 0.6
P_BEDS_KNOWN_INPATIENT = 0.35
P_EMERGENCY = 0.5

NEIGHBOURHOODS: dict[str, dict[str, tuple[float, float]]] = {
    "Jaipur": {
        "C-Scheme": (26.9124, 75.8016), "Malviya Nagar": (26.8549, 75.8243),
        "Vaishali Nagar": (26.9116, 75.7428), "Mansarovar": (26.8504, 75.7626),
        "Raja Park": (26.8987, 75.8302), "Durgapura": (26.8530, 75.7920),
        "Bani Park": (26.9290, 75.7930), "Jagatpura": (26.8270, 75.8620),
        "Sodala": (26.9050, 75.7760), "Vidhyadhar Nagar": (26.9600, 75.7800),
    },
    "Delhi": {
        "Connaught Place": (28.6315, 77.2167), "Saket": (28.5245, 77.2066),
        "Rohini": (28.7383, 77.0822), "Dwarka": (28.5921, 77.0460),
        "Lajpat Nagar": (28.5677, 77.2433), "Karol Bagh": (28.6519, 77.1909),
        "Janakpuri": (28.6219, 77.0878), "Mayur Vihar": (28.6080, 77.2950),
        "Pitampura": (28.7034, 77.1318), "Vasant Kunj": (28.5200, 77.1580),
    },
    "Pune": {
        "Kothrud": (18.5074, 73.8077), "Shivajinagar": (18.5308, 73.8475),
        "Koregaon Park": (18.5362, 73.8940), "Hadapsar": (18.5089, 73.9260),
        "Aundh": (18.5590, 73.8078), "Baner": (18.5590, 73.7868),
        "Viman Nagar": (18.5679, 73.9143), "Deccan": (18.5167, 73.8411),
        "Wakad": (18.5975, 73.7600), "Kharadi": (18.5515, 73.9348),
    },
    "Bangalore": {
        "Indiranagar": (12.9719, 77.6412), "Koramangala": (12.9352, 77.6245),
        "Jayanagar": (12.9250, 77.5938), "Whitefield": (12.9698, 77.7500),
        "Malleshwaram": (13.0035, 77.5709), "HSR Layout": (12.9116, 77.6474),
        "Hebbal": (13.0358, 77.5970), "Basavanagudi": (12.9406, 77.5738),
        "Electronic City": (12.8452, 77.6602), "Rajajinagar": (12.9910, 77.5520),
    },
    "Mumbai": {
        "Andheri": (19.1136, 72.8697), "Bandra": (19.0596, 72.8295),
        "Dadar": (19.0178, 72.8478), "Borivali": (19.2307, 72.8567),
        "Powai": (19.1176, 72.9060), "Chembur": (19.0522, 72.9005),
        "Colaba": (18.9067, 72.8147), "Goregaon": (19.1663, 72.8526),
        "Malad": (19.1874, 72.8484), "Worli": (19.0176, 72.8162),
    },
    "Hyderabad": {
        "Banjara Hills": (17.4156, 78.4347), "Jubilee Hills": (17.4326, 78.4071),
        "Gachibowli": (17.4401, 78.3489), "Secunderabad": (17.4399, 78.4983),
        "Kukatpally": (17.4948, 78.3996), "Madhapur": (17.4483, 78.3915),
        "Begumpet": (17.4447, 78.4664), "Ameerpet": (17.4375, 78.4482),
        "Dilsukhnagar": (17.3687, 78.5247), "Kondapur": (17.4690, 78.3640),
    },
}

PREFIXES = [
    "Sahyog", "Aarogya", "Shanti", "Prerna", "Sukoon", "Navjeevan", "Sanjeevani", "Asha",
    "Arpan", "Samarth", "Udaan", "Disha", "Swasthya", "Kalpataru", "Anand", "Seva",
    "Jeevan", "Nirmal", "Pragati", "Vatsalya", "Sparsh", "Ujjwal", "Saksham", "Amrit",
]
SURNAMES = [
    "Sharma", "Mehra", "Iyer", "Rao", "Kulkarni", "Reddy", "Gupta", "Nair", "Joshi",
    "Banerjee", "Khan", "Singh", "Patil", "Menon", "Desai", "Chatterjee",
]
STREETS = ["Main Road", "Station Road", "Ring Road", "MG Road", "Link Road", "1st Cross", "Sector 4"]

# (share of facilities, name templates, amenity tag, speciality tag values)
CATEGORY_SPECS: dict[str, tuple[float, list[str], str, list[str]]] = {
    CAT_PSYCHIATRY: (
        0.12,
        ["{p} Mind Care Clinic", "{p} Psychiatric Centre", "{p} Mental Wellness Clinic",
         "Manas {p} Clinic", "Dr. {s} Psychiatry Clinic"],
        "clinic", ["psychiatry", "psychiatry;psychology"],
    ),
    CAT_NEUROLOGY: (
        0.10,
        ["{p} Neuro Clinic", "{p} Brain & Spine Centre", "Dr. {s} Neurology Clinic",
         "{p} Neurosciences Institute"],
        "clinic", ["neurology", "neurology;neurosurgery"],
    ),
    CAT_DEADDICTION: (
        0.08,
        ["{p} De-Addiction Centre", "{p} Nasha Mukti Kendra", "{p} Recovery & Rehab Centre"],
        "clinic", ["addiction", "psychiatry;addiction"],
    ),
    CAT_MULTISPECIALTY: (
        0.22,
        ["{p} Multispeciality Hospital", "{p} Hospital", "{p} Nursing Home", "{p} Medical Institute"],
        "hospital", ["general;cardiology", "general;orthopaedics"],
    ),
    CAT_GENERAL: (
        0.38,
        ["{p} Clinic", "{p} Family Health Centre", "Dr. {s}'s Clinic", "{p} Polyclinic"],
        "clinic", ["general"],
    ),
    CAT_OTHER: (
        0.10,
        ["{p} Physiotherapy Centre", "{p} Diagnostics", "{p} Ayurveda Kendra", "{p} Physio Rehab Centre"],
        "", ["physiotherapy"],
    ),
}
INPATIENT_CATEGORIES = {CAT_PSYCHIATRY, CAT_DEADDICTION, CAT_NEUROLOGY}


def _slug(name: str) -> str:
    """URL-safe slug for a fictional website."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _unique_name(rng: random.Random, templates: list[str], used: set[str]) -> str:
    """Draw a facility name not yet used in this city."""
    for _ in range(200):
        name = rng.choice(templates).format(p=rng.choice(PREFIXES), s=rng.choice(SURNAMES))
        if name not in used:
            used.add(name)
            return name
    raise RuntimeError("Ran out of unique names; add more PREFIXES")


def _pick_category(rng: random.Random) -> str:
    """Draw a category according to CATEGORY_SPECS shares."""
    cats = list(CATEGORY_SPECS)
    return rng.choices(cats, weights=[CATEGORY_SPECS[c][0] for c in cats])[0]


def make_clinic(rng: random.Random, city: str, idx: int, used: set[str]) -> dict[str, object]:
    """Create one fictional facility row."""
    category = _pick_category(rng)
    _, templates, amenity, spec_values = CATEGORY_SPECS[category]
    name = _unique_name(rng, templates, used)
    area, (lat0, lon0) = rng.choice(list(NEIGHBOURHOODS[city].items()))
    if name.startswith("Dr.") and amenity == "clinic":
        amenity = "doctors"
    beds: int | None = None
    if amenity == "hospital" and rng.random() < P_BEDS_KNOWN_HOSPITAL:
        beds = rng.randint(30, 400)
    elif category in INPATIENT_CATEGORIES and rng.random() < P_BEDS_KNOWN_INPATIENT:
        beds = rng.randint(8, 60)
    return {
        "osm_id": f"sample/{city.lower()}/{idx}",
        "city": city,
        "name": name,
        "lat": round(lat0 + rng.uniform(-JITTER_DEG, JITTER_DEG), 6),
        "lon": round(lon0 + rng.uniform(-JITTER_DEG, JITTER_DEG), 6),
        "address": f"{rng.randint(1, 250)}, {rng.choice(STREETS)}, {area}, {city}",
        "area": area,
        "phone": f"+91-000-555-{rng.randint(0, 9999):04d}" if rng.random() < P_PHONE else "",
        "website": f"https://{_slug(name)}.example.com" if rng.random() < P_WEBSITE else "",
        "speciality_raw": rng.choice(spec_values) if rng.random() < P_SPECIALITY_TAGGED else "",
        "amenity": "" if rng.random() < P_AMENITY_MISSING else amenity,
        "healthcare": "",
        "operator": "",
        "beds": beds if beds is not None else "",
        "emergency": ("yes" if rng.random() < P_EMERGENCY else "no") if amenity == "hospital" else "",
    }


def generate(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate the full sample dataset for all cities."""
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    for city in NEIGHBOURHOODS:
        used: set[str] = set()
        city_rows = [make_clinic(rng, city, i, used) for i in range(CLINICS_PER_CITY)]
        for dup in rng.sample(city_rows, DUPLICATES_PER_CITY):
            twin = dict(dup)
            twin["name"] = dup["name"].upper()  # same place, different casing
            twin["phone"] = ""
            rows.append(twin)
        rows.extend(city_rows)
    return pd.DataFrame(rows, columns=ALL_COLUMNS)


def main() -> None:
    """Write the sample CSV."""
    df = generate()
    SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAMPLE_CSV, index=False)
    print(f"Wrote {len(df)} fictional facilities to {SAMPLE_CSV}")


if __name__ == "__main__":
    main()
