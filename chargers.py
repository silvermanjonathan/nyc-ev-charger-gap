"""chargers.py: download the charger data and count public ports per community district.

Usage (repo folder, venv active):
    python chargers.py               # print every district's counts from the files in data/
    python chargers.py --download    # first save today's copies of both files in data/

Each download is a dated snapshot, like the budget-request register. The tools read the one
named by SNAPSHOT, so a new download changes no answers until you change that date.

Placing a station is point-in-polygon: its longitude and latitude are tested against the
district shapes, so each count is exact for the coordinates given (unlike a ZIP crosswalk).
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from shapely import STRtree
from shapely.geometry import Point, shape

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"  # git-ignored
SNAPSHOT = date(2026, 12, 22)

STATIONS_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"
BOUNDARIES_URL = "https://data.cityofnewyork.us/resource/5crt-au7u.geojson"
BOROUGH_BY_DIGIT = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}
NYC_ZIP_PREFIXES = {"100", "101", "102", "103", "104", "111", "112", "113", "114", "116"}
SHORE_DEGREES = 0.002  # about 170-220 m in New York
OPEN, PLANNED, CLOSED = "E", "P", "T"  # AFDC status codes; T is temporarily unavailable


def stations_path(day=SNAPSHOT):
    return DATA_DIR / f"afdc_stations_ny_{day:%Y%m%d}.json"


def boundaries_path(day=SNAPSHOT):
    return DATA_DIR / f"community_districts_{day:%Y%m%d}.geojson"


def fetch_json(url, **params):
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=120) as response:
        return json.load(response)


def download():
    """Save every electric station in New York State, whatever its status or access, so the rules
    below decide what counts and can be checked. DEMO_KEY is the API's public trial key."""
    stations = fetch_json(STATIONS_URL, api_key=os.environ.get("NREL_API_KEY", "DEMO_KEY"),
                          fuel_type="ELEC", state="NY", limit="all")
    boundaries = fetch_json(BOUNDARIES_URL, **{"$limit": 500})
    today = date.today()
    DATA_DIR.mkdir(exist_ok=True)
    stations_path(today).write_text(json.dumps(stations), encoding="utf-8")
    boundaries_path(today).write_text(json.dumps(boundaries), encoding="utf-8")
    print(f"Saved {stations_path(today).name} and {boundaries_path(today).name}")
    if today != SNAPSHOT:
        print(f"The tools still read the {SNAPSHOT} files. To use these, change SNAPSHOT.")


def is_district(code):
    """The boundary file also has shapes for parks and airports, numbered past the 18 districts
    a borough can have (164 is Central Park). No community board covers them."""
    return 1 <= int(code[1:]) <= 18


def load_boundaries(path):
    """{three-digit code: shape} for every shape in the file, parks and airports included."""
    features = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
    return {str(int(float(f["properties"]["boro_cd"]))): shape(f["geometry"]) for f in features}


def place(stations, boundaries):
    """[(station, code or None)]: the shape each station falls in, None when it's outside the city.

    The shapes stop at the shoreline, so a charger on a pier is in none of them. A station with a
    New York City ZIP code goes to the nearest shape if that's within SHORE_DEGREES. The ZIP
    check keeps out stations just over the line in Nassau and Westchester.
    """
    codes = sorted(boundaries)
    tree = STRtree([boundaries[code] for code in codes])
    placed = []
    for station in stations:
        point = Point(station["longitude"], station["latitude"])
        hits = tree.query(point, predicate="intersects")
        if not len(hits) and (station["zip"] or "")[:3] in NYC_ZIP_PREFIXES:
            hits = tree.query_nearest(point, max_distance=SHORE_DEGREES)
        # A point on a shared edge touches two shapes; the lowest code gets it, so it counts once.
        placed.append((station, codes[min(hits)] if len(hits) else None))
    return placed


def summarize(stations):
    """Port counts for one place's public stations. AFDC leaves a level a station doesn't have empty."""
    def total(field, status):
        return sum(s[field] or 0 for s in stations if s["status_code"] == status)

    def both_levels(status):
        return total("ev_level2_evse_num", status) + total("ev_dc_fast_num", status)

    return {
        "ports": both_levels(OPEN),
        "level2_ports": total("ev_level2_evse_num", OPEN),
        "dc_fast_ports": total("ev_dc_fast_num", OPEN),
        "listings": sum(s["status_code"] == OPEN for s in stations),
        "ports_temporarily_closed": both_levels(CLOSED),
        "ports_planned": both_levels(PLANNED),
    }


def load_counts(stations_file=None, boundaries_file=None):
    """{"districts": {code: counts}, "parks_and_airports": counts}, for public stations only.
    All 59 districts are there, including those with no ports."""
    data = json.loads(Path(stations_file or stations_path()).read_text(encoding="utf-8"))
    boundaries = load_boundaries(boundaries_file or boundaries_path())
    public = [s for s in data["fuel_stations"] if s["access_code"] == "public"]
    by_code = {code: [] for code in sorted(boundaries)}
    for station, code in place(public, boundaries):
        if code:
            by_code[code].append(station)
    return {
        "districts": {code: summarize(found) for code, found in by_code.items() if is_district(code)},
        "parks_and_airports": summarize(
            [s for code, found in by_code.items() if not is_district(code) for s in found]),
    }


def main(argv):
    if "--download" in argv:
        download()
    counts = load_counts()
    print(f"Public ports by district, {SNAPSHOT} files")
    for code, row in counts["districts"].items():
        print(code, row)
    print("Parks and airports:", counts["parks_and_airports"])


if __name__ == "__main__":
    main(sys.argv[1:])
