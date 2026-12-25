"""registrations.py: download the EV registration data and estimate EVs per community district.

Usage (repo folder, venv active):
    python registrations.py               # print every district's estimates from the files in data/
    python registrations.py --download    # first save today's copies of both files in data/

Like chargers.py, each download is a dated snapshot and the tools read the one named by SNAPSHOT.

The state's file gives a vehicle's ZIP code, not its address. ZIP codes cross district lines, so
each ZIP's EVs are shared out by where its homes are: if 70% of a ZIP's homes are in one district,
that district gets 70% of its EVs. The homes come from PLUTO, the city's list of tax lots, which
has a ZIP code, a district and a number of homes for each lot. The results are estimates.
"""
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import chargers

SNAPSHOT = date(2026, 12, 25)
DMV_UPDATED = date(2026, 12, 2)  # when the state last updated the file; --download prints it
PLUTO_VERSION = "26v3"           # the city's release name; --download prints it

DMV_URL = "https://data.ny.gov/resource/w4pv-hbkt.json"
DMV_ABOUT_URL = "https://data.ny.gov/api/views/w4pv-hbkt.json"
PLUTO_URL = "https://data.cityofnewyork.us/resource/64uk-42ks.json"
ROW_LIMIT = 50000

NYC_COUNTIES = {"NEW YORK", "BRONX", "KINGS", "QUEENS", "RICHMOND"}

# Registration classes, from the dataset's data dictionary. Every class not named here is a
# passenger plate or one of the many special plates on people's own cars (doctors, veterans, sports).
FOR_HIRE = {"OMT", "OML", "OMV"}  # taxi, livery, vanity omnibus
FLEET = {"PSD", "STA",                                       # city and state government
         "COM", "CSP", "HAC", "AGR", "FAR", "IRP", "SPC", "TOW", "TRC", "DLR", "TRA", "THC", "CHC",
         "OMR", "OMF", "OMO", "SCL", "AMB",                  # buses, school cars, ambulances
         "OMS"}                                              # rental cars
NOT_CARS = {"MOT", "HSM", "ORM", "MCD", "LMA", "LMB", "LMC", "ATV", "LUA"}  # motorcycles, mopeds, ATVs, carts

SPLIT_ZIP = 0.95  # a ZIP is split when no single district has this share of its homes
ROUGH = 0.20      # an estimate is rough when sharing by tax lots instead of homes moves it more than this


def registrations_path(day=SNAPSHOT):
    return chargers.DATA_DIR / f"ev_registrations_{day:%Y%m%d}.json"


def homes_path(day=SNAPSHOT):
    return chargers.DATA_DIR / f"homes_by_zip_and_district_{day:%Y%m%d}.json"


def fetch_rows(url, query):
    rows = chargers.fetch_json(url, **{"$query": f"{query} limit {ROW_LIMIT}"})
    if len(rows) >= ROW_LIMIT:
        raise RuntimeError(f"{url} returned {ROW_LIMIT} rows, so some may be missing")
    return rows


def download():
    """Save counts of electric vehicles by ZIP, county and class for the whole state, and homes by
    ZIP and district, so the rules below decide what counts and can be checked."""
    vehicles = fetch_rows(DMV_URL, "select zip, county, registration_class, count(*) as vehicles "
                                   "where fuel_type='ELECTRIC' and record_type='VEH' and state='NY' "
                                   "group by zip, county, registration_class")
    homes = fetch_rows(PLUTO_URL, "select zipcode, cd, version, sum(unitsres) as homes, count(*) as lots "
                                  "group by zipcode, cd, version")
    updated = date.fromtimestamp(chargers.fetch_json(DMV_ABOUT_URL)["rowsUpdatedAt"])
    today = date.today()
    chargers.DATA_DIR.mkdir(exist_ok=True)
    registrations_path(today).write_text(json.dumps(vehicles), encoding="utf-8")
    homes_path(today).write_text(json.dumps(homes), encoding="utf-8")
    print(f"Saved {registrations_path(today).name} (state file updated {updated}) and "
          f"{homes_path(today).name} (PLUTO {', '.join(sorted({r['version'] for r in homes}))})")
    if today != SNAPSHOT:
        print(f"The tools still read the {SNAPSHOT} files. To use these, change SNAPSHOT, "
              "DMV_UPDATED and PLUTO_VERSION.")


def kind(registration_class):
    """Which count a vehicle belongs in, or None for motorcycles and the like."""
    if registration_class in NOT_CARS:
        return None
    if registration_class in FOR_HIRE:
        return "for_hire_evs"
    return "fleet_evs" if registration_class in FLEET else "personal_evs"


KINDS = ["personal_evs", "for_hire_evs", "fleet_evs"]


def zip_shares(rows, by_lots=False):
    """{ZIP: {district: share}}, by homes. A ZIP with no homes (an office tower, say) is shared by
    tax lots instead, and by_lots shares every ZIP that way. Parks and airports get nothing:
    nobody's car lives there."""
    homes, lots = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        if row.get("zipcode") and row.get("cd") and chargers.is_district(row["cd"]):
            homes[row["zipcode"]][row["cd"]] += float(row.get("homes") or 0)
            lots[row["zipcode"]][row["cd"]] += int(row["lots"])
    shares = {}
    for zip_code in homes:
        weights = lots[zip_code] if by_lots or not sum(homes[zip_code].values()) else homes[zip_code]
        total = sum(weights.values())
        shares[zip_code] = {code: weight / total for code, weight in weights.items() if weight}
    return shares


def load_counts(registrations_file=None, homes_file=None):
    """{"districts": {code: counts}, "not_placed": counts}, for vehicles registered in the city.

    A vehicle counts when its county is one of the city's five and its ZIP is in PLUTO. The county
    check keeps out Nassau cars in ZIP codes that cross the city line (11040 has 1,600 of them).
    """
    vehicles = json.loads(Path(registrations_file or registrations_path()).read_text(encoding="utf-8"))
    homes = json.loads(Path(homes_file or homes_path()).read_text(encoding="utf-8"))
    shares, lot_shares = zip_shares(homes), zip_shares(homes, by_lots=True)
    counts = {code: Counter() for code in sorted({code for split in shares.values() for code in split})}
    from_split_zips, by_lots, not_placed = Counter(), Counter(), Counter()
    for row in vehicles:
        which = kind(row["registration_class"])
        if row.get("county") not in NYC_COUNTIES or not which:
            continue
        number, split = int(row["vehicles"]), shares.get(row.get("zip"))
        if not split:
            not_placed[which] += number
            continue
        for code, share in split.items():
            counts[code][which] += number * share
            if which == "personal_evs" and max(split.values()) < SPLIT_ZIP:
                from_split_zips[code] += number * share
        if which == "personal_evs":
            for code, share in lot_shares[row["zip"]].items():
                by_lots[code] += number * share
    return {
        "districts": {code: {
            **{which: round(found[which]) for which in KINDS},
            "percent_from_split_zips": round(100 * from_split_zips[code] / (found["personal_evs"] or 1)),
            "rough_estimate": abs(by_lots[code] - found["personal_evs"]) > ROUGH * found["personal_evs"],
        } for code, found in counts.items()},
        "not_placed": {which: not_placed[which] for which in KINDS},
    }


def main(argv):
    if "--download" in argv:
        download()
    counts = load_counts()
    print(f"Estimated EVs by district, {SNAPSHOT} files")
    for code, row in counts["districts"].items():
        print(code, row)
    print("Not placed in any district:", counts["not_placed"])


if __name__ == "__main__":
    main(sys.argv[1:])
