"""agent_tools.py: the tools ev-gap-agent can call.

Each tool has two halves:
- a Python function, which runs on your Mac when ask_agent.py runs it;
- a FunctionTool, which tells the agent the function's name, what it does,
  and its arguments. create_agent.py sends these to Foundry.

Built so far: describe_data, classify_request, board_requests, public_chargers and
ev_registrations. The other two tools in the agent spec get added here, one at a time, as their
data is ready.
"""

import csv
import functools

from azure.ai.projects.models import FunctionTool

import chargers
import classify
import registrations

WRITTEN_ON = "2026-12-25"  # the date describe_data's text was last checked against the handoff

# Every entry in SOURCES has exactly these fields (tests/test_agent_tools.py checks it).
SOURCE_FIELDS = {"name", "tool", "what_it_is", "dataset", "as_of", "geography", "known_limits", "tool_status"}

# Fix 24: the classifier's dev-set results, worded one way for both tools. The agent turned
# "34 and then 35" into "35 of 35"; a test checks these numbers against the files in results/.
DEV_SET_CHECK = ("Prompt v2 on the 35 hand-labeled dev requests (Nov 5, 2026): labels 34 of 35 right in "
                 "the first run, 35 of 35 in the rerun; parking flags 35 of 35 both times.")
PIPELINE_STATUS = ("The labeling pipeline has run on the full requests file (95,389 rows, finished "
                   "Nov 11, 2026). One text (6 rows) has no label: Azure's content filter blocked it.")
# The Dec 21 hand-check: Jonathan labeled 37 texts without seeing the model's answers. A test
# checks these numbers against labels/hand_check_labels.csv.
HAND_CHECK = ("Hand-check of the full run (Dec 21, 2026): 12 of the 27 distinct texts the model labeled "
              "ev_charging really ask for EV charging for road vehicles (44%), so a model's ev_charging "
              "label needs a person's check. The 12 are a count across all fiscal years (they appear in "
              "FY2023-FY2027, from 9 districts); FY2027 alone has 6 of them, from 6 districts. "
              "None of 10 other texts picked by keyword was a missed EV request.")

CHARGERS_DATASET = ("US DOE Alternative Fuels Data Center (AFDC) station locator, electric stations in "
                    "New York State")
CHARGERS_AS_OF = f"Downloaded {chargers.SNAPSHOT:%b %-d, %Y}"
# Checked against the Dec 22, 2026 download.
CHARGERS_LIMITS = [
    "Compare districts by ports, not listings: one site can have a listing for each charger (one "
    "Queens address has 21) or a single listing for all of them.",
    "Public means AFDC lists it as public. Many are in pay garages, where drivers may also pay to "
    "park, and some are at apartment buildings.",
    "Many ports have only a Tesla connector, so not every EV can use every port.",
    "Ports that are planned or temporarily closed are counted separately, not in the totals. "
    "Private stations are left out.",
    "Ports in large parks and airports are outside every community district, so they're in no "
    "district's or borough's count.",
]

EVS_DATASET = "NYS DMV vehicle registrations, data.ny.gov w4pv-hbkt"
EVS_AS_OF = (f"State file updated {registrations.DMV_UPDATED:%b %-d, %Y}; "
             f"downloaded {registrations.SNAPSHOT:%b %-d, %Y}")
# Checked against the Dec 25, 2026 download.
EVS_LIMITS = [
    "Battery-electric vehicles only. The state records plug-in hybrids as gas (of 3,951 Prius "
    "Primes with one VIN prefix, 11 are listed as electric), so they can't be counted from this file.",
    "Estimates, not counts: the state gives a ZIP code, not an address. A ZIP that crosses district "
    "lines has its EVs shared out by where its homes are (city PLUTO tax-lot data, 64uk-42ks, "
    f"version {registrations.PLUTO_VERSION}). percent_from_split_zips says how much of a district's "
    "personal count comes from such ZIPs.",
    "rough_estimate is true for the five districts whose personal count would change by more than 20% "
    "if ZIPs were shared out by tax lots instead of homes. It's false for the other 54, even where "
    "percent_from_split_zips is high.",
    "Sharing by homes assumes every home in a ZIP is equally likely to have an EV. Where a ZIP mixes "
    "houses and apartment towers, the towers' district is probably overcounted.",
    "personal_evs is the one to compare districts by. for_hire_evs (taxi and livery plates) and "
    "fleet_evs (government, commercial, bus and rental plates) are at the owner's registered address, "
    "often a company's: about 3,200 for-hire EVs are in district 305 because 3,167 are registered in "
    "one ZIP code, 11208, most of them Fiskers, which looks like one leasing company's fleet.",
    "Counts only people who already own an EV; few chargers can mean few EVs. A car registered "
    "outside the city, or parked away from its registered address, isn't counted where it charges.",
    "Motorcycles, mopeds and boats are left out.",
]

SOURCES = [
    {
        "name": "Community board budget requests",
        "tool": "board_requests",
        "what_it_is": "What each community board asked the city to fund, in the board's own words, "
        "with the agency's response. 95,389 rows across nine fiscal-year cycles.",
        "dataset": "Register of Community Board Budget Requests, NYC Open Data vn4m-mk4t",
        "as_of": "Downloaded Oct 30, 2026 (the date in the file name)",
        "geography": "Community district. This file numbers boroughs alphabetically (1 Bronx, "
        "2 Brooklyn, 3 Manhattan, 4 Queens, 5 Staten Island; checked Nov 7 against board counts "
        "and borough names in the request text), unlike the district codes the tools use.",
        "known_limits": [
            "Evidence of what boards asked for, not a measure of demand. Of 3,794 distinct "
            "FY2027 request texts, 6 are confirmed as asking for EV charging, from 6 of 59 districts: "
            "too few to rank districts by.",
            "The same text often repeats across fiscal years, so requests are counted by distinct text.",
            HAND_CHECK + " board_requests returns only those 12 as ev_charging. An EV request that the "
            "model missed and the keywords didn't catch wouldn't show up.",
            "Labels other than ev_charging are the model's and haven't been checked on the full file, "
            "except the hand-checked texts.",
            "Two FY2027 publications (20260630 and 20270217) carry different agency responses. "
            "20270217 is later than the download date, so the name is probably a typo for Feb 17, 2026; "
            "its responses are listed first, as the earliest FY2027 answers.",
            "Council district is filled in for only 2,447 of the 95,389 rows, and the coordinates "
            "can't stand in for it because they're wrong for Manhattan, Brooklyn and the Bronx, so "
            "there are no answers by council district.",
            "Latitude, longitude and NTA are wrong for Manhattan, Brooklyn and the Bronx, so there are "
            "no answers by neighborhood or coordinates.",
        ],
        "tool_status": "Built: finds requests by district or borough, label, fiscal year and parking flag, "
        "with the agencies' responses.",
    },
    {
        "name": "Public chargers",
        "tool": "public_chargers",
        "what_it_is": "Public charging ports by level (Level 2, DC fast) per district. A port charges "
        "one vehicle at a time.",
        "dataset": CHARGERS_DATASET,
        "as_of": CHARGERS_AS_OF,
        "geography": "Community district. Each charger's coordinates are placed inside the city's "
        "district boundaries (NYC Open Data 5crt-au7u), so this is a count, not an estimate from ZIP codes.",
        "known_limits": CHARGERS_LIMITS + [
            "The city's PlugNYC sites (NYC Open Data kj7g-u4gp, updated Sep 9, 2026) are not added on top: "
            "all 11 municipal lots and garages with charging sessions in 2026 are already in AFDC. "
            "That dataset also records sessions and energy used, which no tool returns yet.",
        ],
        "tool_status": "Built: public ports by level for each district, one borough or the whole city.",
    },
    {
        "name": "EV registrations",
        "tool": "ev_registrations",
        "what_it_is": "Battery-electric vehicles registered in the city, estimated per district: "
        "personal, for-hire and fleet.",
        "dataset": EVS_DATASET,
        "as_of": EVS_AS_OF,
        "geography": "Community district, estimated from ZIP codes by where each ZIP's homes are.",
        "known_limits": EVS_LIMITS,
        "tool_status": "Built: estimated EVs for each district, one borough or the whole city.",
    },
    {
        "name": "Home-charging need",
        "tool": "home_charging_need",
        "what_it_is": "Households, households with a vehicle, share renting, and share in buildings "
        "of 5+ units (a proxy for having no home charger).",
        "dataset": "US Census American Community Survey 5-year estimates",
        "as_of": "Survey years not chosen yet",
        "geography": "Not decided: whether census tracts or PUMAs can be mapped to districts.",
        "known_limits": [
            "A proxy: the census doesn't ask about driveways or home chargers.",
            "The census tables haven't been chosen.",
        ],
        "tool_status": "Not built.",
    },
    {
        "name": "Gap ranking",
        "tool": "gap_ranking",
        "what_it_is": "Districts ranked by a gap ratio, showing each ratio's numerator and denominator.",
        "dataset": "Built from public_chargers, ev_registrations and home_charging_need",
        "as_of": "Same as its inputs",
        "geography": "Community district or borough; borough totals add the counts before dividing.",
        "known_limits": [
            "What 'underserved' means isn't decided yet: registered EVs per public port, or "
            "car-owning households likely without home charging per public port.",
        ],
        "tool_status": "Not built: waits on home_charging_need and the 'underserved' decision.",
    },
    {
        "name": "Request classifier",
        "tool": "classify_request",
        "what_it_is": "Labels one board request and flags whether it raises parking or curb space "
        "as a need or a problem, with a one-sentence reason.",
        "dataset": "gpt-5.4-nano deployment with the frozen prompt v2 (prompts/classify_v2.md)",
        "as_of": "Prompt v2 frozen Nov 5, 2026",
        "geography": "One request at a time; no geography.",
        "known_limits": [
            DEV_SET_CHECK + " 35 requests is a small test.",
            HAND_CHECK,
            "A model's label, not a person's.",
            "Tested only on requests that came with the board's explanation; text pasted without "
            "its request category hasn't been tested.",
        ],
        "tool_status": "Built: labels one request at a time with the pipeline's model and frozen prompt v2.",
    },
]

NOT_COVERED = [
    "Specific sites, blocks or curbs, grid capacity, or property ownership: there's no site, "
    "feeder or ownership data.",
    "Council districts, neighborhoods (NTAs) or coordinates from the requests file.",
    "Neighborhood names: there's no neighborhood-to-district table, so ask for the district number.",
    "How many residents would switch to an EV if chargers were nearby: no source measures it.",
]

DISTRICT_CODES = (
    "Three digits: borough digit, then district number. 207 is Bronx Community District 7. "
    "Borough digits: 1 Manhattan, 2 Bronx, 3 Brooklyn, 4 Queens, 5 Staten Island. These are "
    "the city's standard borough codes; the boundary file 5crt-au7u holds codes only, no "
    "borough names, so they weren't confirmed from that file."
)


def describe_data() -> dict:
    """Every source's as-of date, geography, known limits and tool status. Written by hand,
    except the two tool lists, which come from TOOL_FUNCTIONS so they can't go stale."""
    return {
        "source": "Hand-written in agent_tools.py from the project's handoff notes and agent spec",
        "as_of": WRITTEN_ON,
        "tools_built_now": sorted(TOOL_FUNCTIONS),
        "tools_not_built": [s["tool"] for s in SOURCES if s["tool"] not in TOOL_FUNCTIONS],
        "district_codes": DISTRICT_CODES,
        "sources": SOURCES,
        "not_covered": NOT_COVERED,
    }


CLASSIFIER_PROMPT = "v2"  # frozen Nov 5, 2026; classify.load_prompt refuses an edited copy


def classify_request(explanation: str, request_category: str) -> dict:
    """Label one board request exactly as the labeling pipeline would.

    It reuses classify.py's own functions: same deployment, frozen prompt, settings and
    cache, and a brake of one model call (none if the text is already cached).
    """
    prompt = classify.load_prompt(CLASSIFIER_PROMPT)
    # The pipeline's input is "Request: <category>\nExplanation: <board's words>".
    # Fix 23: a user's sentence often ends the category with a period, and the agent sometimes
    # keeps it. Fix 27 moved the rule that drops it into classify.model_input, so the pipeline
    # applies it too and both send the classifier the same text.
    text = classify.model_input(request_category, explanation)
    conn = classify.open_cache()
    try:
        results, stats = classify.classify_texts(classify.make_client(), conn, prompt, [text], max_calls=1)
    finally:
        conn.close()
    print(f"  classifier: {stats['calls']} call, {stats['cache_hits']} cache hit, "
          f"{stats['input_tokens']} input + {stats['output_tokens']} output tokens, "
          f"about ${classify.cost(stats):.5f}")
    result = results[text]
    return {
        "source": f"{classify.DEPLOYMENT} (model version {classify.MODEL_VERSION}) with frozen prompt "
        f"{CLASSIFIER_PROMPT}: the same setup as the labeling pipeline",
        "as_of": "Prompt v2 frozen Nov 5, 2026",
        "label": result["label"],
        "parking_concern": result["parking_concern"],
        "reason": result["reason"],
        "from_cache": result["from_cache"],
        "error": result["error"],
        "dev_set_check": DEV_SET_CHECK,
        "hand_check": HAND_CHECK,
        "pipeline_status": PIPELINE_STATUS,
    }


classify_request_tool = FunctionTool(
    name="classify_request",
    description="Label one community board budget request the way the labeling pipeline would: "
    "ev_charging, parking_or_curb, clean_air or other, plus whether it raises parking or curb space "
    "as a need or a problem (parking_concern), with the model's reason.",
    parameters={
        "type": "object",
        "properties": {
            "explanation": {
                "type": "string",
                "description": "The board's own words, exactly as the user gave them",
            },
            "request_category": {
                "type": "string",
                "description": "The request's category line from the city's list, if the user gave "
                "one, such as 'Other transportation infrastructure requests'; otherwise an empty string",
            },
        },
        "required": ["explanation", "request_category"],
        "additionalProperties": False,
    },
    strict=True,
)


LABELS_PATH = classify.ROOT / "data" / "all_v2.csv"  # written by `classify.py all`; git-ignored
HAND_CHECK_PATH = classify.ROOT / "labels" / "hand_check_labels.csv"
LABELS = ["ev_charging", "parking_or_curb", "clean_air", "other"]

# The requests file numbers boroughs alphabetically; the tools use the city's codes.
# File's digit: (borough name, city code digit).
BOROUGHS = {"1": ("Bronx", "2"), "2": ("Brooklyn", "3"), "3": ("Manhattan", "1"),
            "4": ("Queens", "4"), "5": ("Staten Island", "5")}
BOROUGH_NAMES = [name for name, _ in BOROUGHS.values()]
FISCAL_YEARS = [str(year) for year in range(2019, 2028)]
# This publication name is a date after the file was downloaded (Oct 30, 2026). Its rows are FY2027
# requests with the agencies' first answers, so it's probably Feb 17, 2026. It is sorted and given a
# fiscal year as that date, but always reported under the name in the file.
MISDATED = {"20270217": "20260217"}
MAX_REQUESTS = 20  # a district can have hundreds of texts; this caps what the agent has to read


def publication_date(publication):
    return MISDATED.get(publication, publication)


def publication_fiscal_year(publication):
    """A cycle's publications come out in the calendar year before its fiscal year. The tracking code
    also holds a year, but 446 rows in each FY2025 publication carry 2022 there, so it isn't used."""
    return str(int(publication_date(publication)[:4]) + 1)


def read_hand_labels(path):
    """{model input: (label, parking_concern)} for the texts Jonathan labeled on Dec 21, 2026."""
    with open(path, newline="", encoding="utf-8") as f:
        return {classify.model_input(r["request"], r["explanation"]): (r["label"], r["parking_concern"])
                for r in csv.DictReader(f)}


def final_label(text, model_label, model_flag, hand_labels):
    """(label, parking_concern, who decided). A person's label always beats the model's, and the
    model's ev_charging is never passed on by itself: only 12 of its 27 were right."""
    if text in hand_labels:
        return *hand_labels[text], "hand-checked"
    if model_label == "ev_charging" or not model_label:
        return "unlabeled", "", "none"
    return model_label, model_flag, "model"


def load_requests(raw_path, labels_path, hand_check_path):
    """One entry per distinct text per district, with every register row that carried it."""
    hand_labels = read_hand_labels(hand_check_path)
    with open(labels_path, newline="", encoding="utf-8") as f:
        model = {(r["publication"], r["tracking_code"]): (r["pred_label"], r["pred_parking_concern"])
                 for r in csv.DictReader(f)}
    entries = {}
    for row in classify.read_raw(raw_path):
        text = classify.model_input(row["Request"], row["Explanation"])
        borough, digit = BOROUGHS[row["Borough"]]
        district = f"{digit}{int(row['Community Board']):02d}"
        if (district, text) not in entries:
            # A register row with no label row stops here with a KeyError: the two files don't match.
            label, flag, decided_by = final_label(
                text, *model[row["Publication"], row["Tracking Code"]], hand_labels)
            entries[district, text] = {
                "district": district, "borough": borough,
                "category": classify.normalize(row["Request"]),
                "text": classify.normalize(row["Explanation"]),
                "label": label, "parking_concern": flag, "label_from": decided_by, "rows": []}
        entries[district, text]["rows"].append({
            "publication": row["Publication"], "agency": classify.normalize(row["Responsible Agency"]),
            "response": classify.normalize(row["Response"])})
    for entry in entries.values():
        entry["rows"].sort(key=lambda r: publication_date(r["publication"]))
    return list(entries.values())


@functools.cache
def all_requests():
    """Read the files once per run of ask_agent.py, however many times the agent calls the tool."""
    return load_requests(classify.RAW_PATH, LABELS_PATH, HAND_CHECK_PATH)


def group_responses(rows):
    """Publications that carried the same agency and answer share one entry, oldest first."""
    groups = {}
    for r in rows:
        groups.setdefault((r["agency"], r["response"]), []).append(r["publication"])
    return [{"publications": pubs, "agency": agency, "response": response}
            for (agency, response), pubs in groups.items()]


def board_requests(district: str, borough: str, label: str, fiscal_year: str,
                   parking_concern: str) -> dict:
    """Distinct request texts that match every filter given ("" means no filter), newest first."""
    result = {
        "source": "Register of Community Board Budget Requests, NYC Open Data vn4m-mk4t. Labels: "
        f"{classify.DEPLOYMENT} with frozen prompt v2, replaced by a person's label where one exists",
        "as_of": "Register downloaded Oct 30, 2026; labels finished Nov 11, 2026; hand-check Dec 21, 2026",
        "label_check": HAND_CHECK + " Only the 12 are returned as ev_charging. Other labels are the "
        "model's unless label_from says hand-checked.",
        "error": "",
    }
    requests = all_requests()
    if district and district not in {r["district"] for r in requests}:
        result["error"] = f"No district {district!r} in the requests file. {DISTRICT_CODES}"
        return result

    def in_year(row):
        return not fiscal_year or publication_fiscal_year(row["publication"]) == fiscal_year

    matches = [r for r in requests
               if (not district or r["district"] == district)
               and (not borough or r["borough"] == borough)
               and (not label or r["label"] == label)
               and (not parking_concern or r["parking_concern"] == parking_concern)
               and any(in_year(row) for row in r["rows"])]
    matches.sort(key=lambda r: r["district"])
    matches.sort(key=lambda r: publication_date(r["rows"][-1]["publication"]), reverse=True)

    result["matching_texts"] = len(matches)
    result["matching_districts"] = len({r["district"] for r in matches})
    result["returned_texts"] = min(len(matches), MAX_REQUESTS)
    result["requests"] = [{
        **{field: value for field, value in r.items() if field != "rows"},
        "fiscal_years": sorted({publication_fiscal_year(row["publication"]) for row in r["rows"]}),
        "responses": group_responses([row for row in r["rows"] if in_year(row)]),
    } for r in matches[:MAX_REQUESTS]]
    return result


board_requests_tool = FunctionTool(
    name="board_requests",
    description="Find community board budget requests by district or borough, label, fiscal year and "
    "parking flag. Returns each distinct text once per district, in the board's words, with its label, "
    "every fiscal year it appeared, and the agency's response by publication. ev_charging returns only "
    f"requests a person confirmed. Returns at most {MAX_REQUESTS} texts and says how many matched.",
    parameters={
        "type": "object",
        "properties": {
            "district": {
                "type": "string",
                "description": "Three-digit community district code: borough digit (1 Manhattan, 2 Bronx, "
                "3 Brooklyn, 4 Queens, 5 Staten Island), then district number, such as 207; "
                "an empty string for all districts",
            },
            "borough": {
                "type": "string", "enum": [*BOROUGH_NAMES, ""],
                "description": "An empty string for all boroughs",
            },
            "label": {
                "type": "string", "enum": [*LABELS, ""],
                "description": "What the request mainly asks for; an empty string for any label",
            },
            "fiscal_year": {
                "type": "string", "enum": [*FISCAL_YEARS, ""],
                "description": "Such as 2027 for FY2027; an empty string for all years",
            },
            "parking_concern": {
                "type": "string", "enum": ["yes", "no", ""],
                "description": "yes for requests that raise parking or curb space as a need or a "
                "problem; an empty string for either",
            },
        },
        "required": ["district", "borough", "label", "fiscal_year", "parking_concern"],
        "additionalProperties": False,
    },
    strict=True,
)


@functools.cache
def charger_counts():
    """Read the files once per run of ask_agent.py, like all_requests."""
    return chargers.load_counts()


def add_counts(rows):
    """A borough's or the city's total: the sum of its districts' counts."""
    return {field: sum(row[field] for row in rows) for field in rows[0]}


def public_chargers(district: str, borough: str) -> dict:
    """Public ports per district for every filter given ("" means no filter), with borough totals."""
    result = {
        "source": f"{CHARGERS_DATASET}, placed in districts with NYC Open Data 5crt-au7u",
        "as_of": CHARGERS_AS_OF,
        "limits": CHARGERS_LIMITS,
        "error": "",
    }
    counts = charger_counts()
    if district and district not in counts["districts"]:
        result["error"] = f"No community district {district!r}. {DISTRICT_CODES}"
        return result
    rows = [{"district": code, "borough": chargers.BOROUGH_BY_DIGIT[code[0]], **row}
            for code, row in counts["districts"].items()
            if (not district or code == district)
            and (not borough or chargers.BOROUGH_BY_DIGIT[code[0]] == borough)]
    if not rows:
        result["error"] = f"District {district} isn't in {borough}. {DISTRICT_CODES}"
        return result
    result["districts"] = rows
    if not district:  # a list or total over one district would only repeat it
        # Listed here because the agent, reading 59 rows, left out 205: no open ports, but 20 planned.
        result["districts_with_no_open_ports"] = [row["district"] for row in rows if row["ports"] == 0]
        names = list(dict.fromkeys(row["borough"] for row in rows))
        result["borough_totals"] = {
            name: add_counts([counts["districts"][row["district"]] for row in rows if row["borough"] == name])
            for name in names}
    if not district and not borough:
        result["all_districts_total"] = add_counts(list(counts["districts"].values()))
        result["parks_and_airports"] = counts["parks_and_airports"]
    return result


public_chargers_tool = FunctionTool(
    name="public_chargers",
    description="Count public EV charging ports by community district: Level 2, DC fast, and both "
    "together, plus ports planned or temporarily closed. Returns one district, a borough's districts "
    "with the borough total, or all 59 districts with every total. Counts only: no sites or addresses.",
    parameters={
        "type": "object",
        "properties": {
            "district": {
                "type": "string",
                "description": "Three-digit community district code: borough digit (1 Manhattan, 2 Bronx, "
                "3 Brooklyn, 4 Queens, 5 Staten Island), then district number, such as 207; "
                "an empty string for all districts",
            },
            "borough": {
                "type": "string", "enum": [*BOROUGH_NAMES, ""],
                "description": "An empty string for all boroughs",
            },
        },
        "required": ["district", "borough"],
        "additionalProperties": False,
    },
    strict=True,
)


@functools.cache
def ev_counts():
    """Read the files once per run of ask_agent.py, like all_requests."""
    return registrations.load_counts()


def ev_registrations(district: str, borough: str) -> dict:
    """Estimated EVs per district for every filter given ("" means no filter), with borough totals."""
    result = {
        "source": f"{EVS_DATASET}; ZIP codes shared among districts by homes in PLUTO, NYC Open Data 64uk-42ks",
        "as_of": EVS_AS_OF,
        "limits": EVS_LIMITS,
        "error": "",
    }
    counts = ev_counts()
    if district and district not in counts["districts"]:
        result["error"] = f"No community district {district!r}. {DISTRICT_CODES}"
        return result
    rows = [{"district": code, "borough": chargers.BOROUGH_BY_DIGIT[code[0]], **row}
            for code, row in counts["districts"].items()
            if (not district or code == district)
            and (not borough or chargers.BOROUGH_BY_DIGIT[code[0]] == borough)]
    if not rows:
        result["error"] = f"District {district} isn't in {borough}. {DISTRICT_CODES}"
        return result
    result["districts"] = rows

    def total(some_rows):  # the other two fields can't be added up
        return add_counts([{which: row[which] for which in registrations.KINDS} for row in some_rows])

    if not district:
        names = list(dict.fromkeys(row["borough"] for row in rows))
        result["borough_totals"] = {name: total([row for row in rows if row["borough"] == name])
                                    for name in names}
    if not district and not borough:
        result["all_districts_total"] = total(rows)
        # City vehicles whose ZIP is a PO box, an airport or outside the city.
        result["not_placed_in_a_district"] = counts["not_placed"]
    return result


ev_registrations_tool = FunctionTool(
    name="ev_registrations",
    description="Estimate the battery-electric vehicles registered in each community district: personal, "
    "for-hire (taxi and livery) and fleet, separately. Plug-in hybrids aren't included. Returns one "
    "district, a borough's districts with the borough total, or all 59 districts with every total.",
    parameters={
        "type": "object",
        "properties": {
            "district": {
                "type": "string",
                "description": "Three-digit community district code: borough digit (1 Manhattan, 2 Bronx, "
                "3 Brooklyn, 4 Queens, 5 Staten Island), then district number, such as 207; "
                "an empty string for all districts",
            },
            "borough": {
                "type": "string", "enum": [*BOROUGH_NAMES, ""],
                "description": "An empty string for all boroughs",
            },
        },
        "required": ["district", "borough"],
        "additionalProperties": False,
    },
    strict=True,
)


describe_data_tool = FunctionTool(
    name="describe_data",
    description="List every data source: what it is, its dataset, its as-of date, its geography, "
    "its known limits, and whether its tool is built yet. Also lists what no source covers. "
    "Takes no arguments.",
    parameters={
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    strict=True,
)

# What create_agent.py sends to Foundry, and what ask_agent.py runs. Keep the two in step.
TOOL_DEFINITIONS = [describe_data_tool, classify_request_tool, board_requests_tool, public_chargers_tool,
                    ev_registrations_tool]
TOOL_FUNCTIONS = {"describe_data": describe_data, "classify_request": classify_request,
                  "board_requests": board_requests, "public_chargers": public_chargers,
                  "ev_registrations": ev_registrations}
