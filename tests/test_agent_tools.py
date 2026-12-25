"""Tests for agent_tools.py. They make no Azure calls, so they cost nothing.

Run from the repo folder:  python -m pytest -q
"""
import csv
import inspect
import json
import sqlite3

import pytest

import agent_tools
import evaluate


def test_describe_data_returns_source_and_as_of():
    # The spec's rule: every tool returns its source and as-of date.
    result = agent_tools.describe_data()
    assert result["source"]
    assert result["as_of"] == agent_tools.WRITTEN_ON


def test_every_source_has_the_same_fields():
    for source in agent_tools.describe_data()["sources"]:
        assert set(source) == agent_tools.SOURCE_FIELDS, source.get("tool")


ALL_SEVEN = {
    "describe_data", "classify_request", "board_requests", "public_chargers",
    "ev_registrations", "home_charging_need", "gap_ranking",
}


def test_describe_data_covers_all_seven_tools():
    tools = {source["tool"] for source in agent_tools.SOURCES} | {"describe_data"}
    assert tools == ALL_SEVEN


def test_built_and_not_built_lists_cover_every_tool_once():
    result = agent_tools.describe_data()
    built, not_built = set(result["tools_built_now"]), set(result["tools_not_built"])
    assert not built & not_built
    assert built | not_built == ALL_SEVEN


def test_status_text_agrees_with_what_is_built():
    # When a tool gets built, its status must stop saying "Not built" (and the reverse).
    built = set(agent_tools.TOOL_FUNCTIONS)
    for source in agent_tools.SOURCES:
        says_not_built = source["tool_status"].startswith("Not built")
        assert says_not_built == (source["tool"] not in built), source["tool"]


def test_result_survives_json():
    # ask_agent.py sends results to the agent as JSON text, so they must convert cleanly.
    result = agent_tools.describe_data()
    assert json.loads(json.dumps(result)) == result


def use_fake_classifier(monkeypatch):
    """Swap classify.py's Azure and cache parts for stand-ins, so no model is called.

    Returns a dict that records what classify_texts was given.
    """
    seen = {}

    def fake_classify_texts(client, conn, prompt, texts, max_calls):
        seen.update(prompt=prompt, texts=texts, max_calls=max_calls)
        answer = {"label": "ev_charging", "parking_concern": "no", "reason": "asks for chargers",
                  "from_cache": False, "error": ""}
        stats = {"calls": 1, "cache_hits": 0, "input_tokens": 900, "cached_input_tokens": 0,
                 "output_tokens": 40}
        return {texts[0]: answer}, stats

    monkeypatch.setattr(agent_tools.classify, "make_client", lambda: None)
    monkeypatch.setattr(agent_tools.classify, "open_cache", lambda: sqlite3.connect(":memory:"))
    monkeypatch.setattr(agent_tools.classify, "classify_texts", fake_classify_texts)
    return seen


def test_classify_request_feeds_the_pipeline_the_right_input(monkeypatch):
    seen = use_fake_classifier(monkeypatch)
    result = agent_tools.classify_request("We need EV chargers on our streets.", "")
    # The board's words go in the Explanation line, as in the pipeline.
    assert seen["texts"] == ["Request: \nExplanation: We need EV chargers on our streets."]
    assert seen["prompt"] == agent_tools.classify.load_prompt("v2")  # the frozen prompt
    assert seen["max_calls"] == 1                                      # the spending brake
    assert result["label"] == "ev_charging"
    assert result["source"] and result["as_of"]


def test_classify_request_drops_a_period_at_the_end_of_the_category(monkeypatch):
    # Fix 23: Runs 15, 17 and 18 passed the category with the period that ended the user's sentence.
    seen = use_fake_classifier(monkeypatch)
    agent_tools.classify_request("We need EV chargers on our streets.", "Other capital budget request for DOT.")
    # The category's period is gone; the period in the board's words stays.
    assert seen["texts"] == [
        "Request: Other capital budget request for DOT\nExplanation: We need EV chargers on our streets."
    ]


def test_dev_set_check_agrees_with_the_saved_results():
    # Fix 24: the numbers the tools report must match what evaluate.py says about the two
    # prompt v2 dev runs (dev_v2.csv used the cache; dev_v2_nocache.csv is the --no-cache rerun).
    key = evaluate.read_rows(evaluate.KEY_PATH)
    first_run = evaluate.evaluate(key, evaluate.read_rows(evaluate.ROOT / "results" / "dev_v2.csv"))
    rerun = evaluate.evaluate(key, evaluate.read_rows(evaluate.ROOT / "results" / "dev_v2_nocache.csv"))
    assert first_run[:2] == ["Labels right: 34 of 35 (97%)", "Parking flags right: 35 of 35 (100%)"]
    assert rerun[:2] == ["Labels right: 35 of 35 (100%)", "Parking flags right: 35 of 35 (100%)"]
    assert "labels 34 of 35 right in the first run, 35 of 35 in the rerun" in agent_tools.DEV_SET_CHECK
    assert "parking flags 35 of 35 both times" in agent_tools.DEV_SET_CHECK


def test_both_tools_give_the_same_dev_set_check(monkeypatch):
    use_fake_classifier(monkeypatch)
    result = agent_tools.classify_request("We need EV chargers on our streets.", "")
    assert result["dev_set_check"] == agent_tools.DEV_SET_CHECK
    assert result["pipeline_status"] == agent_tools.PIPELINE_STATUS
    assert result["hand_check"] == agent_tools.HAND_CHECK
    classifier = next(s for s in agent_tools.SOURCES if s["tool"] == "classify_request")
    assert classifier["known_limits"][0].startswith(agent_tools.DEV_SET_CHECK)
    assert agent_tools.HAND_CHECK in classifier["known_limits"]


def read_hand_check():
    with open(agent_tools.classify.ROOT / "labels" / "hand_check_labels.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_hand_check_text_agrees_with_the_saved_labels():
    rows = read_hand_check()
    model_ev = [r for r in rows if r["model_label"] == "ev_charging"]
    right = [r for r in model_ev if r["label"] == "ev_charging"]
    others = [r for r in rows if r["model_label"] != "ev_charging"]
    missed = [r for r in others if r["label"] == "ev_charging"]
    assert (len(rows), len(model_ev), len(right), len(others), len(missed)) == (37, 27, 12, 10, 0)
    assert "12 of the 27 distinct texts" in agent_tools.HAND_CHECK
    assert f"({len(right) / len(model_ev):.0%})" in agent_tools.HAND_CHECK
    assert "None of 10 other texts" in agent_tools.HAND_CHECK
    # The agent once reported the all-years 12 as FY2027's count (question 6, Dec 22), so the text says both.
    assert "12 are a count across all fiscal years" in agent_tools.HAND_CHECK
    assert "FY2027 alone has 6 of them, from 6 districts" in agent_tools.HAND_CHECK


def test_every_tool_definition_has_a_function():
    # A tool Foundry knows about but this script can't run would crash ask_agent.py.
    defined = {tool.name for tool in agent_tools.TOOL_DEFINITIONS}
    assert defined == set(agent_tools.TOOL_FUNCTIONS)


# ---------- board_requests ----------

EV_TEXT = "Create electric car charging stations within CB5"          # hand label: ev_charging
GARAGE_TEXT = next(r["explanation"] for r in read_hand_check() if r["item"] == "5")  # parking_or_curb


@pytest.fixture
def register(tmp_path, monkeypatch):
    """A tiny register and label file. The model calls three texts ev_charging; one is confirmed."""
    transport = "Other transportation infrastructure requests"
    rows = [  # publication, borough, board, tracking code, request, explanation, agency, response, label, flag
        ["20230112", "3", "5", "A1", transport, EV_TEXT, "DOT", "No", "ev_charging", "no"],
        ["20230630", "3", "05", "A1", transport, EV_TEXT, "DOT", "No", "ev_charging", "no"],
        ["20270217", "3", "05", "A2", transport, EV_TEXT, "DOT", "First answer", "ev_charging", "no"],
        ["20260630", "3", "05", "A2", transport, EV_TEXT, "DOT", "Final answer", "ev_charging", "no"],
        ["20220216", "1", "7", "B1", transport, GARAGE_TEXT, "DOT", "No", "ev_charging", "yes"],
        ["20260630", "1", "07", "B2", "Other", "Never hand-checked chargers", "DOT", "No", "ev_charging", "no"],
        ["20260630", "1", "07", "B3", "Other", "Blocked text", "DOE", "No", "", ""],
        ["20260630", "2", "01", "C1", "Other", "Cut truck idling", "DEP", "Yes", "clean_air", "no"],
    ]
    raw, labels = tmp_path / "register.csv", tmp_path / "all.csv"
    with open(raw, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["Publication", "Borough", "Community Board", "Tracking  Code ", "Request ",
                                  "Explanation ", "Responsible Agency", "Response"], *[r[:8] for r in rows]])
    with open(labels, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["publication", "tracking_code", "pred_label", "pred_parking_concern"],
                                 *[[r[0], r[3], r[8], r[9]] for r in rows]])
    monkeypatch.setattr(agent_tools.classify, "RAW_PATH", raw)
    monkeypatch.setattr(agent_tools, "LABELS_PATH", labels)
    agent_tools.all_requests.cache_clear()
    yield
    agent_tools.all_requests.cache_clear()


def find(**filters):
    every = dict.fromkeys(["district", "borough", "label", "fiscal_year", "parking_concern"], "")
    return agent_tools.board_requests(**{**every, **filters})


def test_only_hand_checked_texts_are_served_as_ev(register):
    result = find(label="ev_charging")
    assert [r["text"] for r in result["requests"]] == [EV_TEXT]
    assert result["requests"][0]["label_from"] == "hand-checked"
    assert result["source"] and result["as_of"] and not result["error"]


def test_a_hand_label_replaces_the_models_and_an_unchecked_ev_label_is_withheld(register):
    labels = {r["text"]: (r["label"], r["label_from"]) for r in find(borough="Bronx")["requests"]}
    assert labels == {agent_tools.classify.normalize(GARAGE_TEXT): ("parking_or_curb", "hand-checked"),
                      "Never hand-checked chargers": ("unlabeled", "none"),
                      "Blocked text": ("unlabeled", "none")}


def test_final_label_for_every_hand_checked_text():
    # The real label file: the model's 27 ev_charging texts come out as 12, and none of the other 15 do.
    hand = agent_tools.read_hand_labels(agent_tools.HAND_CHECK_PATH)
    served = [agent_tools.final_label(agent_tools.classify.model_input(r["request"], r["explanation"]),
                                      r["model_label"], r["model_parking_concern"], hand)[0]
              for r in read_hand_check() if r["model_label"] == "ev_charging"]
    assert len(served) == 27 and served.count("ev_charging") == 12


def test_repeated_text_is_shown_once_with_every_year_and_responses_by_publication(register):
    [request] = find(district="105")["requests"]
    assert request["fiscal_years"] == ["2024", "2027"]
    # 20270217 is a misdated February 2026 publication, so it comes before 20260630.
    assert [(r["publications"], r["response"]) for r in request["responses"]] == [
        (["20230112", "20230630"], "No"), (["20270217"], "First answer"), (["20260630"], "Final answer")]


def test_fiscal_year_filter_keeps_only_that_years_responses(register):
    [request] = find(district="105", fiscal_year="2024")["requests"]
    assert [r["publications"] for r in request["responses"]] == [["20230112", "20230630"]]
    assert request["fiscal_years"] == ["2024", "2027"]  # still every year the text appeared
    assert find(district="105", fiscal_year="2025")["matching_texts"] == 0


def test_districts_use_the_citys_codes_not_the_registers(register):
    # The register calls the Bronx 1, Brooklyn 2 and Manhattan 3.
    assert {r["borough"] for r in find(district="207")["requests"]} == {"Bronx"}
    assert {r["borough"] for r in find(district="301")["requests"]} == {"Brooklyn"}
    assert {r["borough"] for r in find(district="105")["requests"]} == {"Manhattan"}


def test_parking_filter_and_unknown_district(register):
    assert [r["district"] for r in find(parking_concern="yes")["requests"]] == ["207"]
    assert "107" in find(district="107")["error"]


def test_long_lists_are_cut_and_say_so(register, monkeypatch):
    monkeypatch.setattr(agent_tools, "MAX_REQUESTS", 1)
    result = find(borough="Bronx")
    assert (result["matching_texts"], result["returned_texts"], len(result["requests"])) == (3, 1, 1)


def test_board_requests_definition_matches_the_function():
    schema = agent_tools.board_requests_tool.parameters
    args = inspect.signature(agent_tools.board_requests).parameters
    assert list(args) == list(schema["properties"]) == schema["required"]


# ---------- public_chargers ----------

def square(code, west):
    """A one-degree-square district, with its west edge at the given longitude."""
    ring = [[west, 40], [west + 1, 40], [west + 1, 41], [west, 41], [west, 40]]
    return {"type": "Feature", "properties": {"boro_cd": code},
            "geometry": {"type": "MultiPolygon", "coordinates": [[ring]]}}


def station(longitude, level2=None, dc_fast=None, status="E", access="public", zip_code="10001"):
    return {"longitude": longitude, "latitude": 40.5, "zip": zip_code, "status_code": status,
            "access_code": access, "ev_level2_evse_num": level2, "ev_dc_fast_num": dc_fast}


@pytest.fixture
def charger_files(tmp_path, monkeypatch):
    """Four districts and a park side by side. 206 has no public ports."""
    boundaries = {"features": [square("101", 0), square("102", 1), square("205", 2), square("206", 3),
                               square("164", 4)]}
    stations = {"fuel_stations": [
        station(0.5, level2=4), station(0.5, level2=2, dc_fast=3),
        station(1.0, dc_fast=1),                       # on the edge 101 and 102 share
        station(1.5, level2=5),
        station(2.5, level2=20, status="P"), station(2.5, level2=6, status="T"), station(2.5, level2=1),
        station(3.5, level2=8, access="private"),
        station(4.5, dc_fast=7),                       # the park
        station(-0.001, level2=9),                     # on a pier, just past the shoreline of 101
        station(-0.001, level2=50, zip_code="11581"),  # just over the city line
        station(-0.5, level2=60),                      # a city ZIP, but nowhere near the city
    ]}
    monkeypatch.setattr(agent_tools.chargers, "DATA_DIR", tmp_path)
    agent_tools.chargers.stations_path().write_text(json.dumps(stations), encoding="utf-8")
    agent_tools.chargers.boundaries_path().write_text(json.dumps(boundaries), encoding="utf-8")
    agent_tools.charger_counts.cache_clear()
    yield
    agent_tools.charger_counts.cache_clear()


def test_each_station_counts_once_in_the_district_it_stands_in(charger_files):
    result = agent_tools.public_chargers("", "")
    ports = {row["district"]: (row["level2_ports"], row["dc_fast_ports"]) for row in result["districts"]}
    # 101 has its own 6 + 3, the shared-edge station's 1 and the pier's 9.
    assert ports == {"101": (15, 4), "102": (5, 0), "205": (1, 0), "206": (0, 0)}
    assert result["parks_and_airports"]["ports"] == 7
    assert result["source"] and result["as_of"] and not result["error"]


def test_closed_planned_and_private_ports_stay_out_of_the_total(charger_files):
    [row] = agent_tools.public_chargers("205", "")["districts"]
    assert (row["ports"], row["ports_planned"], row["ports_temporarily_closed"]) == (1, 20, 6)
    [row] = agent_tools.public_chargers("206", "")["districts"]  # only a private station
    assert row["ports"] == row["listings"] == 0


def test_a_district_with_only_planned_ports_is_listed_as_having_none(charger_files):
    path = agent_tools.chargers.stations_path()
    data = json.loads(path.read_text(encoding="utf-8"))
    data["fuel_stations"] = [s for s in data["fuel_stations"] if not (s["longitude"] == 2.5 and s["status_code"] == "E")]
    path.write_text(json.dumps(data), encoding="utf-8")
    result = agent_tools.public_chargers("", "Bronx")
    assert result["districts_with_no_open_ports"] == ["205", "206"]
    assert result["districts"][0]["ports_planned"] == 20
    assert "districts_with_no_open_ports" not in agent_tools.public_chargers("205", "")


def test_borough_totals_add_up_the_districts(charger_files):
    result = agent_tools.public_chargers("", "Manhattan")
    assert [row["district"] for row in result["districts"]] == ["101", "102"]
    assert result["borough_totals"]["Manhattan"]["ports"] == 24
    everything = agent_tools.public_chargers("", "")
    assert set(everything["borough_totals"]) == {"Manhattan", "Bronx"}
    assert everything["all_districts_total"]["ports"] == 25  # the park's 7 aren't in it


def test_public_chargers_rejects_a_park_and_a_district_in_the_wrong_borough(charger_files):
    assert "164" in agent_tools.public_chargers("164", "")["error"]
    assert "isn't in Bronx" in agent_tools.public_chargers("101", "Bronx")["error"]


def test_public_chargers_definition_matches_the_function():
    schema = agent_tools.public_chargers_tool.parameters
    args = inspect.signature(agent_tools.public_chargers).parameters
    assert list(args) == list(schema["properties"]) == schema["required"]


# ---------- ev_registrations ----------

@pytest.fixture
def ev_files(tmp_path, monkeypatch):
    """ZIP 10001 is 3/4 in district 101 and 1/4 in 102; 10002 is all 102; 10003 has no homes; 11430 is an airport."""
    def homes(zip_code, district, count, lots="10"):
        return {"zipcode": zip_code, "cd": district, "version": "test", "homes": count, "lots": lots}

    def vehicles(zip_code, count, registration_class="PAS", county="NEW YORK"):
        return {"zip": zip_code, "county": county, "registration_class": registration_class, "vehicles": count}

    monkeypatch.setattr(agent_tools.chargers, "DATA_DIR", tmp_path)
    agent_tools.registrations.homes_path().write_text(json.dumps([
        homes("10001", "101", "300"), homes("10001", "102", "100"), homes("10002", "102", "50"),
        homes("10001", "164", "0"),                                  # a park
        homes("10003", "201", "0", lots="4"), homes("10003", "202", "0", lots="1"),
        homes("11430", "483", "0"),                                  # an airport
        {"cd": "101", "version": "test", "homes": "5", "lots": "1"},  # PLUTO leaves some ZIPs empty
    ]), encoding="utf-8")
    agent_tools.registrations.registrations_path().write_text(json.dumps([
        vehicles("10001", "80"), vehicles("10001", "20", "SRF"), vehicles("10002", "10"),
        vehicles("10002", "40", "OMT"), vehicles("10002", "7", "PSD"), vehicles("10002", "9", "MOT"),
        vehicles("10003", "10", county="BRONX"),
        vehicles("11430", "3", county="QUEENS"),
        vehicles("10001", "500", county="NASSAU"),                   # a ZIP that crosses the city line
    ]), encoding="utf-8")
    agent_tools.ev_counts.cache_clear()
    yield
    agent_tools.ev_counts.cache_clear()


def test_a_split_zips_evs_are_shared_by_homes(ev_files):
    result = agent_tools.ev_registrations("", "")
    personal = {row["district"]: row["personal_evs"] for row in result["districts"]}
    # 101 gets 3/4 of 10001's 100; 102 the rest and 10002's 10. 10003 has no homes, so it goes by lots.
    assert personal == {"101": 75, "102": 35, "201": 8, "202": 2}
    assert {row["district"]: row["percent_from_split_zips"] for row in result["districts"]} == {
        "101": 100, "102": 71, "201": 100, "202": 100}
    assert result["source"] and result["as_of"] and not result["error"]


def test_only_districts_that_depend_on_the_split_method_are_called_rough(ev_files):
    # Version 11 read a list of rough districts in the limits and called 316 one of them, so each row says it.
    rough = {row["district"]: row["rough_estimate"] for row in agent_tools.ev_registrations("", "")["districts"]}
    # By lots, 10001 would split evenly: 101 drops from 75 to 50. 10003 is shared by lots either way.
    assert rough == {"101": True, "102": True, "201": False, "202": False}


def test_for_hire_and_fleet_evs_are_counted_apart_and_motorcycles_not_at_all(ev_files):
    [row] = agent_tools.ev_registrations("102", "")["districts"]
    assert (row["personal_evs"], row["for_hire_evs"], row["fleet_evs"]) == (35, 40, 7)


def test_ev_totals_leave_out_other_counties_and_report_what_has_no_district(ev_files):
    result = agent_tools.ev_registrations("", "")
    assert result["borough_totals"]["Manhattan"] == {"personal_evs": 110, "for_hire_evs": 40, "fleet_evs": 7}
    assert result["all_districts_total"]["personal_evs"] == 120
    assert result["not_placed_in_a_district"]["personal_evs"] == 3  # the airport's


def test_ev_registrations_rejects_a_park_and_a_district_in_the_wrong_borough(ev_files):
    assert "164" in agent_tools.ev_registrations("164", "")["error"]
    assert "isn't in Bronx" in agent_tools.ev_registrations("101", "Bronx")["error"]


def test_ev_registrations_definition_matches_the_function():
    schema = agent_tools.ev_registrations_tool.parameters
    args = inspect.signature(agent_tools.ev_registrations).parameters
    assert list(args) == list(schema["properties"]) == schema["required"]


def test_registration_classes_are_in_one_group_only():
    r = agent_tools.registrations
    assert not (r.FOR_HIRE & r.FLEET or r.FOR_HIRE & r.NOT_CARS or r.FLEET & r.NOT_CARS)
    assert r.kind("PAS") == "personal_evs" and r.kind("OMT") == "for_hire_evs" and r.kind("MOT") is None
