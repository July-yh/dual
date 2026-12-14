"""Local evidence is a separate as-of stream from the area forecasting panel."""

import pytest

from rtsrda.evidence import analyze_area


ISSUED = "2024-04-01T00:00:00+08:00"
LATER = "2024-04-01T00:00:01+08:00"
SETTINGS = dict(issued_at=ISSUED, window_days=7, min_events=2, min_dates=2)
ROW = dict(area_id="A", shap={"delay": -0.2}, features={"delay": 1.6})
EARLY = "2024-03-30T10:00:00+08:00"
SITE = dict(
    area_id="A",
    site_id="j1",
    available_at=EARLY,
    facts={"signal": True, "pedestrian_phase": False},
    source="plan-1",
)
FACTOR = dict(
    id="F1",
    kind="factor",
    title="delay association",
    source="study-1",
    available_at=EARLY,
    crash_type="rear",
    feature="delay",
    requires={},
    check="check notes",
    finding="investigate timing",
)
MEASURE = dict(
    FACTOR, id="M1", kind="measure", requires={"signal": True, "pedestrian_phase": False}
)


def event(key, when, **updates):
    return {
        **dict(
            event_id=key,
            occurred_at=when,
            available_at=ISSUED,
            area_id="A",
            site_id="j1",
            crash_type="rear",
            time_band="peak",
            participant="motor",
            narrative=f"note {key}",
        ),
        **updates,
    }


FIRST = event("e1", "2024-03-25T00:00:00+08:00")
SECOND = event("e2", "2024-03-26T11:00:00+08:00")


def diagnose(events=(FIRST, SECOND), sites=(SITE,), knowledge=(FACTOR, MEASURE), **overrides):
    return analyze_area(ROW, events, sites, knowledge, {**SETTINGS, **overrides})


def test_issue_time_filters_are_half_open_and_do_not_leak_narratives_or_metadata():
    events = [
        FIRST,
        SECOND,
        FIRST.copy(),
        event("e3", ISSUED),
        event("e4", "2024-03-24T15:59:59Z"),
        event("e5", EARLY, available_at=LATER),
        event("e6", EARLY, area_id="B"),
    ]
    analysis = diagnose(
        events,
        [SITE, dict(SITE, available_at=LATER, facts={"signal": False})],
        [FACTOR, MEASURE, dict(MEASURE, available_at=LATER, check="future")],
    )
    assert analysis == diagnose()
    assert analysis["patterns"][0]["dates"] == ["2024-03-25", "2024-03-26"]
    assert analysis["narratives"] == {"e1": "note e1", "e2": "note e2"}
    assert analysis["factors"][0]["shap_value"] == -0.2
    assert analysis["factors"][0]["finding"] == FACTOR["finding"]
    assert analysis["measures"][0]["status"] == "supported"


def test_count_distinct_local_days_not_number_of_reports():
    same_day = event("e2", "2024-03-25T03:01:00Z")
    # Different UTC dates for e1 and e2, same local date.
    report = diagnose([FIRST, same_day, FIRST, event("e3", EARLY, site_id="")])
    assert report["quality"]["valid_events"] == 2
    assert report["quality"]["missing_fields"] == {"site_id": 1}
    assert not report["patterns"] and not report["factors"] and not report["measures"]
    assert not report["narratives"]
    assert not diagnose(min_dates=3)["patterns"]
    assert not diagnose(min_events=3)["patterns"]


@pytest.mark.parametrize(
    "changes",
    [dict(area_id="B"), dict(crash_type="side"), dict(time_band="night"), dict(site_id="other")],
)
def test_never_pool_distinct_scenarios(changes):
    assert not diagnose([FIRST, dict(SECOND, **changes)])["patterns"]


def test_match_conditions_on_subgroup_and_emit_its_own_event_ids():
    bike = event("bike", EARLY, participant="bike")
    cases = [FIRST, SECOND, bike]
    cards = [
        dict(FACTOR, participant="motor"),
        dict(MEASURE, participant="bike"),
        dict(FACTOR, id="F2", time_band="night"),
        dict(FACTOR, id="F3", crash_type="side"),
    ]
    analysis = diagnose(cases, knowledge=cards)
    assert analysis["patterns"][0]["count"] == 3
    assert analysis["patterns"][0]["participants"] == ["bike", "motor"]
    assert len(analysis["factors"]) == 1
    assert analysis["factors"][0]["event_ids"] == ["e1", "e2"]
    assert not analysis["measures"]


def test_fact_versions_are_scoped_to_one_site_with_sources_per_field():
    edits = [
        dict(SITE, available_at=ISSUED, facts={"pedestrian_phase": True}, reviewer="staff"),
        dict(SITE, available_at=ISSUED, area_id="B"),
        dict(SITE, available_at=ISSUED, site_id="j2"),
    ]
    m = diagnose(sites=[*edits, SITE])["measures"][0]
    assert m["status"] == "conflict" and m["conflicts"] == ["pedestrian_phase"]
    assert m["fact_sources"]["signal"]["available_at"] == EARLY
    assert m["fact_sources"]["pedestrian_phase"]["reviewer"] == "staff"
    assert diagnose(sites=edits)["measures"][0]["missing"] == ["signal"]
    revoked = dict(SITE, available_at=ISSUED, facts={"signal": None})
    m = diagnose(sites=[SITE, revoked])["measures"][0]
    assert m["status"] == "missing" and m["missing"] == ["signal"]
    assert diagnose(sites=[])["measures"][0]["status"] == "missing"


def test_revision_and_ambiguous_specs():
    old_event = dict(FIRST, available_at=EARLY, site_id="other")
    assert diagnose([SECOND, FIRST, old_event]) == diagnose()
    with pytest.raises(ValueError, match="Conflicting versions"):
        diagnose([FIRST, dict(FIRST, site_id="other")])
    with pytest.raises(ValueError, match="Conflicting values"):
        diagnose(sites=[SITE, dict(SITE, facts={"signal": False})])
    with pytest.raises(ValueError, match="applicability"):
        diagnose(knowledge=[dict(MEASURE, requires={})])
    with pytest.raises(ValueError, match="UTC offset"):
        diagnose([dict(FIRST, occurred_at="2024-03-30T00:00:00")])
    with pytest.raises(ValueError, match="min_dates"):
        diagnose(min_dates=1)
