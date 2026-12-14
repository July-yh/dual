"""All study records and sign-offs below are synthetic."""

import json

import pytest

from rtsrda.evidence import analyze_area, snapshot_events
from rtsrda.library import load_library


AT = "2025-01-01T00:00:00+08:00"
REVIEW = dict(reviewer="test", reviewed_at="2025-01-05T00:00:00+08:00", reason="fictional")
FACTOR = dict(
    id="F",
    type="风险因素与机制线索",
    factor="example feature",
    recommended_check="check field",
    conditional_finding="fictional association",
    measured_outcome={"metric": "count"},
    study_object="test site",
    applicability={"study_conditions": {"signal": True}},
    evidence_strength={"scheme": "demo"},
    source={"title": "demo", "year": 2024, "locator": "table 2", "primary_url": "synthetic://F"},
    audit={"source_and_inclusion": "passed", "project_independent_expert_review": "pending"},
)
MEASURE = dict(
    FACTOR,
    id="M",
    type="治理措施效果",
    effect={"cmf": 0.9},
    source=dict(FACTOR["source"], record_url="synthetic://M"),
    evidence_strength={"record_approved_by_catalogue": True},
)
MAP = dict(id="F", crash_type="test", available_at=AT, requires={"signal": True})


def library(tmp_path, *cards):
    path = tmp_path / "fiction.jsonl"
    path.write_text("\n".join(json.dumps(k) for k in cards), encoding="utf-8-sig")
    return path


def test_selected_records_only_and_no_fabricated_expert_approval(tmp_path):
    path = library(tmp_path, FACTOR, MEASURE)
    cards = load_library(path, [dict(MAP, participant="bike", time_band="peak", feature="delay")])
    assert len(cards) == 1
    assert cards[0]["source"] == "synthetic://F"
    assert cards[0]["kind"] == "factor"
    assert cards[0]["feature"] == "delay"
    assert cards[0]["provenance"]["audit"]["project_independent_expert_review"] == "pending"
    with pytest.raises(ValueError, match="review required"):
        load_library(path, [dict(MAP, id="M")])
    with pytest.raises(ValueError, match="review required"):
        load_library(path, [dict(MAP, id="M", review=dict(REVIEW, reason=""))])
    with pytest.raises(ValueError, match="review required"):
        load_library(path, [dict(MAP, id="M", review=dict(REVIEW, disposition="reject"))])


def test_approval_never_backdates_card_or_replaces_local_facts(tmp_path):
    cards = load_library(library(tmp_path, MEASURE), [dict(MAP, id="M", review=REVIEW)])
    assert cards[0]["available_at"] == REVIEW["reviewed_at"]
    row = {"area_id": "a", "shap": {}, "features": {}}
    events = [
        dict(
            area_id="a",
            site_id="b",
            event_id=str(d),
            crash_type="test",
            time_band="am",
            occurred_at=f"2025-01-0{d}T07:00:00+08:00",
            available_at="2025-01-03T18:00:00+08:00",
        )
        for d in [1, 2]
    ]
    settings = dict(
        window_days=10, min_dates=2, min_events=2, issued_at="2025-01-04T00:00:00+08:00"
    )
    assert not analyze_area(row, events, [], cards, settings)["measures"]
    settings["issued_at"] = REVIEW["reviewed_at"]
    match = analyze_area(row, events, [], cards, settings)["measures"][0]
    assert match["status"] == "missing"
    assert match["source"] == "synthetic://M"
    assert match["finding"] == MEASURE["conditional_finding"]
    provenance = match["provenance"]
    assert provenance["mapping_review"] == REVIEW
    for k in ("effect", "source", "audit", "applicability", "measured_outcome"):
        assert provenance[k] == MEASURE[k]
    revised = dict(events[0], area_id="c", available_at=REVIEW["reviewed_at"])
    assert snapshot_events(events + [revised], settings["issued_at"]) == {
        "a": [events[1]],
        "c": [revised],
    }


def test_unverified_or_ambiguous_mappings_are_rejected(tmp_path):
    path = library(tmp_path, FACTOR)
    for entry in [
        dict(MAP, id="unknown"),
        dict(MAP, source="override"),
        dict(MAP, available_at="2023-01-01T00:00:00Z"),
        dict(MAP, requires={"k": []}),
    ]:
        with pytest.raises(ValueError):
            load_library(path, [entry])
    with pytest.raises(ValueError, match="Duplicate mapping"):
        load_library(path, [MAP, MAP])
    with pytest.raises(ValueError, match="Duplicate study record"):
        load_library(library(tmp_path, FACTOR, FACTOR), [MAP])
    rejected = dict(FACTOR, audit=dict(FACTOR["audit"], source_and_inclusion="failed"))
    with pytest.raises(ValueError, match="audit"):
        load_library(library(tmp_path, rejected), [dict(MAP, review=REVIEW)])
    rejected = dict(
        MEASURE, audit=dict(MEASURE["audit"], project_independent_expert_review="rejected")
    )
    with pytest.raises(ValueError, match="rejected"):
        load_library(library(tmp_path, rejected), [dict(MAP, id="M", review=REVIEW)])
