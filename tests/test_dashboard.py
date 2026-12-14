"""Smoke tests for the offline published-run viewer."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from agent.src.strp_dashboard import _comparison_rows, feedback, read_report
from rtsrda.demo import sample
from rtsrda.pipeline import release


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report():
    return release(sample())


def test_viewer_works_without_legacy_assets(report, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "agent"))
    from src import strp_dashboard

    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(strp_dashboard, "DEMO", path)
    app = AppTest.from_file(str(ROOT / "agent/app.py"), default_timeout=20).run()
    assert not app.error and not app.exception and not app.warning
    assert app.metric[0].value == report["areas"][0]["area_id"]
    region = report["areas"][-1]["area_id"]
    app.sidebar.selectbox[0].set_value(region).run()
    assert not app.error and not app.exception
    assert app.metric[0].value == region
    app.sidebar.selectbox[0].set_value("R04").run()
    selector = next(s for s in app.selectbox if s.label == "关联措施卡片")
    selector.select_index(1).run()
    assert not app.error and not app.exception
    assert app.text_input[0].value == "R04-J"
    assert app.text_input[0].disabled


def test_rejects_misaligned_reports(report):
    for patch in (
        {"rank": 0},
        {"selected": False},
        {"delta_probability": 2},
        {"history": [{"period": report["target_period"]}]},
    ):
        rows = [{**report["areas"][0], **patch}, *report["areas"][1:]]
        with pytest.raises(ValueError):
            read_report(json.dumps({**report, "areas": rows}))


def test_review_exports_only_scalar_facts():
    args = ("run1", "area", "site", "reviewer", "暂缓", "核查点位")
    assert feedback(*args, '{"signal": true}')["facts"] == {"signal": True}
    for invalid in ('{"a": [{}]}', '{"b": NaN}', '{" ": 2}'):
        with pytest.raises(ValueError):
            feedback(*args, invalid)


def test_feedback_card_belongs_to_reviewed_site():
    args = ("run1", "R01", "P1", "reviewer", "排除", "设施已变更", "{}")
    card = {"id": "K1", "kind": "measure", "site_id": "P1"}
    assert "card_id" not in feedback(*args)
    assert feedback(*args, card)["card_id"] == "K1"
    with pytest.raises(ValueError):
        feedback(*args, {**card, "site_id": "P2"})


def test_comparisons_keep_both_areas_and_units(report):
    pairs = [
        dict(left="R04", right="R01", gap=0.12, kind=kind)
        for kind in ("similar_warning", "similar_baseline")
    ]
    rows = list(_comparison_rows({**report, "comparisons": pairs}))
    assert [row["区域"] for row in rows] == ["R04", "R01", "R04", "R01"]
    assert rows[0]["组内差值"] == "12.00 个百分点"
    assert rows[2]["组内差值"] == "0.12 起/单位面积"
    assert "追尾" in rows[0]["重复模式"] and rows[1]["重复模式"] == "未确认"
