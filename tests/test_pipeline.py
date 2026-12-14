"""Forecast, diagnosis and expert review must respect the same issue date."""

from copy import deepcopy
import json
import pytest

from rtsrda.demo import sample
from rtsrda.inputs import prepare
from rtsrda.pipeline import backtest, release
from rtsrda.decision import decide


@pytest.fixture(scope="module")
def report():
    return release(sample())


def test_immutable_as_of_snapshot(report):
    data = sample()
    later = "2025-07-02T00:00:00+08:00"
    data["observations"].append(dict(data["observations"][0], period=25, count=999))
    data["events"].append(dict(data["events"][0], area_id="R01", available_at=later))
    data["sites"].append(dict(data["sites"][0], facts={"signal": False}, available_at=later))
    data["knowledge"].append(dict(data["knowledge"][0], check="later", available_at=later))
    data["forecasts"].append(dict(data["forecasts"][24], available_at=later, 降雨预报=999))
    data["settlements"].append(dict(data["settlements"][0], available_at=later, 月出行量=999))
    data["geojson"]["features"][0]["properties"]["target_count"] = 999
    assert release(data) == report
    assert "示例记录" not in json.dumps(report, ensure_ascii=False)


def test_threshold_and_input_clocks():
    data = sample()
    frame, _, settings = prepare(data)
    target = frame[frame.period.eq(25)].iloc[0]
    assert target["拥堵指数"] == data["observations"][23]["拥堵指数"]
    assert target["降雨预报"] == data["forecasts"][24]["降雨预报"]
    # A settlement stamped exactly at issue is known. A later one is not.
    assert target["月出行量"] == data["settlements"][6]["月出行量"]
    data["settlements"][6]["available_at"] = "2025-07-01T00:00:01+08:00"
    assert prepare(data)[0].iloc[24]["月出行量"] == data["settlements"][5]["月出行量"]
    data["observations"][23]["count"] = 900
    assert prepare(data)[2]["threshold"] == settings["threshold"]
    data["forecasts"][24]["available_at"] = "2025-07-01T00:00:01+08:00"
    with pytest.raises(ValueError, match="timely forecast"):
        prepare(data)
    data = sample()
    data["observations"].pop()
    with pytest.raises(ValueError, match="complete"):
        prepare(data)
    data = sample()
    data["feature_groups"]["static"].append("count")
    with pytest.raises(ValueError, match="non-target"):
        prepare(data)


def test_priority_and_gates(report):
    rows = report["areas"]
    assert sum(r["selected"] for r in rows) == report["k"]
    assert sum(g["n"] for g in report["scenarios"]) == len(rows)
    reference = sorted(rows, key=lambda r: (-r["neutral_probability"], r["area_id"]))
    assert [r["neutral_rank"] for r in reference] == list(range(1, len(rows) + 1))
    by_id = {r["area_id"]: r for r in rows}
    for p in report["comparisons"]:
        field = "probability" if p["kind"] == "similar_warning" else "base_density"
        assert p["gap"] == pytest.approx(abs(by_id[p["left"]][field] - by_id[p["right"]][field]))
    assert len(by_id["R04"]["decision"]["checks"]) == 1
    assert by_id["R04"]["decision"]["candidates"]
    assert not by_id["R05"]["decision"]["candidates"]
    assert by_id["R05"]["evidence"]["measures"][0]["missing"] == ["conflict_verified"]
    assert by_id["R06"]["decision"]["excluded"][0]["status"] == "conflict"
    assert not by_id["R01"]["decision"]["checks"][0]["evidence_ids"]


def test_review_applies_to_its_own_site_and_cannot_bypass_conditions(report):
    data = sample()
    review = dict(
        run_id="past",
        site_id="R04-J",
        area_id="R04",
        reviewer="eng",
        reason="recheck",
        available_at=data["settings"]["issued_at"],
        disposition="暂缓",
        facts={},
        card_id="SIM-measure-0",
    )
    data["sites"] += [
        review,
        dict(review, site_id="R05-J", area_id="R05", card_id="SIM-measure-1", disposition="采纳"),
    ]
    rows = release(data)["areas"]
    assert [r["probability"] for r in rows] == [r["probability"] for r in report["areas"]]
    decisions = {r["area_id"]: r["decision"] for r in rows}
    assert not decisions["R04"]["candidates"] and not decisions["R05"]["candidates"]
    assert decisions["R04"]["excluded"][0]["review"]["reason"] == "recheck"
    assert decisions["R07"]["candidates"]


class Stub:
    def __init__(self, invalid=None):
        self.invalid = invalid
        self.calls = 0

    def generate(self, prompt, system_prompt):
        self.calls += 1
        if self.invalid == "offline":
            raise TimeoutError
        obj = json.loads(prompt)
        assert "area_id" not in obj and "不相关" not in obj["narratives"]
        card = next(c for c in obj["cards"] if c["id"] == "SIM-measure-0")
        eid = card["event_ids"][0]
        m = dict(
            event_id=eid, card_id=card["id"], quote=obj["narratives"][eid], relation="contradicts"
        )
        out = {"priority": "C1", "matches": [m]}
        if self.invalid == "quote":
            m["quote"] = "不存在的引文"
        elif self.invalid == "cross":
            m["card_id"] = "other"
        elif self.invalid == "empty":
            out["matches"] = []
        elif self.invalid == "overwrite":
            out["probability"] = 0.99
        return json.dumps(out)


@pytest.mark.parametrize("invalid", [None, "offline", "quote", "cross", "empty", "overwrite"])
def test_extracts_or_safe_fallback(report, invalid):
    row = deepcopy(next(r for r in report["areas"] if r["area_id"] == "R04"))
    texts = {e["event_id"]: e["narrative"] for e in sample()["events"] if e["area_id"] == "R04"}
    texts["不相关"] = "无关文本"
    client = Stub(invalid)
    decision = decide(row, texts, client)
    assert client.calls == 1
    if invalid:
        assert decision == {**row["decision"], "mode": "rules_fallback"}
    else:
        assert decision["mode"] == "llm" and decision["matches"]
        assert not decision["candidates"] and decision["excluded"][0]["status"] == "review"
    decide({**row, "selected": False}, texts, client)
    assert client.calls == 1


def test_backtest_uses_fixed_capacity_and_separate_outcomes(report):
    result = backtest(sample(), 24)
    period = result["periods"][0]
    scores = period["metrics"]
    assert result["threshold"] == report["threshold"]
    assert (
        scores["A-S2"]["hits"] - scores["state_mean_zero"]["hits"] == period["net_hits_vs_neutral"]
    )
    assert scores["mean_density"]["brier"] is None
    assert result["summary"]["A-S2"]["hits"] == scores["A-S2"]["hits"]
    assert (
        sum(g["entered_hits"] - g["exited_hits"] for g in period["scenarios"])
        == period["net_hits_vs_neutral"]
    )
    for key in ("A-S0", "A-S1", "A-S2"):
        assert scores[key]["precision"] == scores[key]["hits"] / report["k"]
        assert 0 <= scores[key]["brier"] <= 1
        assert scores[key]["log_score"] < 0
        assert 0 <= scores[key]["coverage_95"] <= 1
        assert scores[key]["interval_width_density"] >= 0
        assert scores[key]["rmse_density"] >= scores[key]["mae_density"]
        assert scores[key]["r2_density"] <= 1
    assert "metrics" not in report
    with pytest.raises(ValueError, match="Threshold window"):
        backtest(sample(), 10)
