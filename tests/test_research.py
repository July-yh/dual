"""A small, fictional workbook in the research schema. No local data required."""

from datetime import date, timedelta
import json

import pandas as pd
import pytest

from rtsrda.forecast import core
from rtsrda.inputs import prepare
from rtsrda.research import beijing, load_tuning, archive_weather
from rtsrda.demo import sample
from rtsrda.pipeline import backtest, release


def test_workbook_without_weather_and_edge_alignment(tmp_path):
    start = date(2023, 1, 1)
    rows = []
    for week in range(24):
        begin = start + timedelta(weeks=week)
        for name in ("A", "B", "C"):
            rows.append(
                {
                    "Name": name,
                    "Name_1": "X",
                    "日期区间": f"{begin} ~ {begin + timedelta(days=6)}",
                    core.AREA: 2,
                    core.COUNT: 1,
                    **dict.fromkeys(core.SOURCE_STATIC + core.DYNAMIC, 2),
                }
            )
    workbook = tmp_path / "panel.xlsx"
    boundary = tmp_path / "edges.csv"
    pd.DataFrame(rows).to_excel(workbook, index=False)
    boundary.write_text(
        "district_a,street_a,district_b,street_b,shared_boundary_length_m\n"
        "X,A,X,B,2\nX,A,X,B,1\nX,C,X,A,1\n",
        encoding="utf-8",
    )
    bundle = beijing(workbook, boundary, 24)
    frame, weights, settings = prepare(bundle)
    assert settings["k"] == 1
    assert settings["threshold"] == 0.5
    assert settings["issued_at"] == "2023-06-18T00:00:00+08:00"
    assert not set(frame) & set(core.WEATHER)
    assert frame[frame.period.eq(25)]["count"].isna().all()
    assert weights["X@A"] == {"X@B": 0.75, "X@C": 0.25}
    assert core.DataAudit.weights(boundary, sorted(weights))[0].tolist() == [0.0, 0.75, 0.25]
    with pytest.raises(ValueError, match="timely forecast"):
        prepare(beijing(workbook, boundary, 24, forecasts=[]))
    # Workbook weather is only available through an explicit sensitivity study.
    weather_file = tmp_path / "with_weather.xlsx"
    pd.DataFrame(rows).assign(**dict.fromkeys(core.WEATHER, 5)).to_excel(weather_file, index=False)
    weather = archive_weather(weather_file, bundle)
    assert list(weather) == list(core.WEATHER) and weather.shape[0] == 72
    with pytest.raises(ValueError, match="replace dated forecasts"):
        archive_weather(weather_file, sample())
    bundle["observations"][0]["area_id"] = "incorrect"
    with pytest.raises(ValueError, match="Mismatched"):
        archive_weather(weather_file, bundle)


def test_tuning_import_does_not_reuse_old_fits(tmp_path):
    tree = dict(
        feature_version="month_end_asof_v1",
        power=1.6,
        trees=5,
        tree_params=core.BASE_TREE,
        selection_model="A-S2",
        trial_id=1,
    )
    study = dict(
        nodes=64,
        rhos=[0],
        qs=[0.02],
        extra_state_pairs=[[0.9, 0.25]],
        first_origin=20,
        development_end=24,
    )
    (tmp_path / "selected_tree.json").write_text(json.dumps(tree))
    (tmp_path / "selected_state_study.json").write_text(json.dumps(study))
    data = sample()
    data["settings"].update(load_tuning(tmp_path))
    report = release(data)
    assert report["settings"]["extra_state_pairs"] == [[0.9, 0.25]]
    assert report["areas"][0]["history"][0]["period"] == 5
    assert report["areas"][0]["parameters"]["trees"] == 5
    results = backtest(data, 24)
    assert results["overlaps_development"] is True
    assert results["weather_source"] == "dated_forecasts"
    (tmp_path / "selected_tree.json").write_text(json.dumps({**tree, "feature_version": "old"}))
    with pytest.raises(ValueError, match="month_end"):
        load_tuning(tmp_path)
