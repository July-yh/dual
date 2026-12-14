"""A small, fictional workbook in the research schema. No local data required."""

from datetime import date, timedelta

import pandas as pd
import pytest

from rtsrda.forecast import core
from rtsrda.inputs import prepare
from rtsrda.research import beijing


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
