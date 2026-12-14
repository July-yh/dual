"""Adapt the repository's Beijing workbook without using contemporaneous weather."""

from importlib import import_module
from datetime import timedelta
from math import ceil

import pandas as pd

from .forecast import core


def beijing(workbook, boundary, origin, k=None, forecasts=None):
    asof = import_module("forecasting.02_code.asof_monthly_features")
    if origin < 24:
        raise ValueError("Beijing runs need the initial 24 weeks for the frozen threshold")
    raw, _ = core.DataAudit.load(
        workbook, core.Study(development_end=origin), use_workbook_weather=False
    )
    ids = sorted(raw.street_id.unique())
    edges = core.DataAudit.boundaries(boundary, ids)

    starts, _ = asof._intervals(raw)
    start = starts.min().tz_localize("Asia/Shanghai").to_pydatetime()
    if not (starts == starts.min() + pd.to_timedelta((raw.week - 1) * 7, unit="D")).all():
        raise ValueError("Calendar must use consecutive weekly boundaries")
    issue = start + timedelta(weeks=origin)
    areas = [
        dict(area_id=r["street_id"], area=r[core.AREA], **{x: r[x] for x in core.STATIC})
        for r in raw.loc[raw.week.eq(1)].to_dict("records")
    ]
    obs = [
        dict(
            area_id=r["street_id"],
            period=r["week"],
            count=r[core.COUNT],
            available_at=(start + timedelta(weeks=r["week"])).isoformat(),
            拥堵指数=r["拥堵指数"],
        )
        for r in raw.to_dict("records")
    ]
    monthly, _ = asof.recover_monthly_values(raw)
    settlements = [
        dict(
            area_id=r["street_id"],
            available_at=r["available_at"].tz_localize("Asia/Shanghai").isoformat(),
            **{x: r[x] for x in asof.MONTHLY_SETTLEMENT},
        )
        for r in monthly.to_dict("records")
    ]
    return dict(
        settings=dict(
            origin=origin,
            issued_at=issue.isoformat(),
            period_days=7,
            threshold_end=24,
            k=k if k is not None else ceil(0.1 * len(ids)),
            input_version="Beijing-month-end/"
            + ("vintage-weather" if forecasts is not None else "no-weather"),
        ),
        areas=areas,
        observations=obs,
        edges=[dict(a=a, b=b, length=v) for (a, b), v in edges.items()],
        settlements=settlements,
        forecasts=forecasts or [],
        feature_groups=dict(
            static=list(core.STATIC),
            lagged=["拥堵指数"],
            settled=list(asof.MONTHLY_SETTLEMENT),
            forecast=list(core.WEATHER) if forecasts is not None else [],
        ),
    )
