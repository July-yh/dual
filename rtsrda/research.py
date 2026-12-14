"""Adapt the repository's Beijing workbook without using contemporaneous weather."""

from importlib import import_module
from datetime import timedelta
from math import ceil
import json
from pathlib import Path

import pandas as pd

from .forecast import core


def load_tuning(directory):
    """Use hyperparameters from a month-end run. Never load fitted models or scores."""

    def read(name):
        return json.loads((Path(directory) / name).read_text(encoding="utf-8-sig"))

    tree = read("selected_tree.json")
    grid = read("selected_state_study.json")
    if tree.get("feature_version") != "month_end_asof_v1":
        raise ValueError("Expected a month_end_asof_v1 tuning run, not the weekly-lag archive")
    if grid.get("nodes") != 64:
        raise ValueError("The STRP filter uses 64 nodes")
    if set(tree["tree_params"]) != set(core.BASE_TREE):
        raise ValueError("Incomplete or unknown tree settings")
    return dict(
        power=tree["power"],
        trees=tree["trees"],
        tree_params=tree["tree_params"],
        training_start=5,
        rhos=grid["rhos"],
        qs=grid["qs"],
        extra_state_pairs=grid["extra_state_pairs"],
        tuning=dict(
            feature_version=tree["feature_version"],
            trial_id=tree.get("trial_id"),
            selection_model=tree.get("selection_model"),
            first_origin=grid["first_origin"],
            development_end=grid["development_end"],
        ),
    )


def archive_weather(workbook, data):
    """For historical sensitivity analysis only. Dates are never invented."""
    cfg = data["settings"]
    if data["feature_groups"].get("forecast") or data.get("forecasts"):
        raise ValueError("Cannot replace dated forecasts with workbook weather")
    if not cfg.get("input_version", "").startswith("Beijing-month-end/"):
        raise ValueError("Workbook weather replay requires a Beijing bundle")
    raw, _ = core.DataAudit.load(workbook, core.Study(development_end=cfg["origin"]))
    asof = import_module("forecasting.02_code.asof_monthly_features")
    starts, _ = asof._intervals(raw)
    dates = starts.dt.tz_localize("Asia/Shanghai") + pd.Timedelta(weeks=1)
    raw = raw.assign(close=dates).set_index(["street_id", "week"])
    if len(raw) != len(data["observations"]):
        raise ValueError("Mismatched weather archive size")
    for record in data["observations"]:
        key = (record["area_id"], record["period"])
        if key not in raw.index or raw.at[key, "close"] != pd.Timestamp(record["available_at"]):
            raise ValueError("Mismatched weather archive calendar or area")
    return raw.loc[:, list(core.WEATHER)].rename_axis(index=["area_id", "period"])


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
