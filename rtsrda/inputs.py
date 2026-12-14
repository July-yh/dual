"""Build X(i,u) at the beginning of period u. Never backfill from later releases."""

from datetime import datetime, timedelta
from math import isfinite
from collections import defaultdict

import pandas as pd


def instant(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.utcoffset() is None:
        raise ValueError("Timestamps must include a UTC offset")
    return dt


def positive_int(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def numeric(value, field):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return value


def adjacency(areas, edges):
    weights = {i: {} for i in areas}
    for edge in edges:
        i, j = edge["a"], edge["b"]
        length = numeric(edge["length"], "shared boundary")
        if i == j or i not in areas or j not in areas or length <= 0:
            raise ValueError("Invalid boundary endpoints or length")
        if j in weights[i]:
            raise ValueError(f"Repeated undirected edge {i}, {j}")
        weights[i][j] = weights[j][i] = length
    for i, values in weights.items():
        total = sum(values.values())
        if not total:
            raise ValueError(f"No adjacent area for {i}")
        weights[i] = {j: v / total for j, v in values.items()}
    return weights


def history(data, origin, issue, step):
    """One immutable count per period. Missing counts must not become zero."""
    records = {}
    for r in data["observations"]:
        u = positive_int(r["period"], "period")
        if u > origin:
            continue
        key = r["area_id"], u
        available = instant(r["available_at"])
        end = issue - step * (origin - u)
        if available != end:
            raise ValueError(
                f"Observations {key} must be complete at period close {end.isoformat()}"
            )
        if key in records or type(r["count"]) is not int or r["count"] < 0:
            raise ValueError(f"Duplicate row or invalid count {key}")
        records[key] = r
    return records


def prepare(data):
    settings = data["settings"].copy()
    issue = instant(settings["issued_at"])
    origin = positive_int(settings["origin"], "origin")
    step = timedelta(days=positive_int(settings["period_days"], "period_days"))
    settings.setdefault("window_days", 90)
    settings.setdefault("min_events", 2)
    settings.setdefault("min_dates", 2)
    for name in ("window_days", "min_events", "min_dates"):
        positive_int(settings[name], name)
    if min(settings["min_dates"], settings["min_events"]) < 2:
        raise ValueError("A recurring pattern needs at least two dates and events")
    groups = data["feature_groups"]
    if set(groups) - {"static", "lagged", "settled", "forecast"}:
        raise ValueError("Unrecognized feature group")
    static, lagged, settled, weather = (
        groups.get(k, []) for k in ("static", "lagged", "settled", "forecast")
    )
    features = static + lagged + settled + weather
    reserved = {
        "area",
        "area_id",
        "count",
        "available_at",
        "period",
        "neighbor_risk_lag1",
        "risk_density",
        "accident_count",
        "Area_risk",
        "target",
        "label",
        "local_risk_lag1",
        "local_risk_roll4",
        "高峰小时事故率",
        "节假日是否发生事故",
        "碰撞比例",
        "非机动车事故率",
    }
    if (
        not features
        or any(not isinstance(x, str) or not x.strip() for x in features)
        or set(features) & reserved
        or len(features) != len(set(features))
    ):
        raise ValueError("Features must be distinct, non-target names")
    settings["features"] = features
    areas = {}
    start = issue - origin * step
    for entry in data["areas"] + data["edges"]:
        if "available_at" in entry and instant(entry["available_at"]) > start:
            raise ValueError("Static inputs must be known at the start of the panel")
    for a in data["areas"]:
        i = a["area_id"]
        if not isinstance(i, str) or not i.strip() or i in areas or numeric(a["area"], "area") <= 0:
            raise ValueError("Invalid or duplicate area")
        areas[i] = a
    if positive_int(settings["k"], "k") > len(areas):
        raise ValueError("k exceeds eligible areas")
    weights = adjacency(areas, data["edges"])
    records = history(data, origin, issue, step)
    if set(records) != {(i, u) for i in areas for u in range(1, origin + 1)}:
        raise ValueError("Require complete area-period panel; missing counts are not zero")
    if "threshold" not in settings:
        end = positive_int(settings["threshold_end"], "threshold_end")
        if end > origin:
            raise ValueError("Threshold window extends past issue")
        settings["threshold"] = float(
            pd.Series(
                [r["count"] / areas[i]["area"] for (i, u), r in records.items() if u <= end]
            ).quantile(0.9)
        )
    if numeric(settings["threshold"], "threshold") <= 0:
        raise ValueError("Use a positive frozen density threshold (initial quantile was zero?)")

    # Inputs have distinct clocks: settled fields are carried forwards, weather
    # is valid only for its exact target period and cannot use a later revision.
    vintages = defaultdict(dict)
    for name, fields in (("settlements", settled), ("forecasts", weather)):
        for r in data.get(name, []):
            u = positive_int(r["period"], "forecast period") if name == "forecasts" else None
            at = instant(r["available_at"])
            if at > issue or (u and (u > origin + 1 or at > issue - step * (origin + 1 - u))):
                continue
            key = r["area_id"], u
            if r["area_id"] not in areas or at in vintages[key]:
                raise ValueError(f"Unknown or duplicate vintage {key}")
            vintages[key][at] = {x: numeric(r[x], x) for x in fields}

    rows = []
    for i in sorted(areas):
        a = areas[i]
        fixed = {k: numeric(a[k], k) for k in static}
        publications = sorted(vintages[i, None].items(), reverse=True)
        latest = {}
        for u in range(1, origin + 2):
            cutoff = issue - step * (origin + 1 - u)
            while publications and publications[-1][0] <= cutoff:
                _, latest = publications.pop()
            row = dict(
                area_id=i,
                period=u,
                area=a["area"],
                count=records[i, u]["count"] if u <= origin else None,
                **fixed,
            )
            if u > 1:
                row.update({k: numeric(records[i, u - 1][k], k) for k in lagged})
                choices = vintages[i, u]
                if weather and not choices:
                    raise ValueError(f"No timely forecast for {i}, {u}")
                if choices:
                    row.update(choices[max(choices)])
                if settled and not latest and u == origin + 1:
                    raise ValueError(f"No settled inputs for {i} at issuance")
                row.update(latest)
            rows.append(row)
    return pd.DataFrame(rows), weights, settings
