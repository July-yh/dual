"""One release is immutable. Outcome scoring has a separate entry point."""

import hashlib
import json
from collections import defaultdict
from datetime import timedelta
from itertools import pairwise
from statistics import mean

from . import SCHEMA_VERSION
from .decision import decide
from .evidence import analyze_area, snapshot_events
from .forecast import core, forecast
from .inputs import instant, prepare, history, positive_int


def rank(rows, k):
    # The neutral counterfactual must rerank the full eligible set, including ties.
    for score, field in (("neutral_probability", "neutral_rank"), ("probability", "rank")):
        rows.sort(key=lambda r: (-r[score], r["area_id"]))
        for i, r in enumerate(rows, 1):
            r[field] = i
    for r in rows:
        r["selected"] = r["rank"] <= k
        r["rank_gain"] = r["neutral_rank"] - r["rank"]
        r["change"] = (
            ("entered" if r["selected"] else "exited")
            if r["selected"] != (r["neutral_rank"] <= k)
            else "unchanged"
        )


def scenarios(rows, threshold, labels=None):
    groups = defaultdict(list)
    for r in rows:
        delta = r["delta_probability"]
        label = (
            "高" if r["base_density"] >= threshold else "低",
            "上调" if delta > 1e-10 else "下调" if delta < -1e-10 else "不变",
            "高" if r["features"]["neighbor_risk_lag1"] >= threshold else "低",
        )
        groups[label].append(r)
    stats = []
    for (b, a, n), group in sorted(groups.items()):
        entry = dict(
            baseline=b,
            adjustment=a,
            neighborhood=n,
            n=len(group),
            selected=sum(x["selected"] for x in group),
            mean_probability=mean(x["probability"] for x in group),
            mean_delta=mean(x["delta_probability"] for x in group),
        )
        if labels is not None:
            entry["actual_fraction"] = mean(labels[r["area_id"]] for r in group)
            for side in ("entered", "exited"):
                entry[side + "_hits"] = sum(
                    labels[r["area_id"]] for r in group if r["change"] == side
                )
        stats.append(entry)
    return stats


def comparisons(rows):
    """Find the nearest pair with different labels along each sorted axis."""

    def pattern(r):
        return {
            (p["crash_type"], p["time_band"], tuple(p["participants"]))
            for p in r["evidence"]["patterns"]
        }

    selected = [r for r in rows if r["selected"] and pattern(r)]
    changed = [r for r in rows if abs(r["delta_probability"]) > 1e-10]
    pairs = []
    for kind, field, pool, label in (
        ("similar_warning", "probability", selected, pattern),
        ("similar_baseline", "base_density", changed, lambda r: r["delta_probability"] > 0),
    ):
        adjacent = pairwise(sorted(pool, key=lambda r: (r[field], r["area_id"])))
        best = min(
            (
                (b[field] - a[field], a["area_id"], b["area_id"])
                for a, b in adjacent
                if label(a) != label(b)
            ),
            default=None,
        )
        if best:
            gap, left, right = best
            pairs.append(dict(kind=kind, left=left, right=right, gap=gap))
    return pairs


def release(data, client=None):
    panel, weights, cfg = prepare(data)
    rows = forecast(panel, weights, cfg)
    rank(rows, cfg["k"])
    events = snapshot_events(data.get("events", []), cfg["issued_at"])
    known_sites = [
        s for s in data.get("sites", []) if instant(s["available_at"]) <= instant(cfg["issued_at"])
    ]
    if (set(events) | {s["area_id"] for s in known_sites}) - weights.keys():
        raise ValueError("Event and site area_id values must match the study area IDs")
    for row in rows:
        evidence = analyze_area(
            row, events.get(row["area_id"], []), known_sites, data.get("knowledge", []), cfg
        )
        texts = evidence.pop("narratives")
        row["evidence"] = evidence
        row["decision"] = decide(row, texts, client)
    report = dict(
        schema_version=SCHEMA_VERSION,
        model="RTSRDA-LLM/STRP",
        model_version=cfg.get("model_version", "strp-v1"),
        input_version=cfg.get("input_version", "unversioned"),
        issued_at=cfg["issued_at"],
        origin=cfg["origin"],
        target_period=cfg["origin"] + 1,
        period_days=cfg["period_days"],
        threshold=cfg["threshold"],
        k=cfg["k"],
        synthetic=data.get("synthetic", False),
        feature_groups=data["feature_groups"],
        areas=rows,
        settings={
            key: cfg[key]
            for key in (
                "window_days",
                "min_events",
                "min_dates",
                "threshold_end",
                "tree_params",
                "rhos",
                "qs",
                "extra_state_pairs",
                "training_start",
                "tuning",
            )
            if key in cfg
        },
        comparisons=comparisons(rows),
        scenarios=scenarios(rows, cfg["threshold"]),
    )
    if data.get("geojson"):
        geo = data["geojson"]
        keys = [f["properties"]["area_id"] for f in geo["features"]]
        if geo["type"] != "FeatureCollection" or sorted(keys) != sorted(weights):
            raise ValueError("GeoJSON area_id must match all candidate areas exactly once")
        report["geojson"] = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"area_id": f["properties"]["area_id"]},
                    "geometry": {
                        "type": f["geometry"]["type"],
                        "coordinates": f["geometry"]["coordinates"],
                    },
                }
                for f in geo["features"]
            ],
        }
    # Do not hash the unreleased bundle, which could include future events/outcomes.
    report["run_id"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()[:24]
    return report


def _distribution_metrics(rows, counts, name):
    """Score the predictive distribution before assimilation of the target counts."""
    import numpy as np

    distributions = [r["count_models"][name] for r in rows]

    def vector(key):
        return np.asarray([d[key] for d in distributions], dtype=float)

    area = np.asarray([r["area"] for r in rows], dtype=float)
    y = np.asarray([counts[r["area_id"]] for r in rows], dtype=float)
    density = y / area
    residual = density - vector("density")
    low, high = vector("low"), vector("high")
    logp, _, _ = core.LatentStateFilter(rows[0]["parameters"]["nodes"]).observe(
        y, vector("log_baseline"), vector("state_mean"), vector("state_variance")
    )
    total = float(np.sum((density - density.mean()) ** 2))
    return dict(
        mae_density=float(np.mean(abs(residual))),
        rmse_density=float(np.sqrt(np.mean(residual**2))),
        r2_density=float(1 - np.sum(residual**2) / total) if total > 0 else None,
        log_score=float(logp.mean()),
        coverage_95=float(np.mean((low <= y) & (y <= high))),
        interval_width_density=float(np.mean((high - low) / area)),
    )


def backtest(data, first_target, *, workbook_weather=None):
    """Expand the training window. Only the evaluator is given the outcomes."""
    from sklearn.metrics import average_precision_score

    cfg = data["settings"]
    end = cfg["origin"]
    if not 3 <= positive_int(first_target, "first_target") <= end:
        raise ValueError("Dates must include training history and observed test outcomes")
    at = instant(cfg["issued_at"])
    step = timedelta(days=cfg["period_days"])
    truth = history(data, end, at, step)
    if workbook_weather is not None:
        from .research import archive_weather

        weather = archive_weather(workbook_weather, data)
    periods = []
    for target in range(first_target, end + 1):
        issue = at - step * (end - target + 1)
        snapshot = {
            **data,
            "settings": {**cfg, "origin": target - 1, "issued_at": issue.isoformat()},
        }
        panel, weights, settings = prepare(snapshot)
        if workbook_weather is not None:
            panel = panel.join(weather, on=["area_id", "period"], validate="one_to_one")
            settings["features"] = settings["features"] + list(core.WEATHER)
        rows = forecast(panel, weights, settings, with_distributions=True)
        k = settings["k"]
        rank(rows, k)
        counts = {r["area_id"]: truth[r["area_id"], target]["count"] for r in rows}
        labels = {
            r["area_id"]: int(counts[r["area_id"]] / r["area"] >= settings["threshold"])
            for r in rows
        }
        actual = sum(labels.values())
        metrics = {}
        choices = {
            "A-S2": "probability",
            "state_mean_zero": "neutral_probability",
            "mean_density": "expected_density",
            "A-S0": None,
            "A-S1": None,
        }
        for name, field in choices.items():
            scores = {r["area_id"]: r[field] if field else r["ablations"][name] for r in rows}
            pick = sorted(scores, key=lambda i: (-scores[i], i))[:k]
            hits = sum(labels[i] for i in pick)
            metrics[name] = dict(
                hits=hits,
                precision=hits / k,
                recall=hits / actual if actual else None,
                ap=(
                    float(
                        average_precision_score(list(labels.values()), [scores[i] for i in labels])
                    )
                    if actual
                    else None
                ),
                brier=(
                    mean((scores[i] - labels[i]) ** 2 for i in labels)
                    if name != "mean_density"
                    else None
                ),
            )
            if name != "mean_density":
                metrics[name].update(_distribution_metrics(rows, counts, name))
        changes = {
            side: [r["area_id"] for r in rows if r["change"] == side]
            for side in ("entered", "exited")
        }
        gain = sum(labels[i] for i in changes["entered"]) - sum(
            labels[i] for i in changes["exited"]
        )
        periods.append(
            dict(
                target_period=target,
                parameters=rows[0]["parameters"],
                actual_positive=actual,
                metrics=metrics,
                changes=changes,
                net_hits_vs_neutral=gain,
                scenarios=scenarios(rows, settings["threshold"], labels),
            )
        )
    summary = {}
    for name in choices:
        totals = [p["metrics"][name] for p in periods]
        summary[name] = {"hits": sum(r["hits"] for r in totals)}
        for measure in sorted(totals[0].keys() - {"hits"}):
            valid = [r[measure] for r in totals if r[measure] is not None]
            summary[name]["mean_period_" + measure] = mean(valid) if valid else None
    return {
        "weather_source": (
            "workbook_assumed_forecast_unverified"
            if workbook_weather is not None
            else "dated_forecasts" if data["feature_groups"].get("forecast") else "excluded"
        ),
        "training_start": cfg.get("training_start", 2),
        "tuning": cfg.get("tuning"),
        "overlaps_development": (
            (
                first_target <= cfg["tuning"]["development_end"]
                and end >= cfg["tuning"]["first_origin"]
            )
            if cfg.get("tuning")
            else None
        ),
        "threshold": settings["threshold"],
        "first_target": first_target,
        "periods": periods,
        "k": k,
        "total_slots": k * len(periods),
        "summary": summary,
    }
