"""As-of local diagnosis. Count distinct events before consulting SHAP or studies."""

from collections import Counter, defaultdict
from datetime import timedelta
from math import isfinite

from .inputs import instant


def _present(value):
    return isinstance(value, str) and bool(value.strip())


def _scalar(value):
    return (
        value is None
        or isinstance(value, (str, bool, int))
        or (isinstance(value, float) and isfinite(value))
    )


def _equal(a, b):
    # JSON true and 1 are different observations, despite Python equality.
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def validate_conditions(requires, kind, card_id):
    if not isinstance(requires, dict) or (kind == "measure" and not requires):
        raise ValueError(f"Check applicability conditions for {card_id}")
    for key, expected in requires.items():
        if (
            not _present(key)
            or not _scalar(expected)
            or expected is None
            or isinstance(expected, str)
            and not _present(expected)
        ):
            raise ValueError(f"Invalid condition on {card_id}")


def _latest(records, id_key, issued):
    """Use only a record's latest available revision, never count edits as events."""
    versions = {}
    for record in records:
        at = instant(record["available_at"])
        if at > issued:
            continue
        if id_key == "event_id" and instant(record["occurred_at"]) >= issued:
            continue
        key = record.get(id_key)
        if not _present(key):
            raise ValueError(f"Missing {id_key}")
        previous = versions.get(key)
        if previous is None or previous[0] < at:
            versions[key] = (at, record)
        elif previous[0] == at and previous[1] != record:
            raise ValueError(f"Conflicting versions of {id_key} {key} at {at}")
    return [versions[key][1] for key in sorted(versions)]


def snapshot_events(events, issued_at: str) -> dict[str, list]:
    """Resolve event revisions before assigning them to areas for a batch release."""
    groups = defaultdict(list)
    for event in _latest(events, "event_id", instant(issued_at)):
        groups[event["area_id"]].append(event)
    return dict(groups)


def _site_facts(sites, area_id, issued):
    """Keep the newest source per field. Explicit null withdraws an old fact."""
    by_site = defaultdict(dict)
    for site in sites:
        if site["area_id"] != area_id:
            continue
        at = instant(site["available_at"])
        if at > issued:
            continue
        facts = by_site[site["site_id"]]
        source = {k: site[k] for k in ("available_at", "source", "reviewer", "run_id") if k in site}
        for field, value in site["facts"].items():
            if not _present(field) or not _scalar(value):
                raise ValueError("Site facts require named scalar values")
            previous = facts.get(field)
            if previous is None or previous[0] < at:
                facts[field] = (at, value, source)
            elif previous[0] == at and not _equal(previous[1], value):
                raise ValueError(f"Conflicting values for {field} at {site['site_id']} / {at}")
    return by_site


def _events(events, area_id, issued, start):
    groups = defaultdict(list)
    missing = Counter()
    total = 0
    for event in _latest(events, "event_id", issued):
        if event["area_id"] != area_id:
            continue
        occurred = instant(event["occurred_at"])
        if occurred < start:
            continue
        total += 1
        keys = ("crash_type", "time_band", "site_id")
        absent = [k for k in keys if not _present(event.get(k))]
        missing.update(absent)
        if not _present(event.get("participant")):
            missing["participant"] += 1
        if not absent:
            # Cross-day recurrence is defined in the region's local time.
            day = occurred.astimezone(issued.tzinfo).date().isoformat()
            groups[tuple(event[k] for k in keys)].append((day, event))
    return groups, {
        "events_in_window": total,
        "valid_events": sum(map(len, groups.values())),
        "missing_fields": dict(missing),
    }


def _reviews(sites, area_id, issued):
    """A site's last decision can hold a measure, never certify applicability."""
    by_card = {}
    for review in sites:
        if review["area_id"] != area_id or "card_id" not in review:
            continue
        at = instant(review["available_at"])
        if at > issued:
            continue
        fields = ("disposition", "reason", "reviewer", "available_at", "run_id")
        if not all(_present(review.get(k)) for k in (*fields, "card_id", "site_id")) or review[
            "disposition"
        ] not in {"采纳", "暂缓", "排除"}:
            raise ValueError("Incomplete or unknown site review")
        key = review["site_id"], review["card_id"]
        info = {k: review[k] for k in fields}
        prev = by_card.get(key)
        if prev is None or prev[0] < at:
            by_card[key] = (at, info)
        elif prev[0] == at and prev[1] != info:
            raise ValueError("Ambiguous measure review")
    return {k: entry[1] for k, entry in by_card.items()}


def _screen(card, pattern, site, row):
    """A matching study supplies a hypothesis, never a missing local fact."""
    if not all(_present(card.get(k)) for k in ("title", "source", "check")):
        raise ValueError(f"Incomplete knowledge source {card['id']}")
    requires = card["requires"]
    validate_conditions(requires, card["kind"], card["id"])
    facts, sources = {}, {}
    missing, conflicts = [], []
    for key, expected in sorted(requires.items()):
        if key in site:
            _, facts[key], sources[key] = site[key]
        actual = facts.get(key)
        if actual is None or isinstance(actual, str) and not _present(actual):
            missing.append(key)
        elif not _equal(actual, expected):
            conflicts.append(key)
    feature = card.get("feature")
    return {
        **{k: card[k] for k in ("id", "kind", "title", "source", "check", "available_at")},
        **({"provenance": card["provenance"]} if "provenance" in card else {}),
        **pattern,
        "finding": card.get("finding", ""),
        "feature": feature,
        "feature_value": row["features"].get(feature),
        "shap_value": row["shap"].get(feature),
        "requires": requires,
        "facts": facts,
        "fact_sources": sources,
        "missing": missing,
        "conflicts": conflicts,
        "status": "conflict" if conflicts else "missing" if missing else "supported",
    }


def analyze_area(row, events, sites, knowledge, settings):
    """Match exact type, time band, site and (when specified) recurring participant.

    Event IDs are globally unique. Inputs use timezone-aware ISO 8601 timestamps.
    The caller must segregate narratives from the public, numerical forecast.
    """
    issued = instant(settings["issued_at"])
    days = settings["window_days"]
    min_events, min_dates = settings["min_events"], settings["min_dates"]
    if (
        any(type(x) is not int for x in (days, min_events, min_dates))
        or days < 1
        or min_events < 2
        or min_dates < 2
    ):
        raise ValueError("Require a positive window_days and min_events, min_dates >= 2")
    groups, quality = _events(events, row["area_id"], issued, issued - timedelta(days=days))
    facts = _site_facts(sites, row["area_id"], issued)
    reviews = _reviews(sites, row["area_id"], issued)
    cards = defaultdict(list)
    for card in _latest(knowledge, "id", issued):
        if card["kind"] not in ("factor", "measure") or not _present(card["crash_type"]):
            raise ValueError(f"Unrecognized knowledge schema for {card['id']}")
        cards[card["crash_type"]].append(card)

    result = {"patterns": [], "factors": [], "measures": [], "quality": quality, "narratives": {}}
    for (kind, band, location), records in sorted(groups.items()):
        dates = sorted({day for day, _ in records})
        if len(records) < min_events or len(dates) < min_dates:
            continue
        pattern = {
            "crash_type": kind,
            "site_id": location,
            "time_band": band,
            "count": len(records),
            "dates": dates,
            "event_ids": [e["event_id"] for _, e in records],
            "participants": sorted(
                {e["participant"] for _, e in records if _present(e.get("participant"))}
            ),
        }
        result["patterns"].append(pattern)
        for _, event in records:
            if _present(event.get("narrative")):
                result["narratives"][event["event_id"]] = event["narrative"]
        for card in cards[kind]:
            if card.get("time_band") and card["time_band"] != band:
                continue
            applicable = pattern
            if card.get("participant"):
                subset = [(d, e) for d, e in records if e.get("participant") == card["participant"]]
                valid_days = sorted({d for d, _ in subset})
                if len(subset) < min_events or len(valid_days) < min_dates:
                    continue
                applicable = {
                    **pattern,
                    "participants": [card["participant"]],
                    "dates": valid_days,
                    "count": len(subset),
                    "event_ids": [e["event_id"] for _, e in subset],
                }
            match = _screen(card, applicable, facts[location], row)
            if card["kind"] == "measure" and (location, card["id"]) in reviews:
                match["review"] = reviews[location, card["id"]]
            result[card["kind"] + "s"].append(match)
    # Attribution orders hypotheses, never overrides a failed site condition.
    result["factors"].sort(key=lambda c: (-abs(c["shap_value"] or 0), c["id"]))
    return result
