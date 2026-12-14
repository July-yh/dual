"""Opt-in import of audited JSONL study records via a local, explicit crosswalk.

Mappings identify which studies to consider. They supply local codes and
conditions, not new findings. A review is a signed-off mapping, never an
automatically inferred approval or a substitute for the original study audit.
"""

import json
from pathlib import Path

from .evidence import _present, validate_conditions
from .inputs import instant


KINDS = {"风险因素与机制线索": "factor", "治理措施效果": "measure"}
REQUIRED = {"id", "crash_type", "available_at", "requires"}
SELECTORS = {"participant", "feature", "time_band"}


def _card(record, mapping):
    key = record["id"]
    audit = record.get("audit", {})
    kind = KINDS.get(record.get("type"))
    if not kind or audit.get("source_and_inclusion") != "passed":
        raise ValueError(f"{key}: unknown type or source and inclusion audit not passed")
    review_status = audit.get("project_independent_expert_review")
    if review_status not in {"pending", "passed"}:
        raise ValueError(f"{key}: missing or rejected independent review status")
    source = record["source"]
    url = source.get("record_url") or source.get("primary_url")
    if not all(
        _present(value)
        for value in (
            url,
            source.get("locator"),
            source.get("title"),
            record.get("factor"),
            record.get("conditional_finding"),
            record.get("recommended_check"),
        )
    ):
        raise ValueError(f"{key}: incomplete finding or source")
    if not record["applicability"].get("study_conditions") or not record["measured_outcome"]:
        raise ValueError(f"{key}: missing study conditions or outcome")
    if (
        kind == "measure"
        and record["evidence_strength"].get("record_approved_by_catalogue") is not True
    ):
        raise ValueError(f"{key}: catalog approval missing")

    if not REQUIRED <= mapping.keys() <= REQUIRED | SELECTORS | {"review"}:
        raise ValueError(f"{key}: invalid mapping fields")
    for name in (SELECTORS | {"crash_type", "available_at"}) & mapping.keys():
        if not _present(mapping[name]):
            raise ValueError(f"{key}: missing {name}")
    validate_conditions(mapping["requires"], kind, key)

    available = mapping["available_at"]
    if instant(available).year < int(source["year"]):
        raise ValueError(f"{key}: available_at predates the study")
    if "review" in mapping or (kind == "measure" and review_status != "passed"):
        review = mapping.get("review")
        if (
            not isinstance(review, dict)
            or set(review) != {"reviewer", "reviewed_at", "reason"}
            or not all(_present(v) for v in review.values())
        ):
            raise ValueError(f"{key}: approved mapping review required")
        available = max(available, review["reviewed_at"], key=instant)

    provenance = {
        k: record[k]
        for k in (
            "study_object",
            "measured_outcome",
            "applicability",
            "evidence_strength",
            "feature_alignment",
            "audit",
            "source",
            "effect",
        )
        if k in record
    }
    provenance["mapping_available_at"] = mapping["available_at"]
    if "review" in mapping:
        provenance["mapping_review"] = mapping["review"]
    return {
        "id": key,
        "kind": kind,
        "title": record["factor"],
        "source": url,
        "finding": record["conditional_finding"],
        "check": record["recommended_check"],
        "available_at": available,
        "provenance": provenance,
        **{k: mapping[k] for k in sorted(SELECTORS | {"crash_type", "requires"}) if k in mapping},
    }


def load_library(path, mappings):
    """Load explicitly mapped records only. Ambiguous IDs fail closed."""
    if not isinstance(mappings, list):
        raise ValueError("Mappings must be a list")
    selected = {}
    for mapping in mappings:
        if not isinstance(mapping, dict) or not _present(mapping.get("id")):
            raise ValueError("Missing mapping id")
        key = mapping["id"]
        if key in selected:
            raise ValueError(f"Duplicate mapping id {key}")
        selected[key] = mapping
    cards = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            key = record["id"]
            if key in selected:
                if key in cards:
                    raise ValueError(f"Duplicate study record id {key}")
                cards[key] = _card(record, selected[key])
    missing = selected.keys() - cards.keys()
    if missing:
        raise ValueError("Unrecognized study IDs: " + ", ".join(sorted(missing)))
    return [cards[k] for k in selected]
