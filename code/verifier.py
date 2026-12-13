"""Deterministic constraint and schema verifier for generated case outputs."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

REQUIRED_COLUMNS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

JSON_ARRAY_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)

VALID_SOURCE_PREFIXES = (
    "case_",
    "scope_",
    "ad-limit_",
    "delivery_",
    "outcome-report_",
    "secondary-report_",
    "ab-test_",
    "video-segment_",
    "ad_",
    "campaign_",
)


def _parse_json_array(val: Any, col_name: str, errors: list[str]) -> list[dict[str, Any]] | None:
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
        except json.JSONDecodeError as exc:
            errors.append(f"{col_name}: invalid JSON ({exc})")
            return None
    else:
        parsed = val

    if not isinstance(parsed, list):
        errors.append(f"{col_name}: must be a JSON array, got {type(parsed).__name__}")
        return None
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            errors.append(f"{col_name}[{idx}]: must be an object, got {type(item).__name__}")
            return None
    return parsed


def verify_case_output(
    output_row: dict[str, Any],
    request: dict[str, Any],
    perf_data: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Validate schema, budget math, eligibility, caps, secondary limits, and evidence_refs."""
    errors: list[str] = []

    for col in REQUIRED_COLUMNS:
        if col not in output_row:
            errors.append(f"Missing required column: {col}")
    if errors:
        return False, errors

    if str(output_row["case_id"]) != str(request["case_id"]):
        errors.append(f"case_id mismatch: got {output_row['case_id']}, expected {request['case_id']}")

    if not str(output_row.get("rationale", "")).strip():
        errors.append("rationale must be a non-empty string")

    parsed: dict[str, list[dict[str, Any]]] = {}
    for col in JSON_ARRAY_COLUMNS:
        arr = _parse_json_array(output_row[col], col, errors)
        if arr is not None:
            parsed[col] = arr

    if len(parsed) != len(JSON_ARRAY_COLUMNS):
        return False, errors

    # Budget math check
    try:
        budget = float(request["budget_usd"])
        unalloc = float(output_row["unallocated_budget_usd"])
    except (TypeError, ValueError):
        errors.append(f"unallocated_budget_usd must be numeric, got {output_row['unallocated_budget_usd']}")
        return False, errors

    if unalloc < -0.01:
        errors.append(f"unallocated_budget_usd cannot be negative ({unalloc})")

    allocations = parsed["allocations_json"]
    scope_map = {s["scope_id"]: s for s in perf_data.get("scopes", [])}
    limit_map = {(l["scope_id"], l["ad_id"]): l for l in perf_data.get("ad_limits", [])}
    metric_map = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in perf_data.get("metrics", [])}

    total_alloc = 0.0
    spend_by_scope: dict[str, float] = defaultdict(float)
    spend_by_ad_scope: dict[tuple[str, str], float] = defaultdict(float)

    for idx, alloc in enumerate(allocations):
        ad_id = alloc.get("ad_variant_id")
        scope_obj = alloc.get("scope")
        scope_id = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt_raw = alloc.get("allocation_usd")

        if not ad_id or not scope_id or amt_raw is None:
            errors.append(f"allocations_json[{idx}]: must contain ad_variant_id, scope.scope_id, and allocation_usd")
            continue

        try:
            amt = float(amt_raw)
        except (TypeError, ValueError):
            errors.append(f"allocations_json[{idx}]: allocation_usd must be numeric")
            continue

        if amt < 0:
            errors.append(f"allocations_json[{idx}]: negative allocation_usd ({amt})")
        if amt == 0:
            errors.append(f"allocations_json[{idx}]: do not include $0 allocations; omit unfunded placements")

        total_alloc += amt
        spend_by_scope[scope_id] += amt
        spend_by_ad_scope[(scope_id, ad_id)] += amt

        scope_info = scope_map.get(scope_id)
        if scope_info is None:
            errors.append(f"allocations_json[{idx}]: unknown scope_id '{scope_id}' for {request['case_id']}")
        else:
            if scope_info.get("eligible") != 1:
                errors.append(
                    f"allocations_json[{idx}]: scope '{scope_id}' is not eligible (eligible={scope_info.get('eligible')})"
                )
            if scope_info.get("max_spend_usd") == 0:
                errors.append(f"allocations_json[{idx}]: scope '{scope_id}' is closed (max_spend_usd=0)")

        m = metric_map.get((ad_id, scope_id))
        if m is not None:
            sec = m["secondary"]
            if sec["meets_limit"] is False:
                errors.append(
                    f"allocations_json[{idx}]: ({ad_id}, {scope_id}) fails secondary limit "
                    f"({sec['value']}% {sec['operator']} {sec['limit']}%)"
                )
            elif sec["status"] == "pending":
                errors.append(
                    f"allocations_json[{idx}]: ({ad_id}, {scope_id}) has pending secondary metric and cannot be funded"
                )

    if abs((total_alloc + unalloc) - budget) > 0.01:
        errors.append(
            f"Budget mismatch: sum(allocation_usd)={total_alloc:.2f} + unallocated_budget_usd={unalloc:.2f} "
            f"!= budget_usd={budget:.2f}"
        )

    for scope_id, s_spend in spend_by_scope.items():
        scope_info = scope_map.get(scope_id)
        if scope_info and scope_info.get("max_spend_usd") is not None:
            cap = float(scope_info["max_spend_usd"])
            if s_spend > cap + 0.01:
                errors.append(f"Scope cap exceeded for {scope_id}: {s_spend:.2f} > max_spend_usd={cap:.2f}")

    for (scope_id, ad_id), a_spend in spend_by_ad_scope.items():
        lim = limit_map.get((scope_id, ad_id))
        if lim:
            if lim.get("max_spend_usd") is not None and a_spend > float(lim["max_spend_usd"]) + 0.01:
                errors.append(
                    f"Ad limit max_spend_usd exceeded for ({ad_id}, {scope_id}): "
                    f"{a_spend:.2f} > {float(lim['max_spend_usd']):.2f}"
                )
            if lim.get("remaining_capacity") is not None and a_spend > float(lim["remaining_capacity"]) + 0.01:
                errors.append(
                    f"Ad limit remaining_capacity exceeded for ({ad_id}, {scope_id}): "
                    f"{a_spend:.2f} > {float(lim['remaining_capacity']):.2f}"
                )

    # Comparisons schema check
    for idx, comp in enumerate(parsed["comparisons_json"]):
        status = comp.get("status")
        if status == "proposed" and comp.get("comparison_id") is not None:
            errors.append(f"comparisons_json[{idx}]: proposed test must have comparison_id: null")
        for list_field in ("arms", "varied", "held_fixed"):
            val = comp.get(list_field)
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                errors.append(
                    f"comparisons_json[{idx}].{list_field}: must be a list of strings (list[str]), "
                    f"got {type(val).__name__}"
                )

    # Evidence refs check
    ev_refs = parsed["evidence_refs_json"]
    if not ev_refs:
        errors.append("evidence_refs_json must not be empty")
    for idx, ref in enumerate(ev_refs):
        sid = str(ref.get("source_id", "")).strip()
        detail = str(ref.get("detail", "")).strip()
        if not sid or not detail:
            errors.append(f"evidence_refs_json[{idx}]: source_id and detail must be non-empty")
        elif not sid.startswith(VALID_SOURCE_PREFIXES):
            errors.append(f"evidence_refs_json[{idx}]: unrecognized source_id prefix '{sid}'")

    return len(errors) == 0, errors
