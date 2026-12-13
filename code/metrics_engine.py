"""Deterministic metric calculation, secondary limit checks, and A/B test aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import data_loader as dl


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _check_operator(value: float | None, operator: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == "<":
        return value < limit
    if operator == ">=":
        return value >= limit
    if operator == ">":
        return value > limit
    if operator == "==":
        return value == limit
    return None


def _report_status(val: Any, settles_on: str | None, as_of: str) -> str:
    if val is not None:
        return "confirmed"
    if settles_on and settles_on > as_of:
        return "pending"
    return "unavailable"


def _compute_primary(
    objective: str,
    spend_usd: float,
    outcomes: int | None,
    outcome_status: str,
    outcome_value_usd: float | None,
    incentive_cost_usd: float | None,
) -> dict[str, Any]:
    if objective == "cost_per_outcome":
        if outcome_status != "confirmed" or outcomes is None:
            return {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": outcome_status}
        if outcomes <= 0:
            return {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "unavailable"}
        return {
            "name": "cost_per_outcome",
            "value": round(spend_usd / outcomes, 2),
            "unit": "USD",
            "status": "confirmed",
        }

    if objective == "max_confirmed_outcomes":
        return {
            "name": "max_confirmed_outcomes",
            "value": outcomes if outcome_status == "confirmed" else None,
            "unit": "count",
            "status": outcome_status,
        }

    if objective == "net_value":
        if outcome_status != "confirmed" or outcomes is None or outcome_value_usd is None:
            return {"name": "net_value", "value": None, "unit": "USD", "status": outcome_status}
        per_unit = outcome_value_usd - (incentive_cost_usd or 0.0)
        net_val = round(outcomes * per_unit - spend_usd, 2)
        return {"name": "net_value", "value": net_val, "unit": "USD", "status": "confirmed"}

    return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}


def compute_case_performance(request: dict[str, Any]) -> dict[str, Any]:
    """Compute primary & secondary metrics for all (ad_id, scope_id) pairs in a case."""
    case_id = request["case_id"]
    as_of = request["as_of"]
    objective = request["objective"]
    outcome_value_usd = _to_float(request.get("outcome_value_usd"))
    incentive_cost_usd = _to_float(request.get("incentive_cost_usd"))
    sec_metric_name = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = _to_float(request.get("secondary_limit_pct"))

    scope_data = dl.get_scopes_and_limits(case_id, as_of)
    scopes = scope_data["scopes"]
    scope_map = {s["scope_id"]: s for s in scopes}
    limit_map = {(l["scope_id"], l["ad_id"]): l for l in scope_data["ad_limits"]}
    budget_usd = float(request["budget_usd"])
    deliveries = dl.get_deliveries_for_scopes(list(scope_map.keys()), as_of)
    delivery_ids = [d["delivery_id"] for d in deliveries]

    outcomes_by_deliv = dl.get_latest_outcome_reports(delivery_ids, as_of)
    secondary_by_deliv = dl.get_latest_secondary_reports(delivery_ids, as_of)

    # Group deliveries by (ad_id, scope_id)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in deliveries:
        grouped[(d["ad_id"], d["scope_id"])].append(d)

    metrics_list: list[dict[str, Any]] = []
    for (ad_id, scope_id), delivs in grouped.items():
        total_spend = sum(float(d["spend_usd"]) for d in delivs)

        # Aggregate outcome reports across deliveries in this (ad_id, scope_id)
        out_reports = [outcomes_by_deliv.get((d["delivery_id"], "outcome")) for d in delivs]
        if any(r is None for r in out_reports):
            out_status = "unavailable"
            total_outcomes = None
        else:
            pending_out = [r for r in out_reports if _report_status(r["count"], r["settles_on"], as_of) == "pending"]
            if pending_out:
                out_status = "pending"
                total_outcomes = None
            elif any(r["count"] is None for r in out_reports):
                out_status = "unavailable"
                total_outcomes = None
            else:
                out_status = "confirmed"
                total_outcomes = sum(int(r["count"]) for r in out_reports)

        primary = _compute_primary(
            objective=objective,
            spend_usd=total_spend,
            outcomes=total_outcomes,
            outcome_status=out_status,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )

        # Aggregate secondary reports across deliveries
        sec_reports = [secondary_by_deliv.get((d["delivery_id"], sec_metric_name)) for d in delivs]
        if any(r is None for r in sec_reports):
            sec_status = "unavailable"
            sec_val = None
            sec_num = None
            sec_den = None
        else:
            pending_sec = [
                r for r in sec_reports if _report_status(r["numerator"], r["settles_on"], as_of) == "pending"
            ]
            if pending_sec:
                sec_status = "pending"
                sec_val = None
                sec_num = None
                sec_den = sum(int(r["denominator"]) for r in sec_reports if r["denominator"] is not None)
            elif any(r["numerator"] is None or not r["denominator"] for r in sec_reports):
                sec_status = "unavailable"
                sec_val = None
                sec_num = None
                sec_den = None
            else:
                sec_num = sum(int(r["numerator"]) for r in sec_reports)
                sec_den = sum(int(r["denominator"]) for r in sec_reports)
                if sec_den <= 0:
                    sec_status = "unavailable"
                    sec_val = None
                else:
                    sec_status = "confirmed"
                    sec_val = round(100.0 * sec_num / sec_den, 2)

        meets_limit = _check_operator(sec_val, sec_op, sec_limit)
        scope_info = scope_map[scope_id]
        lim_info = limit_map.get((scope_id, ad_id))

        caps = [
            float(c)
            for c in (
                scope_info.get("max_spend_usd"),
                lim_info.get("max_spend_usd") if lim_info else None,
                lim_info.get("remaining_capacity") if lim_info else None,
            )
            if c is not None
        ]
        effective_cap_usd = round(min(caps), 2) if caps else None

        is_bookable = (
            scope_info.get("eligible") == 1
            and scope_info.get("max_spend_usd") != 0
            and primary["status"] == "confirmed"
            and sec_status == "confirmed"
            and meets_limit is True
            and (effective_cap_usd is None or effective_cap_usd > 0)
        )
        if not is_bookable:
            max_bookable_usd = 0.0
        elif effective_cap_usd is not None:
            max_bookable_usd = round(min(budget_usd, effective_cap_usd), 2)
        else:
            max_bookable_usd = round(budget_usd, 2)

        metrics_list.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "scope_region": scope_info.get("region"),
                "scope_eligible": scope_info.get("eligible"),
                "scope_max_spend_usd": scope_info.get("max_spend_usd"),
                "effective_cap_usd": effective_cap_usd,
                "max_bookable_usd": max_bookable_usd,
                "spend_usd": round(total_spend, 2),
                "qualifying_outcomes": total_outcomes,
                "primary": primary,
                "secondary": {
                    "name": sec_metric_name,
                    "value": sec_val,
                    "unit": "percent",
                    "status": sec_status,
                    "operator": sec_op,
                    "limit": sec_limit,
                    "meets_limit": meets_limit,
                    "numerator": sec_num,
                    "denominator": sec_den,
                },
                "delivery_ids": [d["delivery_id"] for d in delivs],
                "outcome_report_ids": [r["report_id"] for r in out_reports if r],
                "secondary_report_ids": [r["report_id"] for r in sec_reports if r],
            }
        )

    eligible_for_ranking = [
        m for m in metrics_list if m["max_bookable_usd"] > 0 and m["primary"]["value"] is not None
    ]
    reverse_sort = objective in ("net_value", "max_confirmed_outcomes")
    eligible_for_ranking.sort(key=lambda m: float(m["primary"]["value"]), reverse=reverse_sort)
    ranked_eligible_placements = [
        {
            "ad_variant_id": m["ad_variant_id"],
            "scope_id": m["scope"]["scope_id"],
            "scope_region": m["scope_region"],
            "primary_value": m["primary"]["value"],
            "secondary_value": m["secondary"]["value"],
            "effective_cap_usd": m["effective_cap_usd"],
            "max_bookable_usd": m["max_bookable_usd"],
        }
        for m in eligible_for_ranking
    ]

    # Also build A/B test summaries
    ab_rows = dl.get_ab_tests_for_deliveries(delivery_ids, as_of)
    ab_tests = _summarize_ab_tests(ab_rows, deliveries, outcomes_by_deliv, secondary_by_deliv, request)

    return {
        "case_id": case_id,
        "as_of": as_of,
        "scopes": scopes,
        "ad_limits": scope_data["ad_limits"],
        "ranked_eligible_placements": ranked_eligible_placements,
        "metrics": metrics_list,
        "ab_tests": ab_tests,
    }


def _summarize_ab_tests(
    ab_rows: list[dict[str, Any]],
    deliveries: list[dict[str, Any]],
    outcomes_by_deliv: dict[tuple[str, str], dict[str, Any]],
    secondary_by_deliv: dict[tuple[str, str], dict[str, Any]],
    request: dict[str, Any],
) -> list[dict[str, Any]]:
    """Aggregate completed A/B tests by comparison_id and arm_id."""
    if not ab_rows:
        return []
    deliv_map = {d["delivery_id"]: d for d in deliveries}
    as_of = request["as_of"]
    objective = request["objective"]
    outcome_value_usd = _to_float(request.get("outcome_value_usd"))
    incentive_cost_usd = _to_float(request.get("incentive_cost_usd"))
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = _to_float(request.get("secondary_limit_pct"))

    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ab_rows:
        by_comp[r["comparison_id"]].append(r)

    summaries: list[dict[str, Any]] = []
    for comp_id, rows in by_comp.items():
        arms_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            arms_grouped[r["arm_id"]].append(r)

        arm_summaries: list[dict[str, Any]] = []
        for arm_id, arm_rows in sorted(arms_grouped.items()):
            d_ids = [ar["delivery_id"] for ar in arm_rows]
            arm_delivs = [deliv_map[did] for did in d_ids if did in deliv_map]
            spend = sum(float(d["spend_usd"]) for d in arm_delivs)
            ad_ids = sorted({d["ad_id"] for d in arm_delivs})

            out_reps = [outcomes_by_deliv.get((did, "outcome")) for did in d_ids]
            if all(r and r["count"] is not None for r in out_reps):
                out_status = "confirmed"
                outcomes = sum(int(r["count"]) for r in out_reps)
            elif any(r and _report_status(r["count"], r["settles_on"], as_of) == "pending" for r in out_reps):
                out_status = "pending"
                outcomes = None
            else:
                out_status = "unavailable"
                outcomes = None

            primary = _compute_primary(objective, spend, outcomes, out_status, outcome_value_usd, incentive_cost_usd)

            sec_reps = [secondary_by_deliv.get((did, sec_metric)) for did in d_ids]
            if all(r and r["numerator"] is not None and r["denominator"] for r in sec_reps):
                num = sum(int(r["numerator"]) for r in sec_reps)
                den = sum(int(r["denominator"]) for r in sec_reps)
                sec_val = round(100.0 * num / den, 2) if den > 0 else None
                sec_status = "confirmed" if sec_val is not None else "unavailable"
            elif any(r and _report_status(r["numerator"], r["settles_on"], as_of) == "pending" for r in sec_reps):
                num, den, sec_val, sec_status = None, None, None, "pending"
            else:
                num, den, sec_val, sec_status = None, None, None, "unavailable"

            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": ad_ids,
                    "delivery_ids": d_ids,
                    "spend_usd": round(spend, 2),
                    "qualifying_outcomes": outcomes,
                    "primary": primary,
                    "secondary": {
                        "name": sec_metric,
                        "value": sec_val,
                        "status": sec_status,
                        "numerator": num,
                        "denominator": den,
                        "meets_limit": _check_operator(sec_val, sec_op, sec_limit),
                    },
                }
            )

        summaries.append(
            {
                "comparison_id": comp_id,
                "assignment_method": rows[0]["assignment_method"],
                "changed_element": rows[0]["changed_element"],
                "held_fixed": rows[0]["held_fixed"],
                "reported_on": rows[0]["reported_on"],
                "arms": arm_summaries,
            }
        )
    return summaries
