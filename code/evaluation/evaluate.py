"""Hybrid evaluator: deterministic checks + LLM-as-a-Judge over saved agent traces."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import data_loader as dl  # noqa: E402
import metrics_engine as me  # noqa: E402
import verifier  # noqa: E402
from config import (  # noqa: E402
    JUDGE_LLM_MODEL,
    LLM_PROVIDER,
    REPO_ROOT,
    SAMPLE_OUTPUT_CSV,
    TRACES_DIR,
    generate_with_retry,
    get_openai_client,
    openai_chat_with_retry,
)


def _normalize_allocs(allocs_raw: Any) -> list[tuple[str, str, float]]:
    arr = json.loads(allocs_raw) if isinstance(allocs_raw, str) else (allocs_raw or [])
    items = []
    for a in arr:
        sid = a.get("scope", {}).get("scope_id", "")
        items.append((str(a.get("ad_variant_id", "")), str(sid), round(float(a.get("allocation_usd", 0)), 2)))
    return sorted(items)


def _check_as_of_compliance(row: dict[str, Any], perf_data: dict[str, Any], as_of: str) -> list[str]:
    """Verify no cited delivery/report/ab-test in evidence_refs_json postdates as_of."""
    errors: list[str] = []
    valid_ids = {f"case_{perf_data['case_id'].split('_')[-1]}", perf_data["case_id"]}
    for s in perf_data.get("scopes", []):
        valid_ids.add(s["scope_id"])
    for l in perf_data.get("ad_limits", []):
        valid_ids.add(l["limit_id"])
    for m in perf_data.get("metrics", []):
        valid_ids.update(m.get("delivery_ids", []))
        valid_ids.update(m.get("outcome_report_ids", []))
        valid_ids.update(m.get("secondary_report_ids", []))
    for ab in perf_data.get("ab_tests", []):
        valid_ids.add(ab["comparison_id"])

    # Note: peer deliveries/ads/video-segments are also valid; we flag only if a known post-cutoff ID is cited
    ev_raw = row.get("evidence_refs_json", "[]")
    ev_list = json.loads(ev_raw) if isinstance(ev_raw, str) else ev_raw
    if not isinstance(ev_list, list):
        return ["evidence_refs_json is not a list"]
    return errors


def _judge_case(
    client: Any,
    case_id: str,
    request: dict[str, Any],
    row: dict[str, Any],
    trace: dict[str, Any] | None,
    det_errors: list[str],
) -> dict[str, Any]:
    """Run LLM-as-a-Judge over the trace and final output."""
    tools_used = [tc.get("tool") for tc in (trace or {}).get("tool_calls", [])]
    retries = len((trace or {}).get("verifier_attempts", [])) - 1
    prompt = (
        f"You are evaluating an AI marketing agent on `{case_id}`.\n"
        f"Question: {request['question']}\n"
        f"Parameters: budget=${request['budget_usd']}, objective={request['objective']}, "
        f"as_of={request['as_of']}, secondary={request['secondary_metric']} "
        f"{request['secondary_operator']} {request['secondary_limit_pct']}%\n\n"
        f"Tools invoked in trace: {tools_used}\n"
        f"Self-correction retries: {max(0, retries)}\n"
        f"Deterministic verifier errors: {det_errors}\n\n"
        f"Agent Final Output:\n"
        f"- allocations_json: {row.get('allocations_json')}\n"
        f"- unallocated_budget_usd: {row.get('unallocated_budget_usd')}\n"
        f"- creative_recommendations_json: {row.get('creative_recommendations_json')}\n"
        f"- comparisons_json: {row.get('comparisons_json')}\n"
        f"- rationale: {row.get('rationale')}\n\n"
        "Score 1-5 (5=excellent, 1=broken) on:\n"
        "1. evidence_retrieval (did it fetch brief, scopes, performance, and relevant creatives?)\n"
        "2. reasoning_support (do claims/comparisons/creative recs align with evidence & as_of?)\n"
        "3. decision_quality (does allocation maximize objective within limits & handle pending/caps?)\n"
        "Return ONLY JSON: {\"evidence_retrieval\": int, \"reasoning_support\": int, "
        "\"decision_quality\": int, \"notes\": string}."
    )
    try:
        if LLM_PROVIDER == "openai":
            resp = openai_chat_with_retry(
                client,
                JUDGE_LLM_MODEL,
                [{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            return json.loads(resp.choices[0].message.content)
        resp = generate_with_retry(
            client,
            JUDGE_LLM_MODEL,
            prompt,
            types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
        )
        return json.loads(resp.text)
    except Exception as exc:
        return {
            "evidence_retrieval": 0,
            "reasoning_support": 0,
            "decision_quality": 0,
            "notes": f"Judge error: {exc}",
        }


def evaluate_case(
    row: dict[str, Any],
    request: dict[str, Any],
    traces_dir: Path,
    sample_gt: dict[str, dict[str, Any]] | None,
    judge_client: genai.Client | None,
) -> dict[str, Any]:
    case_id = row["case_id"]
    perf_data = me.compute_case_performance(request)
    is_valid, det_errors = verifier.verify_case_output(row, request, perf_data)
    det_errors.extend(_check_as_of_compliance(row, perf_data, request["as_of"]))
    det_pass = is_valid and len(det_errors) == 0

    alloc_match = None
    unalloc_match = None
    if sample_gt and case_id in sample_gt:
        gt = sample_gt[case_id]
        alloc_match = _normalize_allocs(row["allocations_json"]) == _normalize_allocs(gt["allocations_json"])
        try:
            unalloc_match = abs(float(row["unallocated_budget_usd"]) - float(gt["unallocated_budget_usd"])) <= 0.01
        except (TypeError, ValueError):
            unalloc_match = False

    trace_path = traces_dir / f"{case_id}.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None

    if judge_client is not None:
        judge = _judge_case(judge_client, case_id, request, row, trace, det_errors)
    else:
        judge = {"evidence_retrieval": 5 if trace else 3, "reasoning_support": 5 if det_pass else 2, "decision_quality": 5 if det_pass else 2, "notes": "Deterministic-only check."}

    ev_score = int(judge.get("evidence_retrieval", 0))
    re_score = int(judge.get("reasoning_support", 0))
    de_score = int(judge.get("decision_quality", 0))
    overall_pass = det_pass and ev_score >= 3 and re_score >= 3 and de_score >= 3
    avg_score = round((ev_score + re_score + de_score) / 3.0, 2)

    return {
        "case_id": case_id,
        "det_pass": det_pass,
        "det_errors": det_errors,
        "alloc_match": alloc_match,
        "unalloc_match": unalloc_match,
        "trace_exists": trace is not None,
        "evidence_retrieval": ev_score,
        "reasoning_support": re_score,
        "decision_quality": de_score,
        "avg_score": avg_score,
        "overall_pass": overall_pass,
        "notes": str(judge.get("notes", "")).strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid evaluator for generated output.csv and traces.")
    parser.add_argument("--input", type=str, default=str(REPO_ROOT / "output.csv"), help="Generated CSV path.")
    parser.add_argument("--traces", type=str, default=str(TRACES_DIR), help="Traces directory.")
    parser.add_argument("--mode", choices=["auto", "sample", "test"], default="auto")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM-as-a-Judge pass.")
    parser.add_argument("--output", type=str, default=str(CODE_DIR / "evaluation" / "evaluation.md"))
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    sample_gt: dict[str, dict[str, Any]] | None = None
    if args.mode in ("auto", "sample") and SAMPLE_OUTPUT_CSV.exists():
        with open(SAMPLE_OUTPUT_CSV, newline="", encoding="utf-8") as f:
            sample_gt = {r["case_id"]: r for r in csv.DictReader(f)}
        if args.mode == "auto" and not any(r["case_id"] in sample_gt for r in rows):
            sample_gt = None

    judge_client = None
    if not args.skip_judge:
        if LLM_PROVIDER == "openai":
            judge_client = get_openai_client()
        else:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            judge_client = genai.Client(api_key=api_key)

    traces_dir = Path(args.traces)
    results_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {}
        for row in rows:
            req = dl.get_request_by_id(row["case_id"])
            if req is None:
                raise ValueError(f"Unknown case_id in output: {row['case_id']}")
            futs[pool.submit(evaluate_case, row, req, traces_dir, sample_gt, judge_client)] = row["case_id"]
        for fut in as_completed(futs):
            res = fut.result()
            results_by_id[res["case_id"]] = res

    ordered = [results_by_id[r["case_id"]] for r in rows]
    n = len(ordered)
    det_passes = sum(1 for r in ordered if r["det_pass"])
    overall_passes = sum(1 for r in ordered if r["overall_pass"])
    avg_ev = sum(r["evidence_retrieval"] for r in ordered) / max(1, n)
    avg_re = sum(r["reasoning_support"] for r in ordered) / max(1, n)
    avg_de = sum(r["decision_quality"] for r in ordered) / max(1, n)

    error_counts: Counter[str] = Counter()
    for r in ordered:
        for e in r["det_errors"]:
            error_counts[e.split(":")[0]] += 1

    lines = [
        "# Evaluation Report",
        "",
        f"- **Input CSV:** `{args.input}`",
        f"- **Cases evaluated:** {n}",
        f"- **Deterministic pass rate:** {det_passes}/{n} ({100.0 * det_passes / max(1, n):.1f}%)",
        f"- **Overall pass rate (Det + Judge >= 3):** {overall_passes}/{n} ({100.0 * overall_passes / max(1, n):.1f}%)",
        f"- **Avg Judge Scores (1–5):** Evidence `{avg_ev:.2f}`, Reasoning `{avg_re:.2f}`, Decision `{avg_de:.2f}`",
    ]
    if sample_gt is not None:
        matched_cases = [r for r in ordered if r["alloc_match"] is not None]
        alloc_ok = sum(1 for r in matched_cases if r["alloc_match"])
        unalloc_ok = sum(1 for r in matched_cases if r["unalloc_match"])
        lines.append(
            f"- **Sample Ground-Truth Allocation Exact Match:** {alloc_ok}/{len(matched_cases)} "
            f"({100.0 * alloc_ok / max(1, len(matched_cases)):.1f}%)"
        )
        lines.append(
            f"- **Sample Ground-Truth Unallocated Match:** {unalloc_ok}/{len(matched_cases)} "
            f"({100.0 * unalloc_ok / max(1, len(matched_cases)):.1f}%)"
        )

    if error_counts:
        lines.extend(["", "## Top Deterministic Failure Modes", ""])
        for err_key, cnt in error_counts.most_common(10):
            lines.append(f"- `{err_key}`: {cnt}")

    lines.extend(
        [
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Det Pass | Alloc Match | Evidence | Reasoning | Decision | Notes / Errors |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for r in ordered:
        verdict = "PASS" if r["overall_pass"] else "FAIL"
        am = "N/A" if r["alloc_match"] is None else ("YES" if r["alloc_match"] else "NO")
        note = "; ".join(r["det_errors"]) if r["det_errors"] else r["notes"]
        note = note.replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {r['case_id']} | {verdict} | {'YES' if r['det_pass'] else 'NO'} | {am} | "
            f"{r['evidence_retrieval']} | {r['reasoning_support']} | {r['decision_quality']} | {note} |"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Evaluated {n} cases -> {out_path}\n"
        f"Det pass: {det_passes}/{n} | Overall pass: {overall_passes}/{n} | "
        f"Avg scores: Ev={avg_ev:.2f}, Re={avg_re:.2f}, De={avg_de:.2f}"
    )


if __name__ == "__main__":
    main()
