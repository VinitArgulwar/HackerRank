"""CLI entrypoint for running the marketing agent on sample, test, or targeted cases."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import data_loader as dl
import metrics_engine as me
import verifier
from config import CODE_DIR, OUTPUT_CSV_PATH, TRACES_DIR
from creative_inspector import CreativeInspector
from planner import MarketingPlanner
from usage_tracker import UsageTracker
from verifier import REQUIRED_COLUMNS


def _serialize_row(output_obj: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for col in REQUIRED_COLUMNS:
        val = output_obj.get(col)
        if col.endswith("_json"):
            if isinstance(val, str):
                parsed = json.loads(val)
                row[col] = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            else:
                row[col] = json.dumps(val if val is not None else [], ensure_ascii=False, separators=(",", ":"))
        else:
            row[col] = str(val).replace("\r\n", " ").replace("\n", " ").strip() if isinstance(val, str) else val
    return row


def _try_load_resumed(req: dict[str, Any]) -> dict[str, Any] | None:
    trace_path = TRACES_DIR / f"{req['case_id']}.json"
    if not trace_path.exists():
        return None
    try:
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        final_out = trace.get("final_output")
        if not isinstance(final_out, dict):
            return None
        perf_data = me.compute_case_performance(req)
        is_valid, _ = verifier.verify_case_output(final_out, req, perf_data)
        return final_out if is_valid else None
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HackerRank Orchestrate marketing agent.")
    parser.add_argument("--mode", choices=["sample", "test"], default="sample", help="Dataset split to run.")
    parser.add_argument("--cases", type=str, default="", help="Comma-separated case_ids to run.")
    parser.add_argument("--workers", type=int, default=4, help="Number of concurrent worker threads.")
    parser.add_argument("--resume", action="store_true", help="Reuse valid completed traces in traces/.")
    parser.add_argument("--output", type=str, default=str(OUTPUT_CSV_PATH), help="Output CSV path.")
    args = parser.parse_args()

    if args.cases:
        target_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
        requests = []
        for cid in target_ids:
            req = dl.get_request_by_id(cid)
            if req is None:
                raise ValueError(f"Unknown case_id: {cid}")
            requests.append(req)
    else:
        requests = dl.load_requests(sample=(args.mode == "sample"))

    results_by_id: dict[str, dict[str, Any]] = {}
    pending_requests: list[dict[str, Any]] = []

    if args.resume:
        for req in requests:
            resumed = _try_load_resumed(req)
            if resumed is not None:
                results_by_id[req["case_id"]] = _serialize_row(resumed)
            else:
                pending_requests.append(req)
    else:
        pending_requests = list(requests)

    if args.resume:
        print(f"Resume: reused {len(results_by_id)} valid traces, running {len(pending_requests)} cases.")

    tracker = UsageTracker()
    inspector = CreativeInspector(tracker=tracker)
    planner = MarketingPlanner(inspector=inspector, tracker=tracker)

    if pending_requests:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            future_map = {pool.submit(planner.plan_case, req): req["case_id"] for req in pending_requests}
            for fut in as_completed(future_map):
                cid = future_map[fut]
                results_by_id[cid] = _serialize_row(fut.result())

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(REQUIRED_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for req in requests:
            writer.writerow(results_by_id[req["case_id"]])

    usage_path = CODE_DIR / "evaluation" / "usage_report.md"
    tracker.write_usage_report(usage_path, num_requests=len(requests))
    snap = tracker.snapshot()
    print(
        f"Completed {len(requests)} cases -> {out_path}\n"
        f"Total calls: {snap['total_calls']}, Total tokens: {snap['total_tokens']:,}, "
        f"Est. cost: ${snap['estimated_total_cost_usd']:.4f}\n"
        f"Usage report written to {usage_path}"
    )


if __name__ == "__main__":
    main()
