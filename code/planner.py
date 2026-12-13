"""Tool-calling marketing budget planner with verifier self-correction and trace logging."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from google import genai
from google.genai import types

import data_loader as dl
import metrics_engine as me
import verifier
from config import (
    LLM_PROVIDER,
    MAX_AGENT_TOOL_STEPS,
    MAX_SELF_CORRECTION_TURNS,
    PRIMARY_LLM_MODEL,
    TRACES_DIR,
    generate_with_retry,
    get_openai_client,
    openai_chat_with_retry,
)
from creative_inspector import CreativeInspector
from usage_tracker import UsageTracker

SYSTEM_PROMPT = """You are a senior marketing agency budget & creative strategist.
For each client request, you MUST use your tools to retrieve evidence before making decisions:
1. Call `get_campaign_brief` to understand the campaign goal, qualifying outcome, and constraints.
2. Call `get_scopes_and_limits` to inspect eligible markets/audiences, scope spend caps, ad limits, and available ad_ids (including peer ads).
3. Call `query_performance_and_ab_tests` to get exact as_of-filtered primary/secondary metrics, report statuses (confirmed/pending/unavailable), secondary limit checks, and completed A/B comparisons. If the question mentions a specific reference delivery_id (e.g. delivery_1963), pass it to `delivery_id`.
4. Call `inspect_creative_asset` ONLY for the specific `ad_id`s (or peer `ad_id`s) directly relevant to the creative question, A/B comparison, or top candidate variants—do NOT inspect every ad in the campaign unnecessarily.

Strict Decision Rules:
- Honor `as_of`: never use reports or limits after `as_of`.
- Never fund an ineligible scope (`eligible != 1`), a closed scope (`max_spend_usd == 0`), a variant failing its secondary limit (`meets_limit == false`), or a variant whose secondary metric is `pending`.
- Respect all scope `max_spend_usd` and `ad_limits` (`max_spend_usd`, `remaining_capacity`).
- Maximize the client's objective using `ranked_eligible_placements` and `max_bookable_usd` from `query_performance_and_ab_tests`: fill the best eligible, confirmed, limit-compliant placement(s) up to their `max_bookable_usd` (respecting total `budget_usd` and scope caps). Do NOT confuse historical `spend_usd` with `max_bookable_usd`. Only leave budget in `unallocated_budget_usd` when no eligible, confirmed, limit-compliant capacity remains (or when a block-booking/minimum-outcome rule explicitly restricts spending).
- Address EVERY sub-question, calculation, or special rule in the client's `question` (such as maximum tolerated late/rejected count under a percentage limit, contrasting measured `0` vs. `null`/`pending` reporting states, sensitivity/stress-test math, or specific market-fill instructions) directly in `rationale` and `decision_metrics_json`.
- Proposed A/B test costs do NOT reduce `unallocated_budget_usd` (they belong in `comparisons_json`).
- `sum(allocation_usd) + unallocated_budget_usd` MUST equal `budget_usd`.

Output Format:
Return ONLY a valid JSON object (no markdown fences) with these exact 8 keys:
- `case_id`: string
- `allocations_json`: array of `{"ad_variant_id": "...", "scope": {"scope_id": "..."}, "allocation_usd": <number>}`
- `unallocated_budget_usd`: number
- `decision_metrics_json`: array of objects matching the computed metrics (include `ad_variant_id`, `scope: {"scope_id": "..."}`, `spend_usd`, `qualifying_outcomes`, `primary: {name, value, unit, status}`, `secondary: {name, value, unit, status, operator, limit, meets_limit}`)
- `creative_recommendations_json`: array of `{"ad_variant_id": "..." or null, "element": "...", "proposed_change": "...", "reference": "...", "reason": "..."}` (use `[]` if none needed)
- `comparisons_json`: array of analyzed and/or proposed comparisons (`status`: `"analyzed"` or `"proposed"`, `comparison_id`: recorded ID or `null` when `status == "proposed"`, `arms`: list of strings, `varied`: list of strings, `held_fixed`: list of strings, `finding` or `decision_rule`, plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline` when test pricing/deadlines are requested; `[]` if none)
- `evidence_refs_json`: non-empty array of `{"source_id": "...", "detail": "..."}` citing exact IDs (`case_*`, `scope_*`, `ad-limit_*`, `delivery_*`, `outcome-report_*`, `secondary-report_*`, `ab-test_*`, `video-segment_*`, `ad_*`)
- `rationale`: concise 1-3 sentence explanation of the plan.
"""


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    return json.loads(cleaned)


def _compact_trace_value(val: Any, max_chars: int = 12000) -> Any:
    s = json.dumps(val, ensure_ascii=False)
    if len(s) <= max_chars:
        return val
    return json.loads(s[:max_chars] + '"...[truncated]"') if False else {"_truncated_preview": s[:max_chars]}


class MarketingPlanner:
    """Runs the tool-calling agent with verifier feedback loop and trace saving."""

    def __init__(self, inspector: CreativeInspector, tracker: UsageTracker) -> None:
        self._inspector = inspector
        self._tracker = tracker
        if LLM_PROVIDER == "openai":
            self._oai_client = get_openai_client()
            self._client = None
        else:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            self._client = genai.Client(api_key=api_key)
            self._oai_client = None

    def _build_tools(self, request: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
        """Create bound tool functions for a specific request."""
        case_id = request["case_id"]
        as_of = request["as_of"]

        def get_campaign_brief(campaign_id: str) -> dict[str, Any]:
            """Retrieve the campaign brief markdown for a campaign_id."""
            return dl.get_campaign_brief(campaign_id)

        def get_scopes_and_limits(target_case_id: str = case_id, target_as_of: str = as_of) -> dict[str, Any]:
            """Retrieve scopes (eligibility, spend caps), ad_limits, and all campaign/peer ads."""
            res = dl.get_scopes_and_limits(target_case_id, target_as_of)
            res["ads"] = dl.get_ads_for_campaign(request["campaign_id"])
            return res

        def query_performance_and_ab_tests(
            target_case_id: str = case_id,
            target_as_of: str = as_of,
            delivery_id: str | None = None,
        ) -> dict[str, Any]:
            """Compute as_of-filtered primary/secondary metrics, statuses, limits, and A/B tests. Optionally inspect a specific delivery_id (e.g., peer benchmark)."""
            perf = me.compute_case_performance(request)
            if delivery_id:
                d = dl.get_delivery_by_id(delivery_id, target_as_of)
                out = dl.get_latest_outcome_reports([delivery_id], target_as_of)
                sec = dl.get_latest_secondary_reports([delivery_id], target_as_of)
                perf["extra_delivery"] = {
                    "delivery": d,
                    "outcome_reports": list(out.values()),
                    "secondary_reports": list(sec.values()),
                }
            return perf

        def inspect_creative_asset(ad_id: str) -> dict[str, Any]:
            """Inspect an ad's copy, CTA, and visual/video content (with cached VLM analysis and video segment timestamps)."""
            return self._inspector.inspect(ad_id, as_of=as_of)

        tool_fns = [get_campaign_brief, get_scopes_and_limits, query_performance_and_ab_tests, inspect_creative_asset]
        tool_map = {fn.__name__: fn for fn in tool_fns}
        return tool_fns, tool_map

    def plan_case(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute the agent + verifier loop for one request and save trace."""
        case_id = request["case_id"]
        perf_data = me.compute_case_performance(request)
        tool_fns, tool_map = self._build_tools(request)

        user_prompt = (
            f"Analyze marketing request `{case_id}` and produce the optimal budget & creative plan.\n"
            f"Request parameters:\n{json.dumps(request, indent=2, ensure_ascii=False)}"
        )
        if LLM_PROVIDER == "openai":
            return self._plan_case_openai(request, perf_data, tool_map, user_prompt, trace)

        contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=tool_fns,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.0,
        )

        trace: dict[str, Any] = {
            "case_id": case_id,
            "campaign_id": request["campaign_id"],
            "as_of": request["as_of"],
            "tool_calls": [],
            "verifier_attempts": [],
            "final_output": None,
        }

        parsed_output: dict[str, Any] | None = None
        retries_left = MAX_SELF_CORRECTION_TURNS

        for _ in range(MAX_AGENT_TOOL_STEPS + MAX_SELF_CORRECTION_TURNS * 2):
            resp = generate_with_retry(
                self._client,
                PRIMARY_LLM_MODEL,
                contents,
                config,
                tracker=self._tracker,
            )

            candidate = resp.candidates[0]
            contents.append(candidate.content)

            if resp.function_calls:
                fn_response_parts: list[types.Part] = []
                for fc in resp.function_calls:
                    fn_name = fc.name
                    fn_args = dict(fc.args) if fc.args else {}
                    fn = tool_map.get(fn_name)
                    if fn is None:
                        result = {"error": f"Unknown tool: {fn_name}"}
                    else:
                        try:
                            result = fn(**fn_args)
                        except Exception as exc:  # pragma: no cover
                            result = {"error": str(exc)}
                    trace["tool_calls"].append(
                        {"tool": fn_name, "args": fn_args, "output_preview": _compact_trace_value(result, 4000)}
                    )
                    fn_response_parts.append(types.Part.from_function_response(name=fn_name, response={"result": result}))
                contents.append(types.Content(role="user", parts=fn_response_parts))
                continue

            # Model produced final text response
            raw_text = resp.text or ""
            try:
                parsed_output = _extract_json(raw_text)
                is_valid, errors = verifier.verify_case_output(parsed_output, request, perf_data)
            except Exception as exc:
                is_valid = False
                errors = [f"Failed to parse valid JSON object: {exc}"]

            trace["verifier_attempts"].append({"is_valid": is_valid, "errors": errors})

            if is_valid:
                break

            if retries_left <= 0:
                break

            retries_left -= 1
            feedback = (
                "Your previous JSON output failed deterministic verification with these errors:\n"
                + "\n".join(f"- {e}" for e in errors)
                + "\nFix ALL listed errors and return ONLY the corrected valid JSON object."
            )
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=feedback)]))

        if parsed_output is None:
            parsed_output = {
                "case_id": case_id,
                "allocations_json": [],
                "unallocated_budget_usd": float(request["budget_usd"]),
                "decision_metrics_json": [],
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [{"source_id": case_id, "detail": "Fallback after generation failure"}],
                "rationale": "Unable to generate valid plan.",
            }

        trace["final_output"] = parsed_output
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        (TRACES_DIR / f"{case_id}.json").write_text(
            json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return parsed_output

    def _plan_case_openai(
        self,
        request: dict[str, Any],
        perf_data: dict[str, Any],
        tool_map: dict[str, Any],
        user_prompt: str,
        trace: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute the OpenAI-compatible tool-calling + verifier self-correction loop."""
        case_id = request["case_id"]
        oai_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_campaign_brief",
                    "description": "Retrieve the campaign brief markdown for a campaign_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"campaign_id": {"type": "string"}},
                        "required": ["campaign_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_scopes_and_limits",
                    "description": "Retrieve scopes (eligibility, spend caps), ad_limits, and all campaign/peer ads.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_performance_and_ab_tests",
                    "description": "Compute as_of-filtered primary/secondary metrics, statuses, limits, ranked_eligible_placements, and A/B tests. Optionally inspect a specific delivery_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"delivery_id": {"type": ["string", "null"]}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_creative_asset",
                    "description": "Inspect an ad's copy, CTA, and visual/video content (with cached VLM analysis and video segment timestamps).",
                    "parameters": {
                        "type": "object",
                        "properties": {"ad_id": {"type": "string"}},
                        "required": ["ad_id"],
                    },
                },
            },
        ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        parsed_output: dict[str, Any] | None = None
        retries_left = MAX_SELF_CORRECTION_TURNS

        for _ in range(MAX_AGENT_TOOL_STEPS + MAX_SELF_CORRECTION_TURNS * 2):
            resp = openai_chat_with_retry(
                self._oai_client,
                PRIMARY_LLM_MODEL,
                messages,
                tools=oai_tools,
                tracker=self._tracker,
            )
            msg = resp.choices[0].message
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)

            if msg.tool_calls:
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    try:
                        fn_args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        fn_args = {}
                    fn = tool_map.get(fn_name)
                    if fn is None:
                        result = {"error": f"Unknown tool: {fn_name}"}
                    else:
                        try:
                            result = fn(**fn_args)
                        except Exception as exc:
                            result = {"error": str(exc)}
                    trace["tool_calls"].append(
                        {"tool": fn_name, "args": fn_args, "output_preview": _compact_trace_value(result, 4000)}
                    )
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, ensure_ascii=False)}
                    )
                continue

            raw_text = msg.content or ""
            try:
                parsed_output = _extract_json(raw_text)
                is_valid, errors = verifier.verify_case_output(parsed_output, request, perf_data)
            except Exception as exc:
                is_valid = False
                errors = [f"Failed to parse valid JSON object: {exc}"]

            trace["verifier_attempts"].append({"is_valid": is_valid, "errors": errors})
            if is_valid or retries_left <= 0:
                break

            retries_left -= 1
            feedback = (
                "Your previous JSON output failed deterministic verification with these errors:\n"
                + "\n".join(f"- {e}" for e in errors)
                + "\nFix ALL listed errors and return ONLY the corrected valid JSON object."
            )
            messages.append({"role": "user", "content": feedback})

        if parsed_output is None:
            parsed_output = {
                "case_id": case_id,
                "allocations_json": [],
                "unallocated_budget_usd": float(request["budget_usd"]),
                "decision_metrics_json": [],
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [{"source_id": case_id, "detail": "Fallback after generation failure"}],
                "rationale": "Unable to generate valid plan.",
            }

        trace["final_output"] = parsed_output
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        (TRACES_DIR / f"{case_id}.json").write_text(
            json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return parsed_output
