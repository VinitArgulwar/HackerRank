"""Thread-safe token and cost tracker across agent and VLM calls."""

from __future__ import annotations

import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

from config import MODEL_PRICING_PER_1M


class UsageTracker:
    """Tracks model calls, input/output tokens, and estimated USD cost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        )

    def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        """Record a single LLM or VLM call's token usage."""
        with self._lock:
            entry = self._stats[model]
            entry["calls"] += 1
            entry["input_tokens"] += max(0, int(input_tokens or 0))
            entry["output_tokens"] += max(0, int(output_tokens or 0))

    @staticmethod
    def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
        pricing = MODEL_PRICING_PER_1M.get(model, {"input": 0.15, "output": 0.60})
        return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000.0

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of per-model and total usage."""
        with self._lock:
            per_model: dict[str, dict[str, Any]] = {}
            total_calls = 0
            total_in = 0
            total_out = 0
            total_cost = 0.0
            for model, s in sorted(self._stats.items()):
                cost = self._estimate_cost(model, s["input_tokens"], s["output_tokens"])
                per_model[model] = {
                    "calls": s["calls"],
                    "input_tokens": s["input_tokens"],
                    "output_tokens": s["output_tokens"],
                    "total_tokens": s["input_tokens"] + s["output_tokens"],
                    "estimated_cost_usd": cost,
                }
                total_calls += s["calls"]
                total_in += s["input_tokens"]
                total_out += s["output_tokens"]
                total_cost += cost
            return {
                "per_model": per_model,
                "total_calls": total_calls,
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "estimated_total_cost_usd": total_cost,
            }

    def write_usage_report(self, output_path: Path, num_requests: int) -> None:
        """Write a markdown usage and cost report matching problem_statement.md."""
        snap = self.snapshot()
        denom = max(1, num_requests)
        avg_tokens = snap["total_tokens"] / denom
        avg_cost = snap["estimated_total_cost_usd"] / denom

        lines = [
            "# Token Usage and Cost Analysis",
            "",
            f"- **Requests processed:** {num_requests}",
            f"- **Total model calls:** {snap['total_calls']}",
            f"- **Total input tokens:** {snap['total_input_tokens']:,}",
            f"- **Total output tokens:** {snap['total_output_tokens']:,}",
            f"- **Total tokens:** {snap['total_tokens']:,}",
            f"- **Average tokens per request:** {avg_tokens:,.1f}",
            f"- **Estimated total cost (USD):** ${snap['estimated_total_cost_usd']:.4f}",
            f"- **Estimated cost per request (USD):** ${avg_cost:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider / Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for model, m in snap["per_model"].items():
            provider = "Google Gemini" if "gemini" in model else "OpenAI"
            lines.append(
                f"| {provider} (`{model}`) | {m['calls']} | {m['input_tokens']:,} | "
                f"{m['output_tokens']:,} | {m['total_tokens']:,} | ${m['estimated_cost_usd']:.4f} |"
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
