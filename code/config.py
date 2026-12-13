"""Configuration, paths, model defaults, and pricing for the marketing agent."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional during offline math checks
    load_dotenv = None

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
TRACES_DIR = REPO_ROOT / "traces"
CACHE_DIR = CODE_DIR / "cache"
CREATIVE_CACHE_PATH = CACHE_DIR / "creative_cache.json"

if load_dotenv is not None:
    load_dotenv(REPO_ROOT / ".env")

# Input files
MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_MARKETING_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"
OUTPUT_CSV_PATH = REPO_ROOT / "output.csv"

# SQLite databases
DB_PATHS = {
    "ads": DATASET_DIR / "ads.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

# Provider & model configuration
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL") or None
LLM_PROVIDER = os.environ.get("LLM_PROVIDER") or ("openai" if OPENAI_API_KEY else "gemini")

_DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini") if LLM_PROVIDER == "openai" else "gemini-3.7-flash"
PRIMARY_LLM_MODEL = os.environ.get("PRIMARY_LLM_MODEL", _DEFAULT_MODEL)
VLM_MODEL = os.environ.get("VLM_MODEL", _DEFAULT_MODEL)
JUDGE_LLM_MODEL = os.environ.get("JUDGE_LLM_MODEL", _DEFAULT_MODEL)
FALLBACK_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash"]

# Estimated pricing per 1M tokens (USD) for usage reporting
MODEL_PRICING_PER_1M = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gemini-3.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.6-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.7-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.1-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
}

MAX_SELF_CORRECTION_TURNS = 3
MAX_AGENT_TOOL_STEPS = 10


def get_openai_client():
    """Return an OpenAI client configured from OPENAI_API_KEY and optional OPENAI_BASE_URL."""
    from openai import OpenAI

    kwargs = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    return OpenAI(**kwargs)


def openai_chat_with_retry(client, model: str, messages: list, tools=None, response_format=None, tracker=None):
    """Call OpenAI chat.completions.create with exponential backoff on rate/server errors."""
    import time

    kwargs = {"model": model, "messages": messages, "temperature": 0.0}
    if tools:
        kwargs["tools"] = tools
    if response_format:
        kwargs["response_format"] = response_format

    last_exc = None
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(**kwargs)
            if tracker and resp.usage:
                tracker.record(model, resp.usage.prompt_tokens or 0, resp.usage.completion_tokens or 0)
            return resp
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if any(code in msg for code in ("429", "500", "502", "503", "rate_limit", "overloaded", "timeout")):
                time.sleep(min(20.0, 1.5 * (2**attempt)))
                continue
            raise
    raise last_exc


def generate_with_retry(client, primary_model: str, contents, config, tracker=None):
    """Call client.models.generate_content with backoff and fallback models on 429/503."""
    import time

    models_to_try = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    last_exc = None
    for model in models_to_try:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=contents, config=config)
                if tracker and resp.usage_metadata:
                    tracker.record(
                        model,
                        resp.usage_metadata.prompt_token_count or 0,
                        resp.usage_metadata.candidates_token_count or 0,
                    )
                return resp
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if "503" in msg or "429" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg:
                    time.sleep(2.5 * (2**attempt))
                    continue
                raise
    raise last_exc
