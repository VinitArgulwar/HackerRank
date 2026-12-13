"""Deterministic SQLite and brief data loader with strict `as_of` cutoff filtering."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Any

from config import CAMPAIGN_BRIEFS_DIR, DB_PATHS, MARKETING_REQUESTS_CSV, SAMPLE_MARKETING_REQUESTS_CSV


def _connect(db_name: str) -> sqlite3.Connection:
    """Open a read-only SQLite connection with Row factory."""
    path = DB_PATHS[db_name]
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def load_requests(sample: bool = False) -> list[dict[str, Any]]:
    """Load marketing requests from sample_marketing_requests.csv or marketing_requests.csv."""
    path = SAMPLE_MARKETING_REQUESTS_CSV if sample else MARKETING_REQUESTS_CSV
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_request_by_id(case_id: str, sample: bool | None = None) -> dict[str, Any] | None:
    """Fetch a single request row by case_id."""
    sources = (
        [SAMPLE_MARKETING_REQUESTS_CSV]
        if sample is True
        else [MARKETING_REQUESTS_CSV]
        if sample is False
        else [SAMPLE_MARKETING_REQUESTS_CSV, MARKETING_REQUESTS_CSV]
    )
    for path in sources:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["case_id"] == case_id:
                    return row
    return None


def get_campaign_brief(campaign_id: str) -> dict[str, Any]:
    """Read the markdown brief matching `campaign_id`."""
    for md_path in sorted(CAMPAIGN_BRIEFS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        if f"`{campaign_id}`" in text:
            return {
                "campaign_id": campaign_id,
                "brief_file": md_path.name,
                "content": text,
            }
    return {"campaign_id": campaign_id, "brief_file": None, "content": ""}


def get_scopes_and_limits(case_id: str, as_of: str) -> dict[str, Any]:
    """Return case scopes and `as_of`-filtered ad limits for a case."""
    with _connect("case_scopes") as conn:
        scopes = _rows_to_dicts(
            conn.execute("SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()
        )

    scope_ids = [s["scope_id"] for s in scopes]
    ad_limits: list[dict[str, Any]] = []
    if scope_ids:
        placeholders = ",".join("?" for _ in scope_ids)
        with _connect("ad_limits") as conn:
            rows = _rows_to_dicts(
                conn.execute(
                    f"""
                    SELECT * FROM ad_limits
                    WHERE scope_id IN ({placeholders})
                      AND reported_on <= ?
                      AND effective_on <= ?
                    ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
                    """,
                    (*scope_ids, as_of, as_of),
                ).fetchall()
            )
        # Keep the most recent effective limit per (scope_id, ad_id)
        seen: set[tuple[str, str]] = set()
        for r in rows:
            key = (r["scope_id"], r["ad_id"])
            if key not in seen:
                seen.add(key)
                ad_limits.append(r)

    return {"case_id": case_id, "as_of": as_of, "scopes": scopes, "ad_limits": ad_limits}


def get_deliveries_for_scopes(scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
    """Return all deliveries for the given scope_ids on or before `as_of`."""
    if not scope_ids:
        return []
    placeholders = ",".join("?" for _ in scope_ids)
    with _connect("delivery_report") as conn:
        return _rows_to_dicts(
            conn.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({placeholders})
                  AND delivery_date <= ?
                ORDER BY delivery_date ASC, delivery_id ASC
                """,
                (*scope_ids, as_of),
            ).fetchall()
        )


def get_delivery_by_id(delivery_id: str, as_of: str) -> dict[str, Any] | None:
    """Fetch a single delivery record (e.g., peer benchmark extract) on or before `as_of`."""
    with _connect("delivery_report") as conn:
        row = conn.execute(
            "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
            (delivery_id, as_of),
        ).fetchone()
        return dict(row) if row else None


def get_latest_outcome_reports(delivery_ids: list[str], as_of: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Return the latest outcome_report per (delivery_id, stage) with reported_on <= as_of."""
    if not delivery_ids:
        return {}
    placeholders = ",".join("?" for _ in delivery_ids)
    with _connect("outcome_reports") as conn:
        rows = _rows_to_dicts(
            conn.execute(
                f"""
                SELECT * FROM outcome_reports
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY reported_on DESC, report_id DESC
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        )
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["delivery_id"], r["stage"])
        if key not in latest:
            latest[key] = r
    return latest


def get_latest_secondary_reports(delivery_ids: list[str], as_of: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Return the latest secondary_report per (delivery_id, metric) with reported_on <= as_of."""
    if not delivery_ids:
        return {}
    placeholders = ",".join("?" for _ in delivery_ids)
    with _connect("secondary_reports") as conn:
        rows = _rows_to_dicts(
            conn.execute(
                f"""
                SELECT * FROM secondary_reports
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY reported_on DESC, report_id DESC
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        )
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["delivery_id"], r["metric"])
        if key not in latest:
            latest[key] = r
    return latest


def get_ab_tests_for_deliveries(delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
    """Return all A/B test rows involving the given deliveries with reported_on <= as_of."""
    if not delivery_ids:
        return []
    placeholders = ",".join("?" for _ in delivery_ids)
    with _connect("ab_tests") as conn:
        comp_ids = [
            r[0]
            for r in conn.execute(
                f"""
                SELECT DISTINCT comparison_id FROM ab_tests
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        ]
        if not comp_ids:
            return []
        c_ph = ",".join("?" for _ in comp_ids)
        return _rows_to_dicts(
            conn.execute(
                f"""
                SELECT * FROM ab_tests
                WHERE comparison_id IN ({c_ph})
                  AND reported_on <= ?
                ORDER BY comparison_id ASC, arm_id ASC, delivery_id ASC
                """,
                (*comp_ids, as_of),
            ).fetchall()
        )


def get_ads_for_campaign(campaign_id: str) -> list[dict[str, Any]]:
    """Return all campaign and peer ads associated with campaign_id."""
    with _connect("ads") as conn:
        return _rows_to_dicts(
            conn.execute("SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id ASC", (campaign_id,)).fetchall()
        )


def get_ad_by_id(ad_id: str) -> dict[str, Any] | None:
    """Fetch a single ad record from ads.sqlite."""
    with _connect("ads") as conn:
        row = conn.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
        return dict(row) if row else None


def get_video_segments(delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
    """Return video segment engagement rows for the given deliveries with reported_on <= as_of."""
    if not delivery_ids:
        return []
    placeholders = ",".join("?" for _ in delivery_ids)
    with _connect("video_segment_metrics") as conn:
        return _rows_to_dicts(
            conn.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY delivery_id ASC, segment_start_ms ASC
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        )
