"""Disk-cached multimodal creative inspector keyed by ad_id and media hash/mtime."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

import cv2
from google import genai
from google.genai import types
from PIL import Image, ImageDraw

import data_loader as dl
from config import (
    CREATIVE_CACHE_PATH,
    DATASET_DIR,
    DB_PATHS,
    LLM_PROVIDER,
    VLM_MODEL,
    generate_with_retry,
    get_openai_client,
    openai_chat_with_retry,
)
from usage_tracker import UsageTracker


class CreativeInspector:
    """Inspects ad copy, images (.jpg), and videos (.mp4) with persistent disk caching."""

    def __init__(self, tracker: UsageTracker | None = None, cache_path: Path = CREATIVE_CACHE_PATH) -> None:
        self._lock = threading.Lock()
        self._cache_path = cache_path
        self._tracker = tracker
        self._cache: dict[str, dict[str, Any]] = self._load_cache()
        self._client: genai.Client | None = None
        self._oai_client = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _get_openai_client(self):
        if self._oai_client is None:
            self._oai_client = get_openai_client()
        return self._oai_client

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self._cache_path.exists():
            try:
                return json.loads(self._cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._cache_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self._cache_path)

    @staticmethod
    def _file_signature(path: Path) -> str:
        stat = path.stat()
        h = hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]
        return h

    @staticmethod
    def _format_ts(ms: int) -> str:
        sec = max(0, int(round(ms / 1000.0)))
        return f"{sec // 60:02d}:{sec % 60:02d}"

    def _get_video_segments_for_ad(self, ad_id: str, as_of: str | None = None) -> list[dict[str, Any]]:
        with sqlite3.connect(f"file:{DB_PATHS['delivery_report']}?mode=ro", uri=True) as d_conn:
            d_conn.row_factory = sqlite3.Row
            deliv_ids = [
                r["delivery_id"]
                for r in d_conn.execute("SELECT delivery_id FROM delivery_report WHERE ad_id = ?", (ad_id,)).fetchall()
            ]
        if not deliv_ids:
            return []
        placeholders = ",".join("?" for _ in deliv_ids)
        query = f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders})"
        params: list[Any] = list(deliv_ids)
        if as_of:
            query += " AND reported_on <= ?"
            params.append(as_of)
        query += " ORDER BY delivery_id ASC, segment_start_ms ASC"
        with sqlite3.connect(f"file:{DB_PATHS['video_segment_metrics']}?mode=ro", uri=True) as v_conn:
            v_conn.row_factory = sqlite3.Row
            return [dict(r) for r in v_conn.execute(query, params).fetchall()]

    def _extract_video_frames(self, video_path: Path, segments: list[dict[str, Any]]) -> tuple[float, list[tuple[str, bytes]]]:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration_ms = int((frame_count / fps) * 1000) if fps > 0 else 0

        target_ms: set[int] = {0}
        for seg in segments:
            s_ms = int(seg["segment_start_ms"])
            e_ms = int(seg["segment_end_ms"])
            target_ms.add(s_ms)
            target_ms.add((s_ms + e_ms) // 2)
            target_ms.add(max(0, e_ms - 200))

        # Add uniform fallback points if few segments exist
        if len(target_ms) < 5 and duration_ms > 0:
            for frac in (0.2, 0.4, 0.6, 0.8, 0.95):
                target_ms.add(int(duration_ms * frac))

        sorted_ms = sorted(ms for ms in target_ms if duration_ms == 0 or ms <= duration_ms)[:10]
        frames: list[tuple[str, bytes]] = []
        for ms in sorted_ms:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            img.thumbnail((768, 768))
            ts_label = self._format_ts(ms)
            draw = ImageDraw.Draw(img)
            draw.rectangle([(4, 4), (92, 30)], fill=(0, 0, 0))
            draw.text((10, 8), ts_label, fill=(255, 255, 0))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            frames.append((ts_label, buf.getvalue()))
        cap.release()
        return round(duration_ms / 1000.0, 2), frames

    def _call_vlm_image(self, ad: dict[str, Any], img_bytes: bytes) -> dict[str, Any]:
        prompt = (
            f"Inspect this marketing ad image for ad_id={ad['ad_id']} (brand={ad['brand']}).\n"
            f"Ad copy: {ad.get('ad_copy')}\nCTA: {ad.get('cta')}\n"
            "Return ONLY a JSON object with keys: "
            "visual_summary (string), ocr_text (list of strings), "
            "offer_or_price_callouts (list of strings), cta_visibility (string), "
            "key_elements (list of strings of specific objects, people, products, or UI shown)."
        )
        if LLM_PROVIDER == "openai":
            b64 = base64.b64encode(img_bytes).decode("ascii")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            resp = openai_chat_with_retry(
                self._get_openai_client(),
                VLM_MODEL,
                messages,
                response_format={"type": "json_object"},
                tracker=self._tracker,
            )
            return json.loads(resp.choices[0].message.content)

        resp = generate_with_retry(
            self._get_client(),
            VLM_MODEL,
            [types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"), prompt],
            types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
            tracker=self._tracker,
        )
        return json.loads(resp.text)

    def _call_vlm_video(
        self,
        ad: dict[str, Any],
        duration_sec: float,
        frames: list[tuple[str, bytes]],
        segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ts_list = [ts for ts, _ in frames]
        seg_summary = [
            {
                "segment_report_id": s["segment_report_id"],
                "window": f"{self._format_ts(s['segment_start_ms'])}-{self._format_ts(s['segment_end_ms'])}",
                "playbacks_start": s["playbacks_at_start"],
                "playbacks_end": s["playbacks_at_end"],
                "cta_clicks": s["cta_clicks"],
            }
            for s in segments[:12]
        ]
        prompt = (
            f"Inspect these timestamp-stamped frames (timestamps: {ts_list}) from marketing video "
            f"ad_id={ad['ad_id']} (brand={ad['brand']}, duration={duration_sec}s).\n"
            f"Ad copy: {ad.get('ad_copy')}\nCTA: {ad.get('cta')}\n"
            f"Segment metrics: {json.dumps(seg_summary)}\n"
            "Return ONLY a JSON object with keys: "
            "opening_hook (string), cta_appearance (string with timestamp), "
            "timestamped_scenes (list of {timestamp, visual_description, on_screen_text}), "
            "key_elements (list of strings)."
        )
        if LLM_PROVIDER == "openai":
            user_content: list[dict[str, Any]] = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(b).decode('ascii')}"},
                }
                for _, b in frames
            ]
            user_content.append({"type": "text", "text": prompt})
            resp = openai_chat_with_retry(
                self._get_openai_client(),
                VLM_MODEL,
                [{"role": "user", "content": user_content}],
                response_format={"type": "json_object"},
                tracker=self._tracker,
            )
            return json.loads(resp.choices[0].message.content)

        contents: list[Any] = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for _, b in frames]
        contents.append(prompt)
        if LLM_PROVIDER == "openai":
            b64 = base64.b64encode(img_bytes).decode("ascii")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            resp = openai_chat_with_retry(
                self._get_openai_client(),
                VLM_MODEL,
                messages,
                response_format={"type": "json_object"},
                tracker=self._tracker,
            )
            return json.loads(resp.choices[0].message.content)

        resp = generate_with_retry(
            self._get_client(),
            VLM_MODEL,
            contents,
            types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
            tracker=self._tracker,
        )
        return json.loads(resp.text)

    def inspect(self, ad_id: str, as_of: str | None = None) -> dict[str, Any]:
        """Return cached or freshly inspected creative details for `ad_id`."""
        ad = dl.get_ad_by_id(ad_id)
        if not ad:
            return {"ad_id": ad_id, "status": "ad_not_found"}

        base = {
            "ad_id": ad_id,
            "campaign_id": ad["campaign_id"],
            "brand": ad["brand"],
            "ad_source": ad["ad_source"],
            "ad_copy": ad["ad_copy"],
            "cta": ad["cta"],
            "media_path": ad["media_path"],
        }

        rel_path = ad.get("media_path")
        if not rel_path:
            return {**base, "status": "text_only"}

        full_path = DATASET_DIR / rel_path
        if not full_path.exists():
            return {**base, "status": "media_missing"}

        sig = self._file_signature(full_path)
        with self._lock:
            cached = self._cache.get(ad_id)
            if cached and cached.get("file_sig") == sig:
                result = dict(cached)
                if as_of and full_path.suffix.lower() == ".mp4":
                    result["video_segments"] = self._get_video_segments_for_ad(ad_id, as_of)
                return result

        ext = full_path.suffix.lower()
        if ext in (".jpg", ".jpeg", ".png"):
            vlm_out = self._call_vlm_image(ad, full_path.read_bytes())
            entry = {**base, "status": "inspected_image", "file_sig": sig, "analysis": vlm_out}
        elif ext == ".mp4":
            segments = self._get_video_segments_for_ad(ad_id, as_of=None)
            duration_sec, frames = self._extract_video_frames(full_path, segments)
            vlm_out = self._call_vlm_video(ad, duration_sec, frames, segments)
            entry = {
                **base,
                "status": "inspected_video",
                "file_sig": sig,
                "duration_sec": duration_sec,
                "timestamps_inspected": [ts for ts, _ in frames],
                "analysis": vlm_out,
            }
        else:
            entry = {**base, "status": "unsupported_media", "file_sig": sig}

        with self._lock:
            self._cache[ad_id] = entry
            self._save_cache()

        result = dict(entry)
        if as_of and ext == ".mp4":
            result["video_segments"] = self._get_video_segments_for_ad(ad_id, as_of)
        return result
