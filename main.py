"""MiniMovie Hub Episode Generator (gemini-3.5-flash-lite + 503/404 fallback + 10m long-form + FFmpeg)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import edge_tts
import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageOps

import uploader

ROOT_DIR = uploader.ROOT_DIR
MODEL_NAME = "gemini-3.5-flash-lite"
GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
MVT_TZ = timezone(timedelta(hours=5))

_ACTIVE_MODEL: str | None = None
_GEMINI_TTS_UNAVAILABLE: bool = False

VOICE_MAP_BY_LANGUAGE: dict[str, dict[str, str]] = {
    "English": {
        "Male Deep": "en-US-ChristopherNeural",
        "Male Young": "en-US-AndrewNeural",
        "Female Warm": "en-US-AvaNeural",
        "Female Dramatic": "en-US-EmmaNeural",
        "Narrator": "en-GB-RyanNeural",
    },
    "Dhivehi": {
        "Male Deep": "dv-MV-ReehanNeural",
        "Male Young": "dv-MV-ReehanNeural",
        "Female Warm": "dv-MV-FathimathNeural",
        "Female Dramatic": "dv-MV-FathimathNeural",
        "Narrator": "dv-MV-ReehanNeural",
    },
    "Hindi": {
        "Male Deep": "hi-IN-MadhurNeural",
        "Male Young": "hi-IN-MadhurNeural",
        "Female Warm": "hi-IN-SwaraNeural",
        "Female Dramatic": "hi-IN-SwaraNeural",
        "Narrator": "hi-IN-MadhurNeural",
    },
    "Arabic": {
        "Male Deep": "ar-SA-HamedNeural",
        "Male Young": "ar-SA-HamedNeural",
        "Female Warm": "ar-SA-ZariyahNeural",
        "Female Dramatic": "ar-SA-ZariyahNeural",
        "Narrator": "ar-SA-HamedNeural",
    },
    "Spanish": {
        "Male Deep": "es-ES-AlvaroNeural",
        "Male Young": "es-MX-JorgeNeural",
        "Female Warm": "es-ES-ElviraNeural",
        "Female Dramatic": "es-MX-DaliaNeural",
        "Narrator": "es-ES-AlvaroNeural",
    },
    "French": {
        "Male Deep": "fr-FR-HenriNeural",
        "Male Young": "fr-FR-RemyMultilingualNeural",
        "Female Warm": "fr-FR-DeniseNeural",
        "Female Dramatic": "fr-FR-VivienneMultilingualNeural",
        "Narrator": "fr-FR-HenriNeural",
    },
    "Japanese": {
        "Male Deep": "ja-JP-KeitaNeural",
        "Male Young": "ja-JP-KeitaNeural",
        "Female Warm": "ja-JP-NanamiNeural",
        "Female Dramatic": "ja-JP-NanamiNeural",
        "Narrator": "ja-JP-KeitaNeural",
    },
}

DEFAULT_VOICE_STYLE = "Narrator"

GEMINI_VOICE_MAP: dict[str, str] = {
    "Male Deep": "Charon",
    "Male Young": "Puck",
    "Female Warm": "Aoede",
    "Female Dramatic": "Kore",
    "Narrator": "Aoede",
}


def detect_effective_language(configured_language: str, text: str) -> str:
    """Auto-detect Dhivehi Thaana characters (\u0780-\u07B1) even if story language was left on English."""
    if re.search(r"[\u0780-\u07B1]", str(text or "")):
        return "Dhivehi"
    return str(configured_language or "English").strip() or "English"


def resolve_voice(language: str, voice_style: str) -> str:
    """Resolve an Edge-TTS neural voice for the requested story language and voice_style."""
    lang_key = next(
        (k for k in VOICE_MAP_BY_LANGUAGE if k.lower() == str(language or "English").strip().lower()),
        "English",
    )
    lang_map = VOICE_MAP_BY_LANGUAGE[lang_key]
    return lang_map.get(voice_style, lang_map[DEFAULT_VOICE_STYLE])


def resolve_dimensions(aspect_ratio: str) -> tuple[int, int, int, int]:
    """Return (width, height, zoom_w, zoom_h) for 16:9 widescreen or 9:16 vertical."""
    if str(aspect_ratio or "").strip() == "16:9":
        return 1920, 1080, 2304, 1296
    return 1080, 1920, 1296, 2304


def get_gemini_client() -> genai.Client:
    """Initialize Google GenAI client from GEMINI_API_KEY."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")
    return genai.Client(api_key=api_key)


def _is_unavailable_or_404(exc: Exception) -> tuple[bool, bool]:
    """Return (is_404, is_503_or_transient) from a Gemini SDK exception."""
    msg = str(exc).upper()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    is_404 = code == 404 or "404" in msg or "NOT_FOUND" in msg
    is_503 = code in (429, 500, 502, 503, 504) or any(
        tok in msg for tok in ("503", "UNAVAILABLE", "OVERLOADED", "RESOURCE_EXHAUSTED", "429", "TIMEOUT")
    )
    return is_404, is_503


def discover_fallback_gemini_models(client: genai.Client, exclude_models: set[str] | None = None) -> list[str]:
    """Dynamically list available Gemini flash/pro models supporting generateContent."""
    excluded = {m.removeprefix("models/") for m in (exclude_models or set())}
    bad_keywords = ("embedding", "imagen", "veo", "tts", "audio", "live", "aqa", "robotics", "computer-use")
    candidates: list[str] = []

    try:
        for model in client.models.list():
            raw_name = str(getattr(model, "name", "") or "").strip()
            name = raw_name.removeprefix("models/")
            if not name or name in excluded:
                continue

            lower = name.lower()
            if "gemini" not in lower:
                continue
            if not ("flash" in lower or "pro" in lower):
                continue
            if any(bad in lower for bad in bad_keywords):
                continue

            actions = getattr(model, "supported_actions", None) or getattr(model, "supported_generation_methods", None) or []
            if actions and not any("generatecontent" in str(a).lower() for a in actions):
                continue

            candidates.append(name)
    except Exception as exc:  # noqa: BLE001
        print(f"[gemini] Warning: client.models.list() failed ({exc}); using static fallback list.")
        candidates = [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
            "gemini-2.5-pro",
        ]

    def _priority(name: str) -> tuple[int, str]:
        lo = name.lower()
        if "flash-lite" in lo:
            tier = 0
        elif "flash" in lo:
            tier = 1
        else:
            tier = 2
        return (tier, lo)

    unique = sorted(dict.fromkeys(candidates), key=_priority)
    return [m for m in unique if m not in excluded]


def generate_content_with_fallback(
    client: genai.Client,
    contents: Any,
    config: types.GenerateContentConfig | None = None,
) -> Any:
    """Call generate_content on primary model with 10s/20s/30s retries, then live model fallback."""
    global _ACTIVE_MODEL

    if config is None:
        config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.7)
    elif not getattr(config, "response_mime_type", None):
        config.response_mime_type = "application/json"

    primary = _ACTIVE_MODEL or MODEL_NAME
    retry_waits = [10, 20, 30]
    last_err: Exception | None = None

    for attempt_idx in range(len(retry_waits) + 1):
        try:
            if attempt_idx > 0:
                print(f"[gemini] Retry {attempt_idx}/3 on {primary}...")
            resp = client.models.generate_content(model=primary, contents=contents, config=config)
            _ACTIVE_MODEL = primary
            print(f"[gemini] Succeeded using model: {primary}")
            return resp
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            is_404, is_503 = _is_unavailable_or_404(exc)
            print(f"[gemini] Model {primary} error: {exc}")
            if is_404:
                break
            if attempt_idx < len(retry_waits) and is_503:
                wait_sec = retry_waits[attempt_idx]
                print(f"[gemini] Waiting {wait_sec}s before retrying {primary}...")
                time.sleep(wait_sec)
            elif attempt_idx < len(retry_waits):
                wait_sec = retry_waits[attempt_idx]
                time.sleep(wait_sec)
            else:
                break

    print(f"[gemini] Discovering live fallback models via client.models.list() (excluding {primary})...")
    fallbacks = discover_fallback_gemini_models(client, exclude_models={primary})
    print(f"[gemini] Fallback candidates: {fallbacks}")

    for fb_model in fallbacks:
        for fb_attempt in range(1, 3):
            try:
                print(f"[gemini] Trying fallback model {fb_model} (attempt {fb_attempt}/2)...")
                resp = client.models.generate_content(model=fb_model, contents=contents, config=config)
                _ACTIVE_MODEL = fb_model
                print(f"[gemini] Succeeded using model: {fb_model}")
                return resp
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                is_404, is_503 = _is_unavailable_or_404(exc)
                print(f"[gemini] Fallback {fb_model} failed: {exc}")
                if is_404 or not is_503:
                    break
                if fb_attempt == 1:
                    time.sleep(10)

    raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")


def _clean_json_candidates(raw_text: str) -> list[str]:
    """Strip markdown code fences, BOM, and trailing commas to produce clean JSON candidates."""
    cleaned = (raw_text or "").lstrip("\ufeff").strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    no_trailing_commas = re.sub(r",(\s*[}\]])", r"\1", cleaned)
    candidates = [no_trailing_commas]

    first_brace = no_trailing_commas.find("{")
    last_brace = no_trailing_commas.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(re.sub(r",(\s*[}\]])", r"\1", no_trailing_commas[first_brace : last_brace + 1]))

    first_bracket = no_trailing_commas.find("[")
    last_bracket = no_trailing_commas.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        candidates.append(re.sub(r",(\s*[}\]])", r"\1", no_trailing_commas[first_bracket : last_bracket + 1]))

    return list(dict.fromkeys(c for c in candidates if c))


def _try_loads_candidates(candidates: list[str]) -> Any:
    last_err: json.JSONDecodeError | None = None
    for cand in candidates:
        for strict in (True, False):
            try:
                return json.loads(cand, strict=strict)
            except json.JSONDecodeError as exc:
                last_err = exc
    if last_err is not None:
        raise last_err
    raise json.JSONDecodeError("Empty JSON response", "", 0)


def parse_json_safely(text: str, client: genai.Client | None = None) -> Any:
    """Strip fences & trailing commas; repair broken JSON via Gemini if json.loads() still fails."""
    candidates = _clean_json_candidates(text)
    try:
        return _try_loads_candidates(candidates)
    except json.JSONDecodeError as parse_err:
        if client is None or not (text or "").strip():
            raise parse_err

        print(f"[gemini] JSONDecodeError ({parse_err}). Asking Gemini to repair malformed JSON...")
        repair_prompt = (
            "The following JSON output is malformed and failed json.loads(). "
            "Fix all syntax errors (unescaped quotes, trailing commas, missing brackets/braces, or truncated tail) "
            "while preserving all content. Return ONLY valid, strict JSON:\n\n"
            f"{text[:30000]}"
        )
        repair_resp = generate_content_with_fallback(
            client,
            repair_prompt,
            types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
        )
        repaired_candidates = _clean_json_candidates(getattr(repair_resp, "text", "") or "")
        return _try_loads_candidates(repaired_candidates)


def generate_json_with_fallback(
    client: genai.Client,
    contents: Any,
    config: types.GenerateContentConfig | None = None,
    label: str = "Gemini JSON",
) -> Any:
    """Generate JSON from Gemini and parse safely, retrying the prompt/chapter call once on JSONDecodeError."""
    base_cfg = config or types.GenerateContentConfig(response_mime_type="application/json", temperature=0.7)
    base_cfg.response_mime_type = "application/json"

    for attempt in range(1, 3):
        resp = generate_content_with_fallback(client, contents, base_cfg)
        raw_text = getattr(resp, "text", "") or ""
        try:
            return parse_json_safely(raw_text, client=client)
        except json.JSONDecodeError as exc:
            print(f"[gemini] {label} parse failed on attempt {attempt}/2: {exc}")
            if attempt == 2:
                raise
            print(f"[gemini] Retrying {label} once due to JSONDecodeError...")
            base_cfg = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.4)


def _story_is_pending(story: dict[str, Any], pending_video: dict[str, Any]) -> bool:
    if story.get("status") == "pending_approval":
        return True
    if not isinstance(pending_video, dict) or not pending_video:
        return False
    if pending_video.get("story_id") and pending_video.get("story_id") == story.get("id"):
        return True
    if not pending_video.get("story_id") and pending_video.get("series_title") == story.get("title"):
        return True
    return False


def _parse_mvt_datetime(raw: str) -> datetime | None:
    text = str(raw or "").strip()[:16]
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def normalize_story_parts(story: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize story['parts'] with zero part-count cap, migrating legacy single/multi-part schemas cleanly."""
    story_title = str(story.get("title") or "Untitled Story").strip()
    legacy_plot = str(story.get("story") or story.get("plot") or "").strip()
    legacy_sched = str(story.get("scheduled_datetime_mvt") or "").strip()
    legacy_eps = story.get("planned_episodes") if isinstance(story.get("planned_episodes"), list) else []
    legacy_ep_map = {
        int(ep.get("part_number")): ep
        for ep in legacy_eps
        if isinstance(ep, dict) and ep.get("part_number") is not None
    }
    legacy_scenes = story.get("scenes") if isinstance(story.get("scenes"), list) else []

    raw_parts = story.get("parts")
    parts: list[dict[str, Any]] = []

    if isinstance(raw_parts, list) and len(raw_parts) > 0:
        for idx, raw_p in enumerate(raw_parts, start=1):
            if not isinstance(raw_p, dict):
                continue
            p_num = int(raw_p.get("part_number") or idx)
            p_ep = raw_p.get("planned_episode") if isinstance(raw_p.get("planned_episode"), dict) else legacy_ep_map.get(p_num)
            p_posted = bool(raw_p.get("posted", False) or (p_ep and p_ep.get("posted", False)))
            p_scenes = raw_p.get("scenes") if isinstance(raw_p.get("scenes"), list) else []
            if not p_scenes and p_num == 1 and legacy_scenes:
                p_scenes = [dict(sc) for sc in legacy_scenes if isinstance(sc, dict)]
            default_title = story_title if (len(raw_parts) == 1 and p_num == 1) else f"{story_title} - Part {p_num}"
            parts.append(
                {
                    "part_number": p_num,
                    "part_title": str(raw_p.get("part_title") or f"Part {p_num}").strip(),
                    "story": str(raw_p.get("story") or (legacy_plot if p_num == 1 else "")).strip(),
                    "scheduled_datetime_mvt": str(raw_p.get("scheduled_datetime_mvt") or legacy_sched).strip(),
                    "posted": p_posted,
                    "scenes": p_scenes,
                    "planned_episode": p_ep if isinstance(p_ep, dict) else None,
                    "summary": str(raw_p.get("summary") or "").strip(),
                    "_default_ep_title": default_title,
                }
            )
    else:
        total_parts = max(1, int(story.get("total_parts") or len(legacy_ep_map) or 1))
        completed_parts = int(story.get("completed_parts") or 0)
        for p_num in range(1, total_parts + 1):
            p_ep = legacy_ep_map.get(p_num)
            p_posted = bool((p_ep and p_ep.get("posted", False)) or (p_num <= completed_parts))
            p_scenes = [dict(sc) for sc in legacy_scenes if isinstance(sc, dict)] if p_num == 1 else []
            parts.append(
                {
                    "part_number": p_num,
                    "part_title": str((p_ep or {}).get("episode_title") or (story_title if total_parts == 1 else f"Part {p_num}")).strip(),
                    "story": legacy_plot if p_num == 1 else "",
                    "scheduled_datetime_mvt": legacy_sched if p_num == 1 else "",
                    "posted": p_posted,
                    "scenes": p_scenes,
                    "planned_episode": p_ep if isinstance(p_ep, dict) else None,
                    "summary": str((p_ep or {}).get("description") or "").strip(),
                }
            )

    parts.sort(key=lambda item: int(item.get("part_number") or 1))
    for item in parts:
        item.pop("_default_ep_title", None)

    story["parts"] = parts
    story["total_parts"] = len(parts)
    story["completed_parts"] = sum(1 for item in parts if item.get("posted") is True)
    return parts


def _next_unposted_part(story: dict[str, Any]) -> dict[str, Any] | None:
    parts = normalize_story_parts(story)
    return next((p for p in parts if not p.get("posted", False)), None)


def select_target_story(
    stories: list[dict[str, Any]],
    pending_video: dict[str, Any],
    target_story_id: str,
) -> dict[str, Any] | None:
    """Select either the explicit TARGET_STORY_ID story or the first scheduled story due in MVT."""
    if target_story_id:
        story = next((s for s in stories if isinstance(s, dict) and s.get("id") == target_story_id), None)
        if not story:
            raise RuntimeError(f"Requested story_id '{target_story_id}' was not found in stories.json.")
        parts = normalize_story_parts(story)
        next_part = _next_unposted_part(story)
        total_parts = len(parts)
        completed_parts = int(story.get("completed_parts") or 0)
        if story.get("status") == "completed" or next_part is None:
            raise RuntimeError(
                f"Story '{story.get('title')}' ({target_story_id}) has no unposted parts left ({completed_parts}/{total_parts}). Click '+ Add Next Part' in the dashboard first."
            )
        print(
            f"[select] Manual trigger for story '{story.get('title')}' ({target_story_id}), "
            f"Part {next_part.get('part_number')}/{total_parts}."
        )
        return story

    now_mvt = datetime.now(MVT_TZ).replace(tzinfo=None)
    print(f"[select] Hourly MVT check at {now_mvt.strftime('%Y-%m-%d %H:%M')} MVT...")

    for story in stories:
        if not isinstance(story, dict):
            continue
        normalize_story_parts(story)
        next_part = _next_unposted_part(story)
        if story.get("status") == "completed" or next_part is None:
            continue
        if _story_is_pending(story, pending_video):
            print(f"[select] Skipping '{story.get('title')}' (pending approval).")
            continue

        sched_str = str(next_part.get("scheduled_datetime_mvt") or story.get("scheduled_datetime_mvt") or "").strip()
        sched_dt = _parse_mvt_datetime(sched_str)
        if sched_dt is None:
            continue
        if sched_dt <= now_mvt:
            print(
                f"[select] Story '{story.get('title')}' Part {next_part.get('part_number')} is due "
                f"(scheduled {sched_dt.strftime('%Y-%m-%d %H:%M')} MVT)."
            )
            return story

    print("[select] No scheduled story is currently due.")
    return None


def _build_character_context(characters: list[Any]) -> tuple[list[Any], str]:
    """Load character reference photos via Pillow and return (contents_prefix, formatted_char_block)."""
    contents: list[Any] = []
    char_lines: list[str] = []
    english_voices = VOICE_MAP_BY_LANGUAGE["English"]

    for idx, char in enumerate(characters, start=1):
        if not isinstance(char, dict):
            continue
        name = str(char.get("name") or f"Character {idx}").strip()
        info = str(char.get("info") or "").strip()
        voice = str(char.get("voice_style") or DEFAULT_VOICE_STYLE).strip()
        if voice not in english_voices:
            voice = DEFAULT_VOICE_STYLE
        img_rel = str(char.get("image_path") or "").strip().replace("\\", "/").lstrip("/")

        has_ref = False
        if img_rel:
            img_disk = ROOT_DIR / img_rel
            if img_disk.is_file():
                try:
                    pil_img = Image.open(img_disk).convert("RGB")
                    contents.append(f"Reference photo for character '{name}':")
                    contents.append(pil_img)
                    has_ref = True
                except Exception as exc:  # noqa: BLE001
                    print(f"[planner] Warning: could not open reference image {img_rel}: {exc}")

        char_lines.append(
            f"- {name} | Voice: {voice} | Reference Photo Attached: {has_ref} | Notes: {info or 'No extra notes'}"
        )

    char_block = (
        "\n".join(char_lines)
        if char_lines
        else "- No predefined characters; derive consistent characters directly from the story."
    )
    return contents, char_block


def _normalize_scene_list(
    raw_scenes: list[Any],
    framing_label: str,
    title: str,
) -> list[dict[str, str]]:
    english_voices = VOICE_MAP_BY_LANGUAGE["English"]
    clean_scenes: list[dict[str, str]] = []
    for s_idx, scene in enumerate(raw_scenes, start=1):
        if not isinstance(scene, dict):
            continue
        narration = str(scene.get("narration") or "").strip()
        image_prompt = str(scene.get("image_prompt") or "").strip()
        voice_style = str(scene.get("voice_style") or DEFAULT_VOICE_STYLE).strip()
        if voice_style not in english_voices:
            voice_style = DEFAULT_VOICE_STYLE
        if not narration:
            narration = f"Scene {s_idx}"
        if not image_prompt:
            image_prompt = f"{framing_label}, dramatic lighting, photorealistic, {title}"
        clean_scenes.append(
            {
                "narration": narration,
                "voice_style": voice_style,
                "image_prompt": image_prompt,
            }
        )
    return clean_scenes


def target_scene_count(duration_minutes: float) -> int:
    """Calculate target scene count from duration_minutes (1.5->10, 2->12, else d*5)."""
    d = float(duration_minutes or 10)
    if abs(d - 1.5) < 0.05:
        return 10
    if abs(d - 2.0) < 0.05:
        return 12
    return max(6, int(round(d * 5)))


def build_continuity_context(story: dict[str, Any], target_part_number: int) -> str:
    """Build character_bible + previous parts recap context so Part 2..N+ continue seamlessly."""
    blocks: list[str] = []

    bible = story.get("character_bible")
    if isinstance(bible, dict) and bible:
        blocks.append(
            "LOCKED CHARACTER BIBLE FROM EARLIER PARTS (MUST reuse exact visual identity/face/age/hair/outfits for returning characters):\n"
            + json.dumps(bible, indent=2, ensure_ascii=False)
        )

    parts = normalize_story_parts(story)
    prior_recaps: list[str] = []
    for p in parts:
        p_num = int(p.get("part_number") or 1)
        if p_num >= target_part_number:
            continue
        p_title = str(p.get("part_title") or f"Part {p_num}").strip()
        p_summary = str(p.get("summary") or "").strip()
        if not p_summary:
            p_ep = p.get("planned_episode") if isinstance(p.get("planned_episode"), dict) else {}
            ep_desc = str(p_ep.get("description") or "").strip()
            ep_scenes = p_ep.get("scenes") if isinstance(p_ep.get("scenes"), list) else p.get("scenes") or []
            narration_snippets = [
                str(sc.get("narration") or "").strip()
                for sc in ep_scenes[:3]
                if isinstance(sc, dict) and str(sc.get("narration") or "").strip()
            ]
            tail_snippets = [
                str(sc.get("narration") or "").strip()
                for sc in ep_scenes[-2:]
                if isinstance(sc, dict) and str(sc.get("narration") or "").strip()
            ]
            combined = " ... ".join(narration_snippets + tail_snippets)
            p_summary = p.get("story") or ep_desc or combined or "Completed earlier chapter."
        prior_recaps.append(f"- Part {p_num} ({p_title}): {str(p_summary)[:600]}")

    if prior_recaps:
        blocks.append(
            "PREVIOUS PARTS STORY CONTINUITY (continue plot, tone, relationships, and cliffhangers seamlessly from here):\n"
            + "\n".join(prior_recaps)
        )

    return "\n\n".join(blocks).strip()


def _merge_character_bible(existing: Any, incoming: Any) -> dict[str, str]:
    merged: dict[str, str] = {}
    if isinstance(existing, dict):
        for k, v in existing.items():
            if str(k).strip() and str(v).strip():
                merged[str(k).strip()] = str(v).strip()
    if isinstance(incoming, dict):
        for k, v in incoming.items():
            k_str = str(k).strip()
            v_str = str(v).strip()
            if k_str and v_str and k_str not in merged:
                merged[k_str] = v_str
    return merged


def _plan_short_form_part(
    client: genai.Client,
    story: dict[str, Any],
    part: dict[str, Any],
    total_parts: int,
    duration_minutes: float,
) -> tuple[dict[str, str], dict[str, Any], str]:
    """Plan one short-form (< 5 min) part using locked characters + earlier-part continuity."""
    story_title = str(story.get("title") or "Untitled Story").strip()
    part_number = int(part.get("part_number") or 1)
    part_title_raw = str(part.get("part_title") or "").strip()
    part_story_text = str(part.get("story") or story.get("story") or story.get("plot") or "").strip()
    language = detect_effective_language(str(story.get("language") or "English"), part_story_text)
    aspect_ratio = "16:9" if str(story.get("aspect_ratio") or "").strip() == "16:9" else "9:16"
    characters = story.get("characters") if isinstance(story.get("characters"), list) else []

    contents, char_block = _build_character_context(characters)
    continuity_block = build_continuity_context(story, part_number)
    framing_label = "16:9 widescreen cinematic shot" if aspect_ratio == "16:9" else "Vertical 9:16 cinematic shot"
    target_scenes = target_scene_count(duration_minutes)

    default_ep_title = (
        part_title_raw
        if part_title_raw and part_title_raw.lower() != f"part {part_number}"
        else (story_title if (total_parts == 1 and part_number == 1) else f"{story_title} - Part {part_number}")
    )

    planning_prompt = f"""
You are the lead writer, visual director, and continuity supervisor for MiniMovie Hub.

SERIES / STORY TITLE: {story_title}
CURRENT PART: Part {part_number} (Part Label: {part_title_raw or f'Part {part_number}'}, Currently {total_parts} total part(s))
NARRATION LANGUAGE: {language}
VIDEO ASPECT RATIO: {aspect_ratio} ({framing_label})

THIS PART'S PLOT / SCRIPT:
{part_story_text}

CAST & VOICE STYLES:
{char_block}

{continuity_block}

TASK:
1. Preserve or extend `character_bible` in English locking each character's exact visual identity (species/age/face/feathers/hair/outfit/lighting style). If a locked `character_bible` entry already exists for a returning character from earlier parts, keep their core visual description consistent so AI visuals match seamlessly across Part 1, Part 2, Part 3, etc.
2. Create Episode Part {part_number} with {target_scenes} to {target_scenes + 2} cinematic scenes continuing seamlessly from earlier parts (if any) and ending cleanly on a compelling moment or hook.
3. Write `episode_title`, `description`, and every scene's `narration` in **{language}** (proper script, e.g. Thaana for Dhivehi).
   CRITICAL SCRIPT PRESERVATION: If this part's plot/script contains Dhivehi narration or dialogue (or a detailed scene-by-scene script), keep 100% of the exact original Dhivehi narration/dialogue word-for-word in Thaana script without translating, paraphrasing, or rewriting it.
4. Write every scene's `image_prompt` in **English** starting with "{framing_label}", embedding the EXACT locked visual description from `character_bible` for every character in the scene (no text/watermarks inside images).
5. Each scene's `voice_style` MUST be one of: "Male Deep", "Male Young", "Female Warm", "Female Dramatic", "Narrator" (matching the character's locked voice style).
6. Also write a concise 2-3 sentence English `part_summary` capturing key plot events and cliffhangers for future part continuity.

Return ONLY valid JSON:
{{
  "character_bible": {{
    "Character Name": "Locked detailed English visual prompt"
  }},
  "part_summary": "2-3 sentence summary of key plot events in this part",
  "episode_title": "{default_ep_title}",
  "description": "Social media caption & hashtags in {language}",
  "tags": ["MiniMovie", "StoryTime"],
  "scenes": [
    {{
      "narration": "Narration line in {language}",
      "voice_style": "Narrator",
      "image_prompt": "{framing_label}, ... [exact character visual descriptions], cinematic lighting, 8k photorealistic"
    }}
  ]
}}
""".strip()

    contents.append(planning_prompt)
    print(f"[gemini] Planning Part {part_number}/{total_parts} ({duration_minutes}m) in {language} ({aspect_ratio}) for '{story_title}'...")
    plan = generate_json_with_fallback(
        client,
        contents,
        types.GenerateContentConfig(response_mime_type="application/json", temperature=0.7),
        label=f"part {part_number} short-form plan",
    )
    if not isinstance(plan, dict):
        raise RuntimeError("Gemini returned invalid episode plan format.")

    clean_scenes = _normalize_scene_list(plan.get("scenes") or [], framing_label, story_title)
    if not clean_scenes:
        raise RuntimeError(f"Part {part_number} returned 0 scenes.")

    ep_title = str(plan.get("episode_title") or default_ep_title).strip()
    tags = plan.get("tags") if isinstance(plan.get("tags"), list) else ["MiniMovie", "StoryTime"]
    merged_bible = _merge_character_bible(story.get("character_bible"), plan.get("character_bible"))
    part_summary = str(plan.get("part_summary") or plan.get("description") or "").strip()

    episode_obj = {
        "part_number": part_number,
        "episode_title": ep_title,
        "description": str(plan.get("description") or ep_title).strip(),
        "tags": [str(t).strip() for t in tags if str(t).strip()],
        "posted": bool(part.get("posted", False)),
        "scenes": clean_scenes,
    }
    return merged_bible, episode_obj, part_summary


def _plan_long_form_episode(
    client: genai.Client,
    story: dict[str, Any],
    part: dict[str, Any],
    total_parts: int,
    duration_minutes: float,
) -> tuple[dict[str, str], dict[str, Any], str]:
    """2-stage planner for >=5 min videos: 5-chapter outline, then expand each chapter into 9-10 scenes."""
    title = str(story.get("title") or "Untitled Story").strip()
    part_number = int(part.get("part_number") or 1)
    part_title_raw = str(part.get("part_title") or "").strip()
    story_text = str(part.get("story") or story.get("story") or story.get("plot") or "").strip()
    language = detect_effective_language(str(story.get("language") or "English"), story_text)
    aspect_ratio = "16:9" if str(story.get("aspect_ratio") or "").strip() == "16:9" else "9:16"
    characters = story.get("characters") if isinstance(story.get("characters"), list) else []
    framing_label = "16:9 widescreen cinematic shot" if aspect_ratio == "16:9" else "Vertical 9:16 cinematic shot"

    target_scenes = target_scene_count(duration_minutes)
    scenes_per_chapter = max(5, round(target_scenes / 5))
    min_ch_scenes = max(4, scenes_per_chapter - 1) if duration_minutes >= 10 else scenes_per_chapter

    contents, char_block = _build_character_context(characters)
    continuity_block = build_continuity_context(story, part_number)
    default_ep_title = (
        part_title_raw
        if part_title_raw and part_title_raw.lower() != f"part {part_number}"
        else (title if (total_parts == 1 and part_number == 1) else f"{title} - Part {part_number}")
    )

    outline_prompt = f"""
You are the lead showrunner and visual director for MiniMovie Hub.

SERIES / STORY TITLE: {title}
CURRENT EPISODE: Part {part_number} (Label: {part_title_raw or f'Part {part_number}'}, {total_parts} part(s) currently planned)
NARRATION LANGUAGE: {language}
VIDEO ASPECT RATIO: {aspect_ratio} ({framing_label})
TARGET VIDEO LENGTH: {duration_minutes} minutes (~{target_scenes} scenes total)

THIS PART'S PLOT / SCRIPT:
{story_text}

CAST & VOICE STYLES:
{char_block}

{continuity_block}

TASK:
1. Preserve or extend `character_bible` in English locking every returning and new character's exact visual appearance (face, species/age, hair/feathers, signature outfit, lighting style). Never change a returning character's locked appearance or voice style.
2. Create a rich 5-act/chapter outline (`chapters`: exactly 5 chapters) for Part {part_number} ({duration_minutes}-minute episode) so it continues seamlessly from earlier parts (if any) with strong pacing, dialogue, and character development.
3. Write `episode_title` and `description` in **{language}** and include a concise English `part_summary` for future continuity.

Return ONLY valid JSON:
{{
  "character_bible": {{
    "Character Name": "Locked detailed English visual prompt"
  }},
  "part_summary": "2-3 sentence English summary of key plot events in this part",
  "episode_title": "{default_ep_title}",
  "description": "Social media description & hashtags in {language}",
  "tags": ["MiniMovie", "StoryTime", "AnimatedFilm"],
  "chapters": [
    {{
      "chapter_number": 1,
      "chapter_title": "Act / Chapter title",
      "summary": "Detailed beats, dialogue moments, setting, and emotional progression for this chapter",
      "emotional_tone": "warm / tense / triumphant"
    }}
  ]
}}
""".strip()

    contents.append(outline_prompt)
    print(f"[gemini] Stage 1/2: Creating 5-chapter outline ({duration_minutes}m / ~{target_scenes} scenes) for '{title}' Part {part_number}...")
    outline = generate_json_with_fallback(
        client,
        contents,
        types.GenerateContentConfig(response_mime_type="application/json", temperature=0.7),
        label="5-chapter outline",
    )
    if not isinstance(outline, dict):
        raise RuntimeError("Gemini returned invalid 5-chapter outline.")

    character_bible = _merge_character_bible(story.get("character_bible"), outline.get("character_bible"))
    chapters = outline.get("chapters") or []
    if not isinstance(chapters, list) or len(chapters) != 5:
        raise RuntimeError(f"Expected 5 chapters in outline, got {len(chapters) if isinstance(chapters, list) else 'non-list'}.")

    bible_json = json.dumps(character_bible, indent=2, ensure_ascii=False)
    all_scenes: list[dict[str, str]] = []

    for ch_idx, chapter in enumerate(chapters, start=1):
        ch_title = str(chapter.get("chapter_title") or f"Chapter {ch_idx}").strip()
        ch_summary = str(chapter.get("summary") or "").strip()
        ch_tone = str(chapter.get("emotional_tone") or "cinematic").strip()

        chapter_prompt = f"""
You are expanding Chapter {ch_idx} of 5 for "{title}" Part {part_number} ({duration_minutes}-minute {language} film, {aspect_ratio}).

LOCKED CHARACTER BIBLE (MUST embed exact visual descriptions in every scene's image_prompt):
{bible_json}

{continuity_block}

PART {part_number} STORY REFERENCE:
{story_text[:3500]}

CHAPTER {ch_idx}/5 TO EXPAND:
Title: {ch_title}
Tone: {ch_tone}
Beats & Summary: {ch_summary}

TASK:
Expand this chapter into {min_ch_scenes} to {scenes_per_chapter} detailed cinematic scenes (~12-15 seconds of narration/dialogue per scene, ~28-36 words each in **{language}**).
- Include rich storytelling, expressive character dialogue, and smooth visual transitions.
- CRITICAL SCRIPT PRESERVATION: If the story reference contains Dhivehi narration or dialogue for this chapter, keep 100% of that exact Dhivehi narration/dialogue word-for-word in Thaana script without translating, paraphrasing, or rewriting it.
- Write every `narration` in **{language}** (proper script, e.g. Thaana for Dhivehi).
- Write every `image_prompt` in **English** starting with "{framing_label}", embedding the EXACT locked visual descriptions from `character_bible` for all characters visible in that shot (no text/watermarks in image).
- `voice_style` MUST be one of: "Male Deep", "Male Young", "Female Warm", "Female Dramatic", "Narrator".

Return ONLY valid JSON:
{{
  "scenes": [
    {{
      "narration": "28-36 word narration or dialogue line in {language}",
      "voice_style": "Narrator",
      "image_prompt": "{framing_label}, ... [exact character visual descriptions], {ch_tone} lighting, 8k photorealistic"
    }}
  ]
}}
""".strip()

        print(f"[gemini] Stage 2/2: Expanding Chapter {ch_idx}/5 ('{ch_title}') into {min_ch_scenes}-{scenes_per_chapter} scenes...")
        ch_data = generate_json_with_fallback(
            client,
            chapter_prompt,
            types.GenerateContentConfig(response_mime_type="application/json", temperature=0.7),
            label=f"chapter {ch_idx}/5 expansion",
        )
        ch_scenes = _normalize_scene_list((ch_data or {}).get("scenes") or [], framing_label, title)
        if not ch_scenes:
            raise RuntimeError(f"Chapter {ch_idx} returned 0 scenes.")
        all_scenes.extend(ch_scenes)

    ep_title = str(outline.get("episode_title") or default_ep_title).strip()
    tags = outline.get("tags") if isinstance(outline.get("tags"), list) else ["MiniMovie", "AnimatedFilm"]
    part_summary = str(outline.get("part_summary") or outline.get("description") or "").strip()

    episode_obj = {
        "part_number": part_number,
        "episode_title": ep_title,
        "description": str(outline.get("description") or ep_title).strip(),
        "tags": [str(t).strip() for t in tags if str(t).strip()],
        "posted": bool(part.get("posted", False)),
        "scenes": all_scenes,
    }
    print(f"[gemini] Expanded 5 chapters into {len(all_scenes)} total scenes for '{ep_title}'.")
    return character_bible, episode_obj, part_summary


def _fill_missing_image_prompts(
    client: genai.Client,
    story: dict[str, Any],
    scenes: list[dict[str, Any]],
    continuity_block: str = "",
) -> list[dict[str, Any]]:
    """For user-provided scenes that lack both video_clip_url and image_prompt, generate English visual prompts only."""
    missing = [
        (i, sc)
        for i, sc in enumerate(scenes)
        if not sc.get("video_clip_url") and not sc.get("video_clip_asset_api_url") and not sc.get("image_prompt")
    ]
    if not missing:
        return scenes

    title = str(story.get("title") or "MiniMovie").strip()
    aspect_ratio = "16:9" if str(story.get("aspect_ratio") or "").strip() == "16:9" else "9:16"
    framing_label = "16:9 widescreen cinematic shot" if aspect_ratio == "16:9" else "Vertical 9:16 cinematic shot"
    _, char_block = _build_character_context(story.get("characters") or [])

    items_text = "\n".join(
        f"- index {i}: narration={sc.get('narration', '')}" for i, sc in missing
    )
    prompt = f"""
You are a visual director creating English image generation prompts for scenes in "{title}" ({aspect_ratio}).
CAST:
{char_block}

{continuity_block}

For each scene index below, write a rich English `image_prompt` starting with "{framing_label}" that illustrates its narration while preserving locked character appearances (no text/watermarks in image). Do NOT return narration.
SCENES:
{items_text}

Return ONLY valid JSON:
{{"prompts": [{{"index": 0, "image_prompt": "{framing_label}, ..."}}]}}
""".strip()

    try:
        data = generate_json_with_fallback(
            client,
            prompt,
            types.GenerateContentConfig(response_mime_type="application/json", temperature=0.5),
            label="missing scene image prompts",
        )
        for entry in (data or {}).get("prompts") or []:
            idx = entry.get("index")
            p_txt = str(entry.get("image_prompt") or "").strip()
            if isinstance(idx, int) and 0 <= idx < len(scenes) and p_txt:
                scenes[idx]["image_prompt"] = p_txt
    except Exception as exc:  # noqa: BLE001
        print(f"[planner] Warning filling missing image prompts ({exc}); using framing fallback.")

    for i, sc in missing:
        if not scenes[i].get("image_prompt"):
            scenes[i]["image_prompt"] = f"{framing_label}, cinematic 3D animated scene for {title}, warm lighting, 8k photorealistic"
    return scenes


def _sync_story_episode_fields(story: dict[str, Any]) -> None:
    parts = normalize_story_parts(story)
    story["total_parts"] = len(parts)
    story["completed_parts"] = sum(1 for p in parts if p.get("posted") is True)
    story["planned_episodes"] = [
        p["planned_episode"]
        for p in parts
        if isinstance(p.get("planned_episode"), dict)
    ]
    next_p = next((p for p in parts if not p.get("posted", False)), None)
    if next_p and next_p.get("scheduled_datetime_mvt"):
        story["scheduled_datetime_mvt"] = next_p["scheduled_datetime_mvt"]


def ensure_next_episode_planned(
    client: genai.Client,
    story: dict[str, Any],
    stories: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Ensure the next unposted part in story['parts'] is planned cleanly with cross-part continuity."""
    duration_minutes = max(0.5, float(story.get("duration_minutes") or 10))
    parts = normalize_story_parts(story)
    total_parts = len(parts)
    target_scenes = target_scene_count(duration_minutes)

    next_part = _next_unposted_part(story)
    if next_part is None:
        return story, None

    part_number = int(next_part.get("part_number") or 1)
    title_base = str(story.get("title") or "MiniMovie").strip()
    part_title_raw = str(next_part.get("part_title") or "").strip()
    default_ep_title = (
        part_title_raw
        if part_title_raw and part_title_raw.lower() != f"part {part_number}"
        else (title_base if (total_parts == 1 and part_number == 1) else f"{title_base} - Part {part_number}")
    )
    continuity_block = build_continuity_context(story, part_number)

    # 1. If the user supplied custom scenes for this part (with exact narration and/or uploaded 3D .mp4 clips), preserve them 100%!
    user_scenes = next_part.get("scenes")
    if isinstance(user_scenes, list) and len(user_scenes) > 0:
        sorted_scenes = sorted(
            [dict(sc) for sc in user_scenes if isinstance(sc, dict)],
            key=lambda s: int(s.get("scene_number") or 0),
        )
        sorted_scenes = _fill_missing_image_prompts(client, story, sorted_scenes, continuity_block=continuity_block)
        next_part["scenes"] = sorted_scenes

        episode_obj = {
            "part_number": part_number,
            "episode_title": default_ep_title,
            "description": str(next_part.get("story") or default_ep_title).strip(),
            "tags": ["MiniMovie", "3DAnimation"],
            "posted": bool(next_part.get("posted", False)),
            "scenes": sorted_scenes,
        }
        next_part["planned_episode"] = episode_obj
        if not next_part.get("summary"):
            narr_preview = " | ".join(str(sc.get("narration") or "").strip() for sc in sorted_scenes[:4])
            next_part["summary"] = str(next_part.get("story") or narr_preview or default_ep_title)[:500]
        _sync_story_episode_fields(story)
        uploader.save_json("stories.json", stories)
        print(f"[series] Using {len(sorted_scenes)} user-defined scene(s) directly for '{title_base}' Part {part_number}.")
        return story, episode_obj

    # 2. Reuse existing planned_episode if already planned with enough scenes
    existing_ep = next_part.get("planned_episode")
    if duration_minutes < 5:
        if isinstance(existing_ep, dict) and len(existing_ep.get("scenes") or []) >= 1:
            return story, existing_ep
        merged_bible, episode_obj, part_summary = _plan_short_form_part(
            client, story, next_part, total_parts, duration_minutes
        )
    else:
        min_expected_scenes = max(15, int(target_scenes * 0.6))
        if isinstance(existing_ep, dict) and len(existing_ep.get("scenes") or []) >= min_expected_scenes:
            return story, existing_ep
        merged_bible, episode_obj, part_summary = _plan_long_form_episode(
            client, story, next_part, total_parts, duration_minutes
        )

    story["character_bible"] = _merge_character_bible(story.get("character_bible"), merged_bible)
    next_part["planned_episode"] = episode_obj
    if part_summary:
        next_part["summary"] = part_summary
    _sync_story_episode_fields(story)
    uploader.save_json("stories.json", stories)
    return story, episode_obj


async def _synthesize_edge_tts(text: str, voice: str, output_mp3: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(output_mp3))


def probe_audio_duration(audio_path: Path) -> float:
    """Measure audio duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    duration = float(result.stdout.strip())
    return max(duration, 1.5)


def sanitize_dhivehi_tts_text(text: str) -> str:
    """Strip unsupported symbols/emojis and replace English punctuation with clean spaces for dv-MV voices."""
    # Replace common ASCII/English punctuation, quotes, dashes, brackets, and newlines with spaces
    cleaned = re.sub(r"[\r\n\t\"'`.,;:!?()\[\]{}<>/\\|~@#$%^&*_+=–—-]+", " ", str(text or ""))
    # Keep only Thaana (\u0780-\u07B1), basic ASCII letters/digits, and spaces (strips emojis & symbols)
    cleaned = re.sub(r"[^\u0780-\u07B1A-Za-z0-9 ]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "ވާހަކަ ކުރިއަށް ދެއެވެ"


def _synthesize_gemini_tts(
    client: genai.Client,
    text: str,
    language: str,
    voice_style: str,
    output_mp3: Path,
) -> float:
    """Synthesize narration audio via gemini-2.5-flash-preview-tts and convert raw PCM to MP3 via ffmpeg."""
    global _GEMINI_TTS_UNAVAILABLE

    voice_name = GEMINI_VOICE_MAP.get(voice_style, "Aoede")
    prompt = f"Read this narration naturally and expressively in {language}: {text}"

    try:
        response = client.models.generate_content(
            model=GEMINI_TTS_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                    )
                ),
            ),
        )
    except Exception as exc:  # noqa: BLE001
        is_404, is_503 = _is_unavailable_or_404(exc)
        msg = str(exc).upper()
        if is_404 or "429" in msg or "RESOURCE_EXHAUSTED" in msg or (is_503 and "QUOTA" in msg):
            _GEMINI_TTS_UNAVAILABLE = True
        raise

    audio_bytes: bytes | None = None
    mime_type = ""
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                raw_data = inline.data
                audio_bytes = raw_data if isinstance(raw_data, (bytes, bytearray)) else base64.b64decode(raw_data)
                mime_type = str(getattr(inline, "mime_type", "") or "").lower()
                break
        if audio_bytes:
            break

    if not audio_bytes:
        raise RuntimeError(f"{GEMINI_TTS_MODEL} returned no audio payload.")

    tmp_audio: Path | None = None
    try:
        if "mp3" in mime_type or "mpeg" in mime_type:
            output_mp3.write_bytes(audio_bytes)
        elif "pcm" in mime_type or "l16" in mime_type or not mime_type:
            rate_match = re.search(r"rate=(\d+)", mime_type)
            sample_rate = int(rate_match.group(1)) if rate_match else 24000
            tmp_audio = output_mp3.with_suffix(".pcm")
            tmp_audio.write_bytes(audio_bytes)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "s16le",
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    "-i",
                    str(tmp_audio),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "128k",
                    str(output_mp3),
                ],
                check=True,
                capture_output=True,
            )
        else:
            ext = ".wav" if "wav" in mime_type else ".audio"
            tmp_audio = output_mp3.with_suffix(ext)
            tmp_audio.write_bytes(audio_bytes)
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(tmp_audio), "-c:a", "libmp3lame", "-b:a", "128k", "-ar", "44100", str(output_mp3)],
                check=True,
                capture_output=True,
            )
    finally:
        if tmp_audio and tmp_audio.exists():
            tmp_audio.unlink()

    if not output_mp3.is_file() or output_mp3.stat().st_size == 0:
        raise RuntimeError(f"{GEMINI_TTS_MODEL} produced an empty MP3 file.")

    print(f"[tts] Succeeded using Gemini TTS ({GEMINI_TTS_MODEL}, lang={language}, voice={voice_name}).")
    return probe_audio_duration(output_mp3)


def _generate_silent_mp3(text: str, output_mp3: Path) -> float:
    """Create a silent MP3 track matching estimated reading duration if all TTS providers fail."""
    words = len(str(text or "").split())
    est_duration = max(3.0, min(20.0, max(words / 2.2, len(str(text or "")) / 14.0)))
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-t",
            f"{est_duration:.2f}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(output_mp3),
        ],
        check=True,
        capture_output=True,
    )
    print(f"[tts] Warning: generated silent fallback audio ({est_duration:.2f}s) so render continues cleanly.")
    return probe_audio_duration(output_mp3)


def generate_voiceover_mp3(
    text: str,
    language: str,
    voice_style: str,
    output_mp3: Path,
    client: genai.Client | None = None,
) -> float:
    """Generate scene MP3 voiceover via Gemini native TTS primary, falling back to edge-tts or silence."""
    effective_language = detect_effective_language(language, text)
    voice = resolve_voice(effective_language, voice_style)
    is_dhivehi = voice.startswith("dv-MV") or effective_language.lower() == "dhivehi"
    last_err: Exception | None = None

    try:
        # 1. Primary: Google Gemini native TTS (gemini-2.5-flash-preview-tts)
        if client is not None and not _GEMINI_TTS_UNAVAILABLE:
            gemini_waits = [5, 15]
            for g_attempt in range(1, 4):
                try:
                    return _synthesize_gemini_tts(client, text, effective_language, voice_style, output_mp3)
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    print(f"[tts] Gemini TTS attempt {g_attempt}/3 failed ({effective_language}): {exc}")
                    if _GEMINI_TTS_UNAVAILABLE or g_attempt == 3:
                        break
                    time.sleep(gemini_waits[g_attempt - 1])

        # 2. Fallback: edge-tts (only if Gemini TTS hit quota or failed)
        if is_dhivehi:
            tts_text = sanitize_dhivehi_tts_text(text)
            for attempt in range(1, 3):
                try:
                    asyncio.run(_synthesize_edge_tts(tts_text, voice, output_mp3))
                    if output_mp3.is_file() and output_mp3.stat().st_size > 0:
                        return probe_audio_duration(output_mp3)
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    print(f"[tts] Fallback Dhivehi edge-tts attempt {attempt}/2 failed ({voice}): {exc}")
                    if attempt == 1:
                        time.sleep(1.0)
        else:
            fallback_voice = VOICE_MAP_BY_LANGUAGE["English"].get(voice_style, VOICE_MAP_BY_LANGUAGE["English"][DEFAULT_VOICE_STYLE])
            for attempt in range(1, 4):
                chosen_voice = voice if attempt <= 2 else fallback_voice
                try:
                    asyncio.run(_synthesize_edge_tts(text, chosen_voice, output_mp3))
                    if output_mp3.is_file() and output_mp3.stat().st_size > 0:
                        return probe_audio_duration(output_mp3)
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    print(f"[tts] Fallback edge-tts attempt {attempt}/3 failed ({chosen_voice}): {exc}")
                    time.sleep(2 * attempt)

        # 3. Zero-crash fallback: silent track matching estimated reading duration
        print(f"[tts] All TTS providers failed ({last_err}); using silent audio track fallback.")
        return _generate_silent_mp3(text, output_mp3)
    finally:
        time.sleep(1.0)


def _fit_to_target(img: Image.Image, width: int, height: int) -> Image.Image:
    """Crop/resize any image cleanly to exact (width, height) RGB."""
    return ImageOps.fit(img.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)


def _create_fallback_scene_image(output_path: Path, scene_idx: int, width: int, height: int) -> None:
    """Generate a dark atmospheric fallback frame matching target dimensions."""
    img = Image.new("RGB", (width, height), (12, 14, 24))
    draw = ImageDraw.Draw(img)
    for y in range(0, height, 4):
        tone = int(12 + (y / height) * 24)
        draw.line([(0, y), (width, y)], fill=(tone, tone + 2, tone + 14), width=4)
    cx, cy = width // 2, height // 2
    radius = min(width, height) // 4
    draw.ellipse([(cx - radius, cy - radius), (cx + radius, cy + radius)], outline=(79, 70, 229), width=4)
    draw.text((cx - 40, cy - 8), f"SCENE {scene_idx}", fill=(199, 210, 254))
    img.save(output_path, format="JPEG", quality=92)


def generate_scene_image(
    prompt: str,
    output_path: Path,
    scene_idx: int,
    seed: int,
    width: int,
    height: int,
) -> None:
    """Fetch an AI image sized to (width x height) from Pollinations AI with retries and Pillow fallback."""
    clean_prompt = re.sub(r"\s+", " ", prompt).strip()
    short_prompt = clean_prompt[:420]

    candidate_urls = [
        f"https://image.pollinations.ai/prompt/{urllib.parse.quote(clean_prompt, safe='')}?width={width}&height={height}&nologo=true&seed={seed}",
        f"https://pollinations.ai/p/{urllib.parse.quote(clean_prompt, safe='')}?width={width}&height={height}&nologo=true",
        f"https://image.pollinations.ai/prompt/{urllib.parse.quote(short_prompt, safe='')}?width={width}&height={height}&nologo=true&seed={seed + 1}",
        f"https://pollinations.ai/p/{urllib.parse.quote(short_prompt, safe='')}?width={width}&height={height}&nologo=true",
    ]

    for idx, url in enumerate(candidate_urls, start=1):
        try:
            print(f"[pollinations] Scene {scene_idx} ({width}x{height}) attempt {idx}/{len(candidate_urls)}...")
            resp = requests.get(
                url,
                headers={"User-Agent": "MiniMovieHub/1.0"},
                timeout=90,
            )
            if resp.status_code == 200 and resp.content:
                with Image.open(io.BytesIO(resp.content)) as img:
                    final_img = _fit_to_target(img, width, height)
                    final_img.save(output_path, format="JPEG", quality=92)
                return
            print(f"[pollinations] HTTP {resp.status_code} on attempt {idx}.")
        except Exception as exc:  # noqa: BLE001
            print(f"[pollinations] Attempt {idx} error: {exc}")
        time.sleep(3 * idx)

    print(f"[pollinations] All attempts failed for scene {scene_idx}; using fallback frame.")
    _create_fallback_scene_image(output_path, scene_idx, width, height)


def download_scene_video_clip(scene: dict[str, Any], dest_path: Path) -> bool:
    """Download an uploaded scene .mp4 clip from GitHub Release asset URL (private/public)."""
    asset_api_url = str(scene.get("video_clip_asset_api_url") or "").strip()
    clip_url = str(scene.get("video_clip_url") or "").strip()
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()

    attempts: list[tuple[str, dict[str, str]]] = []
    if asset_api_url and gh_token:
        attempts.append((asset_api_url, uploader.github_headers(gh_token, accept="application/octet-stream")))
    if clip_url:
        headers = {"Authorization": f"Bearer {gh_token}"} if gh_token else {}
        attempts.append((clip_url, headers))

    for url, headers in attempts:
        try:
            print(f"[clip] Downloading uploaded 3D scene clip from {url}...")
            with requests.get(url, headers=headers, stream=True, timeout=180, allow_redirects=True) as resp:
                resp.raise_for_status()
                with dest_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            if dest_path.is_file() and dest_path.stat().st_size > 0:
                return True
        except Exception as exc:  # noqa: BLE001
            print(f"[clip] Download attempt failed: {exc}")
    return False


def render_uploaded_video_clip(
    clip_path: Path,
    audio_path: Path,
    duration_sec: float,
    output_mp4: Path,
    width: int,
    height: int,
) -> None:
    """Loop or smoothly speed-adjust an uploaded 3D .mp4 clip to match its voiceover audio duration."""
    fps = 24
    target_dur = duration_sec + 0.45
    src_dur = probe_audio_duration(clip_path)
    ratio = target_dur / max(src_dur, 0.5)

    base_scale = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        f"fps={fps},format=yuv420p"
    )

    cmd = ["ffmpeg", "-y"]
    if 0.7 <= ratio <= 1.4:
        vf_filter = f"setpts={ratio:.6f}*PTS,{base_scale}"
        cmd.extend(["-i", str(clip_path)])
    elif src_dur < target_dur:
        vf_filter = base_scale
        cmd.extend(["-stream_loop", "-1", "-i", str(clip_path)])
    else:
        vf_filter = base_scale
        cmd.extend(["-i", str(clip_path)])

    cmd.extend(
        [
            "-i",
            str(audio_path),
            "-filter_complex",
            f"[0:v]{vf_filter}[v];[1:a]apad=whole_dur={target_dur:.3f}[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            f"{target_dur:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(output_mp4),
        ]
    )
    subprocess.run(cmd, check=True)


def render_scene_clip(
    image_path: Path,
    audio_path: Path,
    duration_sec: float,
    output_mp4: Path,
    width: int,
    height: int,
    zoom_w: int,
    zoom_h: int,
) -> None:
    """Render one scene MP4 with smooth slow zoom-in (zoompan) matching its audio duration."""
    fps = 24
    clip_duration = duration_sec + 0.45
    total_frames = max(int(round(clip_duration * fps)), 36)

    vf_filter = (
        f"scale={zoom_w}:{zoom_h}:force_original_aspect_ratio=increase,"
        f"crop={zoom_w}:{zoom_h},"
        f"zoompan=z='min(zoom+0.0008,1.15)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={total_frames}:s={width}x{height}:fps={fps},"
        "format=yuv420p"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-i",
        str(audio_path),
        "-filter_complex",
        f"[0:v]{vf_filter}[v];[1:a]apad=whole_dur={clip_duration:.3f}[a]",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-t",
        f"{clip_duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True)


def _xfade_batch(clips: list[Path], output_path: Path, work_dir: Path, fade_duration: float = 0.4) -> None:
    """Crossfade a batch of <= 12 scene clips using ffmpeg xfade + acrossfade."""
    if len(clips) == 1:
        shutil.copyfile(clips[0], output_path)
        return

    durations = [probe_audio_duration(c) for c in clips]
    inputs: list[str] = []
    for c in clips:
        inputs.extend(["-i", str(c)])

    filter_parts: list[str] = []
    current_v = "[0:v]"
    current_a = "[0:a]"
    cumulative = durations[0]

    for i in range(1, len(clips)):
        offset = max(0.0, cumulative - fade_duration)
        out_v = f"[v{i}]"
        out_a = f"[a{i}]"
        filter_parts.append(
            f"{current_v}[{i}:v]xfade=transition=fade:duration={fade_duration:.2f}:offset={offset:.3f}{out_v}"
        )
        filter_parts.append(
            f"{current_a}[{i}:a]acrossfade=d={fade_duration:.2f}:c1=tri:c2=tri{out_a}"
        )
        current_v = out_v
        current_a = out_a
        cumulative = offset + durations[i]

    script_file = work_dir / f"xfade_{output_path.stem}.txt"
    script_file.write_text(";\n".join(filter_parts), encoding="utf-8")

    cmd = [
        "ffmpeg",
        "-y",
        *inputs,
        "-filter_complex_script",
        str(script_file),
        "-map",
        current_v,
        "-map",
        current_a,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def concatenate_scenes(scene_mp4s: list[Path], output_video: Path, work_dir: Path, fade_duration: float = 0.4) -> None:
    """Concatenate rendered scene MP4 clips with smooth 0.4s xfade crossfade transitions into episode.mp4."""
    if not scene_mp4s:
        raise RuntimeError("No scene MP4 clips to concatenate.")

    if len(scene_mp4s) == 1:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(scene_mp4s[0]), "-c", "copy", "-movflags", "+faststart", str(output_video)],
            check=True,
        )
        return

    try:
        if len(scene_mp4s) <= 12:
            _xfade_batch(scene_mp4s, output_video, work_dir, fade_duration=fade_duration)
            return

        # Batch in chunks of 10 so large 50-scene renders never exceed GitHub runner memory
        batch_outputs: list[Path] = []
        chunk_size = 10
        for b_idx, start in enumerate(range(0, len(scene_mp4s), chunk_size)):
            chunk = scene_mp4s[start : start + chunk_size]
            batch_out = work_dir / f"batch_{b_idx:02d}.mp4"
            _xfade_batch(chunk, batch_out, work_dir, fade_duration=fade_duration)
            batch_outputs.append(batch_out)
        _xfade_batch(batch_outputs, output_video, work_dir, fade_duration=fade_duration)
    except Exception as exc:  # noqa: BLE001
        print(f"[render] Warning: xfade failed ({exc}); falling back to concat demuxer.")
        concat_list = work_dir / "concat.txt"
        lines = [f"file '{p.resolve().as_posix()}'" for p in scene_mp4s]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(output_video),
            ],
            check=True,
        )


def upload_pending_release(
    video_path: Path,
    episode_title: str,
    part_number: int,
) -> dict[str, Any]:
    """Replace pending-approval release on GitHub and upload episode.mp4 as a release asset."""
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    gh_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not gh_token or not gh_repo:
        raise RuntimeError("GITHUB_TOKEN and GITHUB_REPOSITORY are required to stage pending-approval releases.")

    tag = "pending-approval"
    uploader.delete_github_release_by_tag(gh_repo, gh_token, tag=tag)

    create_resp = requests.post(
        f"https://api.github.com/repos/{gh_repo}/releases",
        headers=uploader.github_headers(gh_token),
        json={
            "tag_name": tag,
            "name": f"Pending Approval — Part {part_number}: {episode_title}"[:120],
            "body": "Staged automatically by MiniMovie Hub for dashboard preview and approval.",
            "draft": False,
            "prerelease": True,
        },
        timeout=30,
    )
    if create_resp.status_code not in (200, 201):
        raise RuntimeError(f"Failed creating GitHub Release: {create_resp.status_code} {create_resp.text}")

    release = create_resp.json()
    release_id = release["id"]
    upload_base = release["upload_url"].split("{", 1)[0]
    asset_name = f"episode_part_{part_number}.mp4"

    print(f"[release] Uploading {video_path} to release '{tag}' as {asset_name}...")
    with video_path.open("rb") as fh:
        asset_resp = requests.post(
            f"{upload_base}?name={urllib.parse.quote(asset_name)}",
            headers={
                **uploader.github_headers(gh_token),
                "Content-Type": "video/mp4",
            },
            data=fh,
            timeout=300,
        )
    if asset_resp.status_code not in (200, 201):
        raise RuntimeError(f"Failed uploading release asset: {asset_resp.status_code} {asset_resp.text}")

    asset = asset_resp.json()
    return {
        "release_id": release_id,
        "release_tag": tag,
        "asset_id": asset.get("id"),
        "asset_api_url": asset.get("url", ""),
        "video_url": asset.get("browser_download_url", ""),
    }


def main() -> int:
    config = uploader.load_json("config.json", {"approval_mode": "per_story", "upload_hour_mvt": 19})
    stories = uploader.load_json("stories.json", [])
    pending_video = uploader.load_json("pending_video.json", {})

    if not isinstance(stories, list) or not stories:
        print("[series] stories.json is empty. Nothing to generate.")
        return 0

    target_story_id = os.environ.get("TARGET_STORY_ID", "").strip()
    story = select_target_story(stories, pending_video, target_story_id)
    if story is None:
        return 0

    client = get_gemini_client()

    # 1. Plan episodes if needed (short-form or 2-stage long-form 5-chapter expansion)
    story, next_ep = ensure_next_episode_planned(client, story, stories)
    if not next_ep:
        print(f"[series] No unposted episodes remain for '{story.get('title')}'.")
        return 0

    part_number = int(next_ep.get("part_number", 1))
    total_parts = len(normalize_story_parts(story))
    duration_minutes = max(0.5, float(story.get("duration_minutes") or 10))
    scenes = next_ep.get("scenes") or []
    sample_narrations = " ".join(str(sc.get("narration") or "") for sc in scenes[:5] if isinstance(sc, dict))
    language = detect_effective_language(
        str(story.get("language") or "English"),
        f"{story.get('story', '')} {sample_narrations}",
    )
    aspect_ratio = str(story.get("aspect_ratio") or "9:16").strip()
    width, height, zoom_w, zoom_h = resolve_dimensions(aspect_ratio)

    episode_title = str(next_ep.get("episode_title") or f"{story.get('title', 'MiniMovie')} - Part {part_number}").strip()
    description = str(next_ep.get("description") or "").strip()
    tags = next_ep.get("tags") or []

    print(
        f"[episode] Generating Part {part_number}/{total_parts} ({duration_minutes}m target, {language}, {aspect_ratio} {width}x{height}): "
        f"'{episode_title}' ({len(scenes)} scenes)..."
    )

    work_dir = ROOT_DIR / "tmp_build"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    output_episode = ROOT_DIR / "episode.mp4"

    try:
        scene_mp4s: list[Path] = []
        base_seed = int(time.time()) % 100000

        for idx, scene in enumerate(scenes, start=1):
            narration = str(scene.get("narration") or "").strip()
            voice_style = str(scene.get("voice_style") or DEFAULT_VOICE_STYLE).strip()
            image_prompt = str(scene.get("image_prompt") or "").strip()
            has_uploaded_clip = bool(scene.get("video_clip_url") or scene.get("video_clip_asset_api_url"))

            img_path = work_dir / f"scene_{idx:02d}.jpg"
            raw_clip_path = work_dir / f"scene_{idx:02d}_raw.mp4"
            mp3_path = work_dir / f"scene_{idx:02d}.mp3"
            mp4_path = work_dir / f"scene_{idx:02d}.mp4"

            duration = generate_voiceover_mp3(narration, language, voice_style, mp3_path, client=client)

            used_uploaded_clip = False
            if has_uploaded_clip and download_scene_video_clip(scene, raw_clip_path):
                render_uploaded_video_clip(raw_clip_path, mp3_path, duration, mp4_path, width, height)
                used_uploaded_clip = True
            else:
                generate_scene_image(image_prompt, img_path, idx, base_seed + idx * 17, width, height)
                render_scene_clip(img_path, mp3_path, duration, mp4_path, width, height, zoom_w, zoom_h)

            scene_mp4s.append(mp4_path)

            if not used_uploaded_clip and idx < len(scenes):
                time.sleep(3.0)

        concatenate_scenes(scene_mp4s, output_episode, work_dir)
        print(f"[render] Built {output_episode} ({output_episode.stat().st_size} bytes).")

        # 2. Approval Check
        approval_mode = str(config.get("approval_mode", "per_story")).strip().lower()
        require_story_approval = bool(story.get("require_approval", False))
        needs_approval = (approval_mode in ("all", "require_all")) or (
            approval_mode == "per_story" and require_story_approval
        )

        if needs_approval:
            print(f"[approval] Approval required (mode={approval_mode}, story_flag={require_story_approval}). Staging release...")
            release_info = upload_pending_release(output_episode, episode_title, part_number)
            pending_payload = {
                "story_id": story.get("id", ""),
                "series_title": story.get("title", ""),
                "part_number": part_number,
                "title": episode_title,
                "description": description,
                "tags": tags,
                "video_url": release_info["video_url"],
                "asset_api_url": release_info["asset_api_url"],
                "asset_id": release_info["asset_id"],
                "release_id": release_info["release_id"],
                "release_tag": release_info["release_tag"],
                "approved": False,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            uploader.save_json("pending_video.json", pending_payload)
            story["status"] = "pending_approval"
            uploader.save_json("stories.json", stories)
            print("[approval] Saved pending_video.json (tagged with story_id) and updated story status to pending_approval.")
        else:
            print(f"[publish] Auto-publish enabled (mode={approval_mode}). Uploading to social channels...")
            uploader.upload_to_socials(output_episode, episode_title, description, tags)
            story, is_completed = uploader.mark_story_episode_posted(story, part_number)
            uploader.save_json("stories.json", stories)
            print(
                f"[series] Marked '{story.get('title')}' Part {part_number}/{total_parts} posted=True "
                f"(status={story.get('status')})."
            )
            if is_completed:
                print("[series] All current parts completed! Character reference photos preserved for '+ Add Next Part'.")
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        if output_episode.exists():
            output_episode.unlink()

    return 0


if __name__ == "__main__":
    sys.exit(main())
