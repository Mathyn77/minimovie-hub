"""MiniMovie Hub Episode Generator (gemini-3.5-flash-lite + Pollinations + Edge-TTS + FFmpeg)."""

from __future__ import annotations

import asyncio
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
MVT_TZ = timezone(timedelta(hours=5))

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
        "Female Warm": "dv-MV-NashfaNeural",
        "Female Dramatic": "dv-MV-NashfaNeural",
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
        return 1920, 1080, 3840, 2160
    return 1080, 1920, 2160, 3840


def get_gemini_client() -> genai.Client:
    """Initialize Google GenAI client from GEMINI_API_KEY."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")
    return genai.Client(api_key=api_key)


def _extract_json_text(raw_text: str) -> Any:
    """Parse JSON safely even if wrapped in markdown fences."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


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
        total_parts = int(story.get("total_parts") or 1)
        completed_parts = int(story.get("completed_parts") or 0)
        if story.get("status") == "completed" or completed_parts >= total_parts:
            raise RuntimeError(f"Story '{story.get('title')}' ({target_story_id}) is already completed ({completed_parts}/{total_parts}).")
        print(f"[select] Manual trigger for story '{story.get('title')}' ({target_story_id}).")
        return story

    now_mvt = datetime.now(MVT_TZ).replace(tzinfo=None)
    print(f"[select] Hourly MVT check at {now_mvt.strftime('%Y-%m-%d %H:%M')} MVT...")

    for story in stories:
        if not isinstance(story, dict):
            continue
        total_parts = int(story.get("total_parts") or 1)
        completed_parts = int(story.get("completed_parts") or 0)
        if story.get("status") == "completed" or completed_parts >= total_parts:
            continue
        if _story_is_pending(story, pending_video):
            print(f"[select] Skipping '{story.get('title')}' (pending approval).")
            continue

        sched_dt = _parse_mvt_datetime(story.get("scheduled_datetime_mvt", ""))
        if sched_dt is None:
            continue
        if sched_dt <= now_mvt:
            print(f"[select] Story '{story.get('title')}' is due (scheduled {sched_dt.strftime('%Y-%m-%d %H:%M')} MVT).")
            return story

    print("[select] No scheduled story is currently due.")
    return None


def plan_story_episodes(client: genai.Client, story: dict[str, Any]) -> dict[str, Any]:
    """Use Gemini 3.5 Flash Lite (+ character photos) to lock character visuals & plan 1..7 episodes."""
    title = str(story.get("title") or "Untitled Story").strip()
    story_text = str(story.get("story") or story.get("plot") or "").strip()
    language = str(story.get("language") or "English").strip()
    aspect_ratio = "16:9" if str(story.get("aspect_ratio") or "").strip() == "16:9" else "9:16"
    total_parts = max(1, min(7, int(story.get("total_parts") or 1)))
    characters = story.get("characters") if isinstance(story.get("characters"), list) else []

    existing_episodes = story.get("planned_episodes")
    if isinstance(existing_episodes, list) and len(existing_episodes) >= total_parts:
        return story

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

    char_block = "\n".join(char_lines) if char_lines else "- No predefined characters; derive consistent characters directly from the story."
    framing_label = "16:9 widescreen cinematic shot" if aspect_ratio == "16:9" else "Vertical 9:16 cinematic shot"
    part_instruction = (
        "Create a complete 1-part standalone short film (1 episode, 6 to 10 scenes, ~75-95 seconds total)."
        if total_parts == 1
        else f"Split the story into a complete {total_parts}-episode arc (part_number 1 through {total_parts}). Each episode should run ~75 seconds (~150-185 words across 6-8 scenes) and end on a cliffhanger (with Part {total_parts} delivering the finale)."
    )

    planning_prompt = f"""
You are the lead writer, visual director, and continuity supervisor for MiniMovie Hub.

STORY TITLE: {title}
NARRATION LANGUAGE: {language}
VIDEO ASPECT RATIO: {aspect_ratio} ({framing_label})
TOTAL PARTS: {total_parts}

STORY PLOT / SCRIPT:
{story_text}

CAST & VOICE STYLES:
{char_block}

TASK:
1. Build a strict `character_bible` in English locking each character's exact visual identity (species/age/face/feathers/hair/outfit/lighting style). If a reference photo is attached, describe them faithfully so AI image generation keeps them consistent across every scene.
2. {part_instruction}
3. Write `episode_title`, `description`, and every scene's `narration` in **{language}** (keeping proper script, e.g., Thaana script for Dhivehi).
4. Write every scene's `image_prompt` in **English** starting with "{framing_label}", embedding the EXACT locked visual description from `character_bible` for every character in the scene (no text/watermarks inside images).
5. Each scene's `voice_style` MUST be one of: "Male Deep", "Male Young", "Female Warm", "Female Dramatic", "Narrator".

Return ONLY valid JSON matching this exact structure:
{{
  "character_bible": {{
    "Character Name": "Locked detailed English visual prompt"
  }},
  "planned_episodes": [
    {{
      "part_number": 1,
      "episode_title": "Title in {language}",
      "description": "Social media caption & hashtags in {language}",
      "tags": ["MiniMovie", "StoryTime"],
      "posted": false,
      "scenes": [
        {{
          "narration": "Narration line in {language}",
          "voice_style": "Narrator",
          "image_prompt": "{framing_label}, ... [exact character visual descriptions], cinematic lighting, 8k photorealistic"
        }}
      ]
    }}
  ]
}}
""".strip()

    contents.append(planning_prompt)

    print(f"[gemini] Planning {total_parts} episode(s) in {language} ({aspect_ratio}) for '{title}'...")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.7,
        ),
    )
    plan = _extract_json_text(response.text)
    if not isinstance(plan, dict):
        raise RuntimeError("Gemini returned invalid series plan format.")

    raw_episodes = plan.get("planned_episodes") or plan.get("episodes") or []
    if not isinstance(raw_episodes, list) or len(raw_episodes) != total_parts:
        raise RuntimeError(
            f"Expected {total_parts} episode(s) from Gemini, got {len(raw_episodes) if isinstance(raw_episodes, list) else 'non-list'}."
        )

    existing_posted_map = {
        ep.get("part_number"): bool(ep.get("posted", False))
        for ep in (existing_episodes or [])
        if isinstance(ep, dict) and ep.get("part_number") is not None
    }

    normalized_episodes: list[dict[str, Any]] = []
    for idx, ep in enumerate(raw_episodes, start=1):
        if not isinstance(ep, dict):
            raise RuntimeError(f"Episode {idx} is not a JSON object.")
        scenes = ep.get("scenes") or []
        if not isinstance(scenes, list) or not scenes:
            raise RuntimeError(f"Episode {idx} has no scenes.")

        clean_scenes: list[dict[str, str]] = []
        for s_idx, scene in enumerate(scenes, start=1):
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

        tags = ep.get("tags") if isinstance(ep.get("tags"), list) else ["MiniMovie", "StoryTime"]
        ep_title = str(ep.get("episode_title") or (title if total_parts == 1 else f"{title} - Part {idx}")).strip()
        normalized_episodes.append(
            {
                "part_number": idx,
                "episode_title": ep_title,
                "description": str(ep.get("description") or ep_title).strip(),
                "tags": [str(t).strip() for t in tags if str(t).strip()],
                "posted": existing_posted_map.get(idx, False),
                "scenes": clean_scenes,
            }
        )

    story["character_bible"] = plan.get("character_bible") or {}
    story["planned_episodes"] = normalized_episodes
    story["total_parts"] = total_parts
    story["completed_parts"] = sum(1 for ep in normalized_episodes if ep.get("posted") is True)
    return story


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


def generate_voiceover_mp3(text: str, language: str, voice_style: str, output_mp3: Path) -> float:
    """Generate scene MP3 voiceover via edge-tts and return its duration in seconds."""
    voice = resolve_voice(language, voice_style)
    fallback_voice = VOICE_MAP_BY_LANGUAGE["English"].get(voice_style, VOICE_MAP_BY_LANGUAGE["English"][DEFAULT_VOICE_STYLE])
    last_err: Exception | None = None

    for attempt in range(1, 4):
        chosen_voice = voice if attempt <= 2 else fallback_voice
        try:
            asyncio.run(_synthesize_edge_tts(text, chosen_voice, output_mp3))
            if output_mp3.is_file() and output_mp3.stat().st_size > 0:
                return probe_audio_duration(output_mp3)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[tts] Attempt {attempt}/3 failed ({chosen_voice}): {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"edge-tts failed after 3 attempts: {last_err}")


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
    fps = 30
    clip_duration = duration_sec + 0.25
    total_frames = max(int(round(clip_duration * fps)), 45)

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
        "-vf",
        vf_filter,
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
        "192k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-shortest",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True)


def concatenate_scenes(scene_mp4s: list[Path], output_video: Path, work_dir: Path) -> None:
    """Concatenate rendered scene MP4 clips into final episode.mp4."""
    concat_list = work_dir / "concat.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in scene_mp4s]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output_video),
    ]
    subprocess.run(cmd, check=True)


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

    # 1. Plan episodes if not yet planned (stores everything inside stories.json)
    story = plan_story_episodes(client, story)
    uploader.save_json("stories.json", stories)

    episodes = story.get("planned_episodes", [])
    next_ep = next((ep for ep in episodes if isinstance(ep, dict) and not ep.get("posted", False)), None)
    if not next_ep:
        print(f"[series] No unposted episodes remain for '{story.get('title')}'.")
        return 0

    part_number = int(next_ep.get("part_number", 1))
    total_parts = int(story.get("total_parts") or len(episodes) or 1)
    language = str(story.get("language") or "English").strip()
    aspect_ratio = str(story.get("aspect_ratio") or "9:16").strip()
    width, height, zoom_w, zoom_h = resolve_dimensions(aspect_ratio)

    episode_title = str(next_ep.get("episode_title") or f"{story.get('title', 'MiniMovie')} - Part {part_number}").strip()
    description = str(next_ep.get("description") or "").strip()
    tags = next_ep.get("tags") or []
    scenes = next_ep.get("scenes") or []

    print(
        f"[episode] Generating Part {part_number}/{total_parts} ({language}, {aspect_ratio} {width}x{height}): "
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

            img_path = work_dir / f"scene_{idx:02d}.jpg"
            mp3_path = work_dir / f"scene_{idx:02d}.mp3"
            mp4_path = work_dir / f"scene_{idx:02d}.mp4"

            duration = generate_voiceover_mp3(narration, language, voice_style, mp3_path)
            generate_scene_image(image_prompt, img_path, idx, base_seed + idx * 17, width, height)
            render_scene_clip(img_path, mp3_path, duration, mp4_path, width, height, zoom_w, zoom_h)
            scene_mp4s.append(mp4_path)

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
                print("[series] Story completed! Cleaning up unused character images...")
                uploader.cleanup_unused_character_images(story)
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        if output_episode.exists():
            output_episode.unlink()

    return 0


if __name__ == "__main__":
    sys.exit(main())
