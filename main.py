"""MiniMovie Hub Daily Episode Generator (gemini-3.5-flash-lite + Pollinations + Edge-TTS + FFmpeg)."""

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
from datetime import datetime, timezone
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

VOICE_MAP: dict[str, str] = {
    "Male Deep": "en-US-ChristopherNeural",
    "Male Young": "en-US-AndrewNeural",
    "Female Warm": "en-US-AvaNeural",
    "Female Dramatic": "en-US-EmmaNeural",
    "Narrator": "en-GB-RyanNeural",
}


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


def generate_original_series_idea(client: genai.Client) -> dict[str, Any]:
    """Generate a brand-new original 7-part sci-fi/mystery story when stories.json is empty."""
    prompt = """
You are a creative showrunner for a viral vertical short-form drama channel called MiniMovie Hub.
Create a brand-new, original 7-part sci-fi/mystery series idea suitable for gripping ~75-second daily episodes.

Return ONLY valid JSON with this exact schema:
{
  "title": "Series Title",
  "plot": "Detailed 7-part story premise, mystery hook, escalating stakes, and finale twist.",
  "require_approval": false,
  "characters": [
    {
      "name": "Character Name",
      "info": "Role, age, ethnicity, hair, distinct clothing, and personality traits",
      "voice_style": "Male Deep | Male Young | Female Warm | Female Dramatic | Narrator",
      "image_path": ""
    }
  ]
}
Include 2 to 4 memorable characters and use ONLY the allowed voice_style values.
""".strip()

    print("[gemini] stories.json is empty. Generating an original 7-part sci-fi/mystery series idea...")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.9,
        ),
    )
    idea = _extract_json_text(response.text)
    if not isinstance(idea, dict):
        raise RuntimeError("Gemini returned non-object JSON for original series idea.")
    idea.setdefault("require_approval", False)
    idea.setdefault("characters", [])
    return idea


def plan_seven_episode_series(client: genai.Client, story: dict[str, Any]) -> dict[str, Any]:
    """Use gemini-3.5-flash-lite (+ reference character photos) to lock character visuals & plan 7 episodes."""
    title = str(story.get("title") or "Untitled Mystery Series").strip()
    plot = str(story.get("plot") or "").strip()
    require_approval = bool(story.get("require_approval", False))
    characters = story.get("characters") if isinstance(story.get("characters"), list) else []

    contents: list[Any] = []
    char_lines: list[str] = []

    for idx, char in enumerate(characters, start=1):
        if not isinstance(char, dict):
            continue
        name = str(char.get("name") or f"Character {idx}").strip()
        info = str(char.get("info") or "").strip()
        voice = str(char.get("voice_style") or "Narrator").strip()
        if voice not in VOICE_MAP:
            voice = "Narrator"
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

    char_block = "\n".join(char_lines) if char_lines else "- No predefined characters; invent 2-3 consistent lead characters."

    planning_prompt = f"""
You are the lead writer, visual director, and continuity supervisor for MiniMovie Hub (vertical 9:16 short-form cinematic stories).

SERIES TITLE: {title}
STORY PLOT / SCRIPT NOTES:
{plot}

CAST & VOICE STYLES:
{char_block}

TASK:
1. Build a strict `character_bible` locking each character's exact visual identity (face structure, skin tone, age, hair color & style, signature outfit, and lighting style). If a reference photo is attached for a character, faithfully describe the person in the photo so AI image generation preserves their appearance across every scene.
2. Split the story into a complete 7-episode arc (`episodes` array with `part_number` 1 through 7).
   - Each episode should run ~75 seconds when narrated (~150-185 words total across its scenes).
   - Every episode MUST end on a tense hook or cliffhanger (with Part 7 delivering the climax/resolution).
   - Each episode MUST have 6 to 8 scenes.
   - Each scene's `image_prompt` MUST embed the EXACT locked visual description from `character_bible` for every character appearing in that scene, plus vertical 9:16 cinematic framing, lighting, and atmosphere (no text/watermarks in image).
   - Each scene's `voice_style` MUST be one of: "Male Deep", "Male Young", "Female Warm", "Female Dramatic", "Narrator".

Return ONLY valid JSON matching this exact structure:
{{
  "character_bible": {{
    "Character Name": "Locked detailed visual prompt (age, ethnicity, face, hair, signature outfit, cinematic lighting)"
  }},
  "episodes": [
    {{
      "part_number": 1,
      "episode_title": "{title} - Part 1: ...",
      "description": "Engaging social media caption & summary with hashtags.",
      "tags": ["MiniMovie", "SciFi", "Mystery", "StoryTime"],
      "posted": false,
      "scenes": [
        {{
          "narration": "Crisp 1-2 sentence narration or dialogue line (~18-28 words).",
          "voice_style": "Narrator",
          "image_prompt": "Vertical 9:16 cinematic shot, ... [exact locked visual descriptions of any characters present], moody lighting, 8k photorealistic"
        }}
      ]
    }}
  ]
}}
""".strip()

    contents.append(planning_prompt)

    print(f"[gemini] Planning 7-episode arc & character bible for '{title}'...")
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

    raw_episodes = plan.get("episodes") or []
    if not isinstance(raw_episodes, list) or len(raw_episodes) != 7:
        raise RuntimeError(f"Expected 7 episodes from Gemini, got {len(raw_episodes) if isinstance(raw_episodes, list) else 'non-list'}.")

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
            voice_style = str(scene.get("voice_style") or "Narrator").strip()
            if voice_style not in VOICE_MAP:
                voice_style = "Narrator"
            if not narration:
                narration = f"Scene {s_idx} continues the mystery."
            if not image_prompt:
                image_prompt = f"Vertical 9:16 cinematic mystery scene, dramatic lighting, photorealistic, {title}"
            clean_scenes.append(
                {
                    "narration": narration,
                    "voice_style": voice_style,
                    "image_prompt": image_prompt,
                }
            )

        tags = ep.get("tags") if isinstance(ep.get("tags"), list) else ["MiniMovie", "StoryTime", "Shorts"]
        normalized_episodes.append(
            {
                "part_number": idx,
                "episode_title": str(ep.get("episode_title") or f"{title} - Part {idx}").strip(),
                "description": str(ep.get("description") or f"{title} Part {idx}").strip(),
                "tags": [str(t).strip() for t in tags if str(t).strip()],
                "posted": False,
                "scenes": clean_scenes,
            }
        )

    return {
        "id": story.get("id") or f"series_{int(time.time())}",
        "title": title,
        "plot": plot,
        "require_approval": require_approval,
        "characters": characters,
        "character_bible": plan.get("character_bible") or {},
        "completed_parts": 0,
        "current_part": 1,
        "episodes": normalized_episodes,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _needs_new_series(current_series: Any) -> bool:
    if not isinstance(current_series, dict) or not current_series:
        return True
    episodes = current_series.get("episodes")
    if not isinstance(episodes, list) or len(episodes) == 0:
        return True
    return all(isinstance(ep, dict) and ep.get("posted") is True for ep in episodes)


async def _synthesize_edge_tts(text: str, voice: str, output_mp3: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(output_mp3))


def generate_voiceover_mp3(text: str, voice_style: str, output_mp3: Path) -> float:
    """Generate scene MP3 voiceover via edge-tts and return its duration in seconds."""
    voice = VOICE_MAP.get(voice_style, VOICE_MAP["Narrator"])
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            asyncio.run(_synthesize_edge_tts(text, voice, output_mp3))
            if output_mp3.is_file() and output_mp3.stat().st_size > 0:
                return probe_audio_duration(output_mp3)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[tts] Attempt {attempt}/3 failed ({voice}): {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"edge-tts failed after 3 attempts: {last_err}")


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


def _fit_to_vertical_1080x1920(img: Image.Image) -> Image.Image:
    """Crop/resize any image cleanly to exact 1080x1920 RGB."""
    return ImageOps.fit(img.convert("RGB"), (1080, 1920), method=Image.Resampling.LANCZOS)


def _create_fallback_scene_image(output_path: Path, scene_idx: int) -> None:
    """Generate a dark atmospheric 1080x1920 fallback frame if Pollinations is temporarily unreachable."""
    img = Image.new("RGB", (1080, 1920), (12, 14, 24))
    draw = ImageDraw.Draw(img)
    for y in range(0, 1920, 4):
        tone = int(12 + (y / 1920) * 24)
        draw.line([(0, y), (1080, y)], fill=(tone, tone + 2, tone + 14), width=4)
    draw.ellipse([(240, 620), (840, 1220)], outline=(79, 70, 229), width=4)
    draw.text((480, 910), f"SCENE {scene_idx}", fill=(199, 210, 254))
    img.save(output_path, format="JPEG", quality=92)


def generate_scene_image(prompt: str, output_path: Path, scene_idx: int, seed: int) -> None:
    """Fetch a 1080x1920 vertical image from Pollinations AI with retries and Pillow fallback."""
    clean_prompt = re.sub(r"\s+", " ", prompt).strip()
    short_prompt = clean_prompt[:420]

    candidate_urls = [
        f"https://image.pollinations.ai/prompt/{urllib.parse.quote(clean_prompt, safe='')}?width=1080&height=1920&nologo=true&seed={seed}",
        f"https://pollinations.ai/p/{urllib.parse.quote(clean_prompt, safe='')}?width=1080&height=1920&nologo=true",
        f"https://image.pollinations.ai/prompt/{urllib.parse.quote(short_prompt, safe='')}?width=1080&height=1920&nologo=true&seed={seed + 1}",
        f"https://pollinations.ai/p/{urllib.parse.quote(short_prompt, safe='')}?width=1080&height=1920&nologo=true",
    ]

    for idx, url in enumerate(candidate_urls, start=1):
        try:
            print(f"[pollinations] Scene {scene_idx} image attempt {idx}/{len(candidate_urls)}...")
            resp = requests.get(
                url,
                headers={"User-Agent": "MiniMovieHub/1.0"},
                timeout=90,
            )
            if resp.status_code == 200 and resp.content:
                with Image.open(io.BytesIO(resp.content)) as img:
                    final_img = _fit_to_vertical_1080x1920(img)
                    final_img.save(output_path, format="JPEG", quality=92)
                return
            print(f"[pollinations] HTTP {resp.status_code} on attempt {idx}.")
        except Exception as exc:  # noqa: BLE001
            print(f"[pollinations] Attempt {idx} error: {exc}")
        time.sleep(3 * idx)

    print(f"[pollinations] All attempts failed for scene {scene_idx}; using fallback frame.")
    _create_fallback_scene_image(output_path, scene_idx)


def render_scene_clip(image_path: Path, audio_path: Path, duration_sec: float, output_mp4: Path) -> None:
    """Render one scene MP4 with smooth slow zoom-in (zoompan) matching its audio duration."""
    fps = 30
    clip_duration = duration_sec + 0.25
    total_frames = max(int(round(clip_duration * fps)), 45)

    vf_filter = (
        "scale=2160:3840:force_original_aspect_ratio=increase,"
        "crop=2160:3840,"
        f"zoompan=z='min(zoom+0.0008,1.15)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={total_frames}:s=1080x1920:fps={fps},"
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
    upload_url_template = release["upload_url"]
    upload_base = upload_url_template.split("{", 1)[0]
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
    current_series = uploader.load_json("current_series.json", {})

    if not isinstance(stories, list):
        stories = []

    client = get_gemini_client()

    # 1. Check Active Series / Pop next story or invent original series
    if _needs_new_series(current_series):
        if stories:
            next_story = stories.pop(0)
            uploader.save_json("stories.json", stories)
            print(f"[series] Popped next story from stories.json: '{next_story.get('title', 'Untitled')}'")
        else:
            next_story = generate_original_series_idea(client)

        current_series = plan_seven_episode_series(client, next_story)
        uploader.save_json("current_series.json", current_series)
        print(f"[series] Saved 7-episode plan to current_series.json.")

    # 2. Pick next unposted episode
    episodes = current_series.get("episodes", [])
    next_ep = next((ep for ep in episodes if isinstance(ep, dict) and not ep.get("posted", False)), None)
    if not next_ep:
        print("[series] No unposted episodes remain.")
        return 0

    part_number = int(next_ep.get("part_number", 1))
    episode_title = str(next_ep.get("episode_title") or f"{current_series.get('title', 'MiniMovie')} - Part {part_number}").strip()
    description = str(next_ep.get("description") or "").strip()
    tags = next_ep.get("tags") or []
    scenes = next_ep.get("scenes") or []

    print(f"[episode] Generating Part {part_number}/7: '{episode_title}' ({len(scenes)} scenes)...")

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
            voice_style = str(scene.get("voice_style") or "Narrator").strip()
            image_prompt = str(scene.get("image_prompt") or "").strip()

            img_path = work_dir / f"scene_{idx:02d}.jpg"
            mp3_path = work_dir / f"scene_{idx:02d}.mp3"
            mp4_path = work_dir / f"scene_{idx:02d}.mp4"

            duration = generate_voiceover_mp3(narration, voice_style, mp3_path)
            generate_scene_image(image_prompt, img_path, idx, base_seed + idx * 17)
            render_scene_clip(img_path, mp3_path, duration, mp4_path)
            scene_mp4s.append(mp4_path)

        concatenate_scenes(scene_mp4s, output_episode, work_dir)
        print(f"[render] Built {output_episode} ({output_episode.stat().st_size} bytes).")

        # 3. Approval Check
        approval_mode = str(config.get("approval_mode", "per_story")).strip().lower()
        require_story_approval = bool(current_series.get("require_approval", False))
        needs_approval = (approval_mode in ("all", "require_all")) or (
            approval_mode == "per_story" and require_story_approval
        )

        if needs_approval:
            print(f"[approval] Approval required (mode={approval_mode}, story_flag={require_story_approval}). Staging release...")
            release_info = upload_pending_release(output_episode, episode_title, part_number)
            pending_payload = {
                "series_title": current_series.get("title", ""),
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
            current_series["current_part"] = part_number
            uploader.save_json("current_series.json", current_series)
            print("[approval] Saved pending_video.json. Exiting without posting until approved.")
        else:
            print(f"[publish] Auto-publish enabled (mode={approval_mode}). Uploading to social channels...")
            uploader.upload_to_socials(output_episode, episode_title, description, tags)
            current_series, all_posted = uploader.mark_episode_posted(current_series, part_number)
            uploader.save_json("current_series.json", current_series)
            print(f"[series] Marked Part {part_number} posted=True ({current_series.get('completed_parts')}/7).")
            if all_posted:
                print("[series] Part 7 finished! Cleaning up unused character images...")
                uploader.cleanup_unused_character_images(current_series)
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        if output_episode.exists():
            output_episode.unlink()

    return 0


if __name__ == "__main__":
    sys.exit(main())
