"""YouTube & TikTok uploader, approved video publisher, and shared repository helpers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

ROOT_DIR = Path(__file__).resolve().parent
GITHUB_API_VERSION = "2022-11-28"
YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
YOUTUBE_TOKEN_URI = "https://oauth2.googleapis.com/token"
TIKTOK_TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_INBOX_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"


def load_json(path: str | Path, default: Any) -> Any:
    """Load JSON from a path relative to ROOT_DIR (or absolute), returning default if missing/empty."""
    target = Path(path)
    if not target.is_absolute():
        target = ROOT_DIR / target
    if not target.exists():
        return json.loads(json.dumps(default))
    raw = target.read_text(encoding="utf-8").strip()
    if not raw:
        return json.loads(json.dumps(default))
    return json.loads(raw)


def save_json(path: str | Path, data: Any) -> Path:
    """Write JSON cleanly with UTF-8, 2-space indentation, and trailing newline."""
    target = Path(path)
    if not target.is_absolute():
        target = ROOT_DIR / target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def _normalize_rel_path(raw_path: str) -> str:
    return str(raw_path or "").strip().replace("\\", "/").lstrip("/")


def cleanup_unused_character_images(series_data: dict[str, Any]) -> list[str]:
    """Delete assets/characters/ images from series_data that are not in cast_library.json or stories.json."""
    cast_library = load_json("cast_library.json", [])
    stories = load_json("stories.json", [])

    protected: set[str] = set()
    if isinstance(cast_library, list):
        for member in cast_library:
            if isinstance(member, dict) and member.get("image_path"):
                protected.add(_normalize_rel_path(member["image_path"]))

    if isinstance(stories, list):
        for story in stories:
            if not isinstance(story, dict):
                continue
            for char in story.get("characters", []) or []:
                if isinstance(char, dict) and char.get("image_path"):
                    protected.add(_normalize_rel_path(char["image_path"]))

    deleted: list[str] = []
    seen: set[str] = set()
    for char in (series_data or {}).get("characters", []) or []:
        if not isinstance(char, dict):
            continue
        rel_path = _normalize_rel_path(char.get("image_path", ""))
        if not rel_path or rel_path in seen:
            continue
        seen.add(rel_path)

        if not rel_path.startswith("assets/characters/"):
            continue
        if rel_path in protected:
            print(f"[cleanup] Preserving protected library/queued image: {rel_path}")
            continue

        disk_path = ROOT_DIR / rel_path
        if disk_path.is_file():
            disk_path.unlink()
            deleted.append(rel_path)
            print(f"[cleanup] Deleted unused character image: {rel_path}")

    return deleted


def github_headers(token: str, accept: str = "application/vnd.github+json") -> dict[str, str]:
    """Return standard GitHub REST API headers."""
    return {
        "Authorization": f"Bearer {token}",
        "Accept": accept,
        "X-GitHub-Api-Version": GITHUB_API_VERSION,
    }


def delete_github_release_by_tag(repo: str, token: str, tag: str = "pending-approval") -> None:
    """Delete an existing GitHub Release and its git tag ref if present."""
    if not repo or not token:
        print("[github] Skipping release cleanup (missing GITHUB_REPOSITORY or GITHUB_TOKEN).")
        return

    tag_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    resp = requests.get(tag_url, headers=github_headers(token), timeout=30)
    if resp.status_code == 200:
        release_id = resp.json().get("id")
        if release_id:
            del_rel = requests.delete(
                f"https://api.github.com/repos/{repo}/releases/{release_id}",
                headers=github_headers(token),
                timeout=30,
            )
            if del_rel.status_code not in (200, 204, 404):
                raise RuntimeError(f"Failed to delete release {release_id}: {del_rel.status_code} {del_rel.text}")
            print(f"[github] Deleted existing release '{tag}' (id={release_id}).")
    elif resp.status_code != 404:
        raise RuntimeError(f"Failed checking release tag '{tag}': {resp.status_code} {resp.text}")

    ref_url = f"https://api.github.com/repos/{repo}/git/refs/tags/{tag}"
    del_ref = requests.delete(ref_url, headers=github_headers(token), timeout=30)
    if del_ref.status_code in (200, 204):
        print(f"[github] Deleted tag ref '{tag}'.")
    elif del_ref.status_code not in (404, 422):
        print(f"[github] Warning deleting tag ref '{tag}': {del_ref.status_code} {del_ref.text}")


def _sanitize_youtube_tags(tags: list[str] | str | None) -> list[str]:
    """Normalize and cap YouTube tags safely under YouTube's 500-character limit."""
    if isinstance(tags, str):
        raw_list = [t.strip().lstrip("#") for t in tags.split(",") if t.strip()]
    elif isinstance(tags, list):
        raw_list = [str(t).strip().lstrip("#") for t in tags if str(t).strip()]
    else:
        raw_list = []

    cleaned: list[str] = []
    total_len = 0
    for tag in raw_list:
        tag = tag[:30].strip()
        if not tag or tag in cleaned:
            continue
        cost = len(tag) + (3 if " " in tag else 1)
        if total_len + cost > 450:
            break
        cleaned.append(tag)
        total_len += cost
    return cleaned


def upload_to_youtube(
    video_path: str | Path,
    title: str,
    description: str,
    tags: list[str] | str | None = None,
) -> str:
    """Upload a video to YouTube as private (categoryId=24) using OAuth refresh token credentials."""
    client_id = os.environ.get("YT_CLIENT_ID", "").strip()
    client_secret = os.environ.get("YT_CLIENT_SECRET", "").strip()
    refresh_token = os.environ.get("YT_REFRESH_TOKEN", "").strip()
    if not client_id or not client_secret or not refresh_token:
        raise RuntimeError("Missing YouTube secrets: YT_CLIENT_ID, YT_CLIENT_SECRET, and YT_REFRESH_TOKEN are required.")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri=YOUTUBE_TOKEN_URI,
        client_id=client_id,
        client_secret=client_secret,
        scopes=[YOUTUBE_UPLOAD_SCOPE],
    )
    creds.refresh(Request())

    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    clean_title = (title or "MiniMovie Episode").strip()[:100]
    clean_desc = (description or "").strip()[:5000]
    clean_tags = _sanitize_youtube_tags(tags)

    body = {
        "snippet": {
            "title": clean_title,
            "description": clean_desc,
            "tags": clean_tags,
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        str(video_path),
        chunksize=8 * 1024 * 1024,
        resumable=True,
        mimetype="video/mp4",
    )

    print(f"[youtube] Uploading '{clean_title}' from {video_path}...")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            print(f"[youtube] Upload progress: {pct}%")

    video_id = response.get("id", "")
    print(f"[youtube] Upload complete. Video ID: {video_id}")
    return video_id


def upload_to_tiktok(
    video_path: str | Path,
    title: str,
    description: str,
    tags: list[str] | str | None = None,
) -> dict[str, Any]:
    """Upload a video to TikTok Inbox Drafts via Content Posting API v2, or skip gracefully if unconfigured."""
    del title, description, tags  # Inbox draft endpoint accepts video file binary; caption is edited in TikTok app.
    refresh_token = os.environ.get("TIKTOK_REFRESH_TOKEN", "").strip()
    if not refresh_token:
        print("[tiktok] TIKTOK_REFRESH_TOKEN is not set. Skipping TikTok upload gracefully.")
        return {"skipped": True, "reason": "TIKTOK_REFRESH_TOKEN not set"}

    client_key = os.environ.get("TIKTOK_CLIENT_KEY", "").strip()
    client_secret = os.environ.get("TIKTOK_CLIENT_SECRET", "").strip()
    if not client_key or not client_secret:
        print("[tiktok] TIKTOK_CLIENT_KEY or TIKTOK_CLIENT_SECRET missing. Skipping TikTok upload gracefully.")
        return {"skipped": True, "reason": "TIKTOK_CLIENT_KEY/SECRET not set"}

    # 1. Refresh OAuth2 access token
    token_resp = requests.post(
        TIKTOK_TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "client_key": client_key,
            "client_secret": client_secret,
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
        timeout=30,
    )
    if token_resp.status_code != 200:
        raise RuntimeError(f"TikTok token refresh failed ({token_resp.status_code}): {token_resp.text}")
    token_json = token_resp.json()
    access_token = token_json.get("access_token")
    if not access_token:
        raise RuntimeError(f"TikTok token response missing access_token: {token_json}")

    # 2. Compute chunk sizing per TikTok Content Posting API v2 rules
    video_file = Path(video_path)
    file_size = video_file.stat().st_size
    if file_size == 0:
        raise RuntimeError(f"Video file is empty: {video_path}")

    max_single_chunk = 64 * 1024 * 1024
    if file_size <= max_single_chunk:
        chunk_size = file_size
        total_chunk_count = 1
    else:
        chunk_size = 10 * 1024 * 1024
        total_chunk_count = max(1, file_size // chunk_size)

    # 3. Initialize Inbox Draft (video.upload)
    init_resp = requests.post(
        TIKTOK_INBOX_INIT_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        },
        json={
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": file_size,
                "chunk_size": chunk_size,
                "total_chunk_count": total_chunk_count,
            }
        },
        timeout=30,
    )
    if init_resp.status_code != 200:
        raise RuntimeError(f"TikTok inbox init failed ({init_resp.status_code}): {init_resp.text}")

    init_json = init_resp.json()
    err_info = init_json.get("error", {})
    if err_info and err_info.get("code") not in (None, "ok"):
        raise RuntimeError(f"TikTok inbox init error: {init_json}")

    data = init_json.get("data", {})
    upload_url = data.get("upload_url")
    publish_id = data.get("publish_id", "")
    if not upload_url:
        raise RuntimeError(f"TikTok init missing upload_url: {init_json}")

    # 4. Stream chunks
    print(f"[tiktok] Uploading {file_size} bytes in {total_chunk_count} chunk(s) to Inbox Drafts...")
    with video_file.open("rb") as fh:
        for idx in range(total_chunk_count):
            start = idx * chunk_size
            if idx == total_chunk_count - 1:
                bytes_to_read = file_size - start
            else:
                bytes_to_read = chunk_size
            chunk = fh.read(bytes_to_read)
            end = start + len(chunk) - 1

            put_resp = requests.put(
                upload_url,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                },
                data=chunk,
                timeout=300,
            )
            if put_resp.status_code not in (200, 201, 206):
                raise RuntimeError(f"TikTok chunk {idx + 1} upload failed ({put_resp.status_code}): {put_resp.text}")

    print(f"[tiktok] Upload complete (publish_id={publish_id}).")
    return {"skipped": False, "publish_id": publish_id}


def upload_to_socials(
    video_path: str | Path,
    title: str,
    description: str,
    tags: list[str] | str | None = None,
) -> dict[str, Any]:
    """Upload video_path to YouTube and (if configured) TikTok."""
    youtube_id = upload_to_youtube(video_path, title, description, tags)
    tiktok_res = upload_to_tiktok(video_path, title, description, tags)
    return {"youtube_id": youtube_id, "tiktok": tiktok_res}


def _download_pending_video(pending: dict[str, Any], dest_path: Path, gh_token: str) -> None:
    """Download pending release video via GitHub asset API URL (supports private repos) or browser URL."""
    asset_api_url = str(pending.get("asset_api_url", "")).strip()
    video_url = str(pending.get("video_url") or pending.get("url") or "").strip()

    attempts: list[tuple[str, dict[str, str]]] = []
    if asset_api_url and gh_token:
        attempts.append((asset_api_url, github_headers(gh_token, accept="application/octet-stream")))
    if video_url:
        headers = {"Authorization": f"Bearer {gh_token}"} if gh_token else {}
        attempts.append((video_url, headers))

    if not attempts:
        raise RuntimeError("pending_video.json has no asset_api_url or video_url to download.")

    last_err: Exception | None = None
    for url, headers in attempts:
        try:
            print(f"[publish] Downloading pending video from {url}...")
            with requests.get(url, headers=headers, stream=True, timeout=300, allow_redirects=True) as resp:
                resp.raise_for_status()
                with dest_path.open("wb") as out:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out.write(chunk)
            if dest_path.stat().st_size > 0:
                return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[publish] Download attempt failed: {exc}")

    raise RuntimeError(f"Failed to download pending video: {last_err}")


def mark_episode_posted(current_series: dict[str, Any], part_number: int | None) -> tuple[dict[str, Any], bool]:
    """Mark matching episode posted=True and update dashboard progress fields."""
    episodes = current_series.get("episodes", [])
    if not isinstance(episodes, list):
        return current_series, False

    matched = False
    for ep in episodes:
        if not isinstance(ep, dict):
            continue
        if part_number is not None and ep.get("part_number") == part_number:
            ep["posted"] = True
            matched = True
            break

    if not matched:
        for ep in episodes:
            if isinstance(ep, dict) and not ep.get("posted", False):
                ep["posted"] = True
                break

    completed = sum(1 for ep in episodes if isinstance(ep, dict) and ep.get("posted") is True)
    next_ep = next((ep for ep in episodes if isinstance(ep, dict) and not ep.get("posted", False)), None)
    current_series["completed_parts"] = completed
    current_series["current_part"] = next_ep.get("part_number", 7) if next_ep else 7

    all_posted = len(episodes) > 0 and all(isinstance(ep, dict) and ep.get("posted") is True for ep in episodes)
    return current_series, all_posted


def publish_approved_video() -> None:
    """Download approved pending video, publish to socials, update state JSONs, and delete release."""
    pending = load_json("pending_video.json", {})
    if not isinstance(pending, dict) or not pending:
        print("[publish] pending_video.json is empty. Nothing to publish.")
        return

    title = str(pending.get("title") or "MiniMovie Episode").strip()
    description = str(pending.get("description") or "").strip()
    tags = pending.get("tags") or []
    part_number = pending.get("part_number")
    release_tag = str(pending.get("release_tag") or "pending-approval").strip()

    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    gh_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()

    tmp_video = ROOT_DIR / "pending_episode.mp4"
    try:
        _download_pending_video(pending, tmp_video, gh_token)
        upload_to_socials(tmp_video, title, description, tags)
    finally:
        if tmp_video.exists():
            tmp_video.unlink()

    current_series = load_json("current_series.json", {})
    if isinstance(current_series, dict) and current_series:
        current_series, all_posted = mark_episode_posted(current_series, part_number)
        save_json("current_series.json", current_series)
        print(f"[publish] Updated current_series.json (completed_parts={current_series.get('completed_parts')}/7).")
        if all_posted:
            print("[publish] All 7 parts posted! Cleaning up unused character images...")
            cleanup_unused_character_images(current_series)

    save_json("pending_video.json", {})
    print("[publish] Reset pending_video.json to {}.")

    delete_github_release_by_tag(gh_repo, gh_token, tag=release_tag)


def main() -> int:
    parser = argparse.ArgumentParser(description="MiniMovie Hub YouTube & TikTok Uploader")
    parser.add_argument(
        "--publish-approved",
        action="store_true",
        help="Publish the approved video listed in pending_video.json and clean up release state.",
    )
    args = parser.parse_args()

    if args.publish_approved:
        publish_approved_video()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
