"""One-time local helper to authorize TikTok Content Posting API v2 (video.upload) and print TIKTOK_REFRESH_TOKEN."""

from __future__ import annotations

import base64
import hashlib
import http.server
import os
import secrets
import urllib.parse
import webbrowser

import requests

AUTHORIZE_URL = "https://www.tiktok.com/v2/auth/authorize/"
TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
DEFAULT_REDIRECT_URI = "http://localhost:8085/callback/"


def _generate_pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return verifier, challenge


def main() -> None:
    print("=== MiniMovie Hub — TikTok OAuth Helper ===")
    client_key = os.environ.get("TIKTOK_CLIENT_KEY", "").strip() or input("Enter TIKTOK_CLIENT_KEY: ").strip()
    client_secret = os.environ.get("TIKTOK_CLIENT_SECRET", "").strip() or input("Enter TIKTOK_CLIENT_SECRET: ").strip()
    redirect_uri = (
        os.environ.get("TIKTOK_REDIRECT_URI", "").strip()
        or input(f"Redirect URI [{DEFAULT_REDIRECT_URI}]: ").strip()
        or DEFAULT_REDIRECT_URI
    )

    if not client_key or not client_secret:
        raise SystemExit("Both TIKTOK_CLIENT_KEY and TIKTOK_CLIENT_SECRET are required.")

    parsed = urllib.parse.urlparse(redirect_uri)
    host = parsed.hostname or "localhost"
    port = parsed.port or 8085

    state = secrets.token_urlsafe(24)
    code_verifier, code_challenge = _generate_pkce()

    params = {
        "client_key": client_key,
        "scope": "video.upload",
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    auth_url = f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"

    captured: dict[str, str] = {}

    class CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            captured["code"] = (query.get("code") or [""])[0]
            captured["state"] = (query.get("state") or [""])[0]
            captured["error"] = (query.get("error") or [""])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                b"<html><body style='font-family:sans-serif;background:#09090b;color:#fff;padding:2rem;'>"
                b"<h2>TikTok authorization received.</h2><p>You can close this tab and return to your terminal.</p>"
                b"</body></html>"
            )

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer((host, port), CallbackHandler)
    print(f"\nOpening browser for TikTok login (listening on {redirect_uri})...")
    print(f"If the browser does not open automatically, visit:\n{auth_url}\n")
    webbrowser.open(auth_url)

    while not captured:
        server.handle_request()
    server.server_close()

    if captured.get("error"):
        raise SystemExit(f"TikTok returned error: {captured['error']}")
    if captured.get("state") != state:
        raise SystemExit("OAuth state mismatch. Aborting.")
    auth_code = captured.get("code", "")
    if not auth_code:
        raise SystemExit("No authorization code received.")

    token_resp = requests.post(
        TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "client_key": client_key,
            "client_secret": client_secret,
            "code": auth_code,
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        },
        timeout=30,
    )
    if token_resp.status_code != 200:
        raise SystemExit(f"Failed exchanging TikTok code ({token_resp.status_code}): {token_resp.text}")

    token_json = token_resp.json()
    refresh_token = token_json.get("refresh_token", "")
    if not refresh_token:
        raise SystemExit(f"Token response missing refresh_token: {token_json}")

    print("\n=== SUCCESS ===")
    print(f"TIKTOK_REFRESH_TOKEN={refresh_token}")
    print("\nAdd TIKTOK_CLIENT_KEY, TIKTOK_CLIENT_SECRET, and TIKTOK_REFRESH_TOKEN to your GitHub Repository Secrets.")


if __name__ == "__main__":
    main()
