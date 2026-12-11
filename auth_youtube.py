"""One-time local helper to authorize YouTube Data API v3 and print YT_REFRESH_TOKEN."""

from __future__ import annotations

import os

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main() -> None:
    print("=== MiniMovie Hub — YouTube OAuth Helper ===")
    client_id = os.environ.get("YT_CLIENT_ID", "").strip() or input("Enter YT_CLIENT_ID: ").strip()
    client_secret = os.environ.get("YT_CLIENT_SECRET", "").strip() or input("Enter YT_CLIENT_SECRET: ").strip()

    if not client_id or not client_secret:
        raise SystemExit("Both YT_CLIENT_ID and YT_CLIENT_SECRET are required.")

    client_config = {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost:8080/"],
        }
    }

    flow = InstalledAppFlow.from_client_config(client_config, scopes=SCOPES)
    print("\nOpening browser for Google/YouTube login (listening on http://localhost:8080/)...")
    creds = flow.run_local_server(port=8080, access_type="offline", prompt="consent")

    print("\n=== SUCCESS ===")
    print(f"YT_REFRESH_TOKEN={creds.refresh_token}")
    print("\nAdd YT_CLIENT_ID, YT_CLIENT_SECRET, and YT_REFRESH_TOKEN to your GitHub Repository Secrets.")


if __name__ == "__main__":
    main()
