"""Check that the Riot API key in .env is well formed and accepted by Riot.

    python check_key.py              # tests against euw1
    python check_key.py --platform kr
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import httpx
from dotenv import dotenv_values

KEY_PATTERN = re.compile(r"^RGAPI-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="euw1")
    ap.add_argument("--env-file", default=".env")
    args = ap.parse_args(argv)

    env = Path(args.env_file)
    if not env.exists():
        print(f"✗ No {env} file here ({Path.cwd()}). Create it with: cp .env.example .env")
        return 1
    raw = dotenv_values(env).get("RIOT_API_KEY")
    if raw is None:
        print(f"✗ {env} has no RIOT_API_KEY line. It should look like: RIOT_API_KEY=RGAPI-...")
        return 1

    key = raw.strip().strip('"').strip("'").strip()
    masked = key[:10] + "…" + key[-4:] if len(key) > 14 else key
    print(f"Key read from {env}: {masked}  ({len(key)} characters)")

    if raw != key:
        print("! The key has spaces or quotes around it. They're ignored, but you can remove them.")
    if "xxxx" in key:
        print("✗ This is still the example value from .env.example. Paste your real key.")
        return 1
    if not KEY_PATTERN.match(key):
        print("✗ The key doesn't look like a Riot key (expected RGAPI- followed by 36 characters, "
              "42 in total). Copy it again from developer.riotgames.com.")
        return 1
    print("✓ Format looks right")

    url = f"https://{args.platform}.api.riotgames.com/lol/status/v4/platform-data"
    try:
        r = httpx.get(url, headers={"X-Riot-Token": key}, timeout=15)
    except httpx.HTTPError as e:
        print(f"✗ Couldn't reach Riot's servers: {e}")
        return 1

    if r.status_code == 200:
        print(f"✓ Riot accepts the key ({args.platform}). You can run crawl.py.")
        return 0
    if r.status_code in (401, 403):
        print(f"✗ Riot rejects the key (HTTP {r.status_code}). It has most likely expired: dev keys last "
              "24h. On developer.riotgames.com click 'Regenerate API Key', copy the NEW key into .env, "
              "save, and run this check again.")
        return 1
    print(f"? Unexpected answer from Riot: HTTP {r.status_code} {r.text[:200]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
