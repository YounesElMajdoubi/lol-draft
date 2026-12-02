"""Your champion pool, from your own ranked games.

Looks up your Riot ID, reads your recent ranked solo/duo games (reusing the
crawler's saved matches when possible) and your champion mastery, then saves a
small profile used by the draft page.

    python mypool.py --riot-id "Name#TAG"
    python mypool.py --riot-id "Name#TAG" --platform euw1 --games 100

Your games are used to filter and inform suggestions, not to re-rank them:
a personal win rate over a handful of games is mostly noise.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from flatten import ROLE_NAMES
from riot_client import KeyExpiredError, RiotAPIError, RiotClient


def profile_path(data_dir: str | Path, platform: str) -> Path:
    return Path(data_dir) / "me" / f"profile_{platform}.json"


def load_profile(data_dir: str | Path, platform: str = "euw1") -> dict | None:
    path = profile_path(data_dir, platform)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _cached_match(data_dir: Path, platform: str, match_id: str) -> dict | None:
    path = data_dir / "raw" / platform / f"{match_id}.json.gz"
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _champion_names(data_dir: Path) -> dict[int, str]:
    """championId -> API name, from the flattened data (no extra request)."""
    path = data_dir / "parquet" / "participants.parquet"
    if not path.exists():
        return {}
    import duckdb
    rows = duckdb.sql(f"SELECT DISTINCT champion_id, champion FROM read_parquet('{path}')").fetchall()
    return {int(i): c for i, c in rows}


def fetch_profile(client: RiotClient, riot_id: str, data_dir: str | Path, games: int = 50,
                  progress=None) -> dict:
    """Build and save the profile. `progress(done, total)` is called while games load."""
    data_dir = Path(data_dir)
    name, sep, tag = riot_id.partition("#")
    if not sep or not name.strip() or not tag.strip():
        raise ValueError("Riot ID must look like Name#TAG (the tag is shown under your name in the client).")
    account = client.account_by_riot_id(name, tag)
    if not account:
        raise ValueError(f"No account found for {riot_id} on this region.")
    puuid = account["puuid"]

    ids = []
    while len(ids) < games:
        batch = client.match_ids(puuid, count=min(100, games - len(ids)), start=len(ids))
        if not batch:
            break
        ids.extend(batch)

    stats: dict[tuple[str, str], dict] = {}
    names: dict[int, str] = {}
    for i, mid in enumerate(ids, 1):
        match = _cached_match(data_dir, client.platform, mid) or client.match(mid)
        if progress:
            progress(i, len(ids))
        info = (match or {}).get("info", {})
        if info.get("queueId") != 420 or info.get("gameDuration", 0) < 300:
            continue
        me = next((p for p in info.get("participants", []) if p.get("puuid") == puuid), None)
        if not me:
            continue
        champ, role = me["championName"], ROLE_NAMES.get(me.get("teamPosition", ""), "")
        names[me["championId"]] = champ
        if not role:
            continue
        s = stats.setdefault((champ, role), {"champion": champ, "role": role, "games": 0, "wins": 0,
                                             "last_played": 0})
        s["games"] += 1
        s["wins"] += int(bool(me.get("win")))
        s["last_played"] = max(s["last_played"], int(info.get("gameCreation", 0)))

    mastery = {}
    try:
        id_to_name = {**_champion_names(data_dir), **names}
        for m in client.champion_masteries(puuid):
            champ = id_to_name.get(int(m.get("championId", -1)))
            if champ:
                mastery[champ] = int(m.get("championPoints", 0))
    except (KeyExpiredError, RiotAPIError):
        pass  # mastery is a bonus; the profile still works without it

    profile = {
        "riot_id": f"{account.get('gameName', name)}#{account.get('tagLine', tag)}",
        "puuid": puuid,
        "platform": client.platform,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "games_read": len(ids),
        "champions": sorted(stats.values(), key=lambda s: (-s["games"], s["champion"])),
        "mastery": mastery,
    }
    path = profile_path(data_dir, client.platform)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=1))
    return profile


def pool_for_role(profile: dict | None, role: str, min_games: int = 1) -> dict[str, dict]:
    """champion -> {games, wins} for one role."""
    if not profile:
        return {}
    return {c["champion"]: c for c in profile.get("champions", [])
            if c["role"] == role and c["games"] >= min_games}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--riot-id", required=True, help='Your Riot ID, e.g. "Name#EUW"')
    ap.add_argument("--platform", default="euw1")
    ap.add_argument("--games", type=int, default=50, help="Recent ranked games to read (default 50)")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args(argv)

    load_dotenv()
    try:
        client = RiotClient(os.getenv("RIOT_API_KEY", ""), args.platform)
        profile = fetch_profile(client, args.riot_id, args.data_dir, args.games,
                                progress=lambda i, n: print(f"\r  reading games {i}/{n}", end="", flush=True))
    except (ValueError, KeyExpiredError, RiotAPIError) as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    print(f"\n\n{profile['riot_id']}: {profile['games_read']} recent ranked games read\n")
    print(f"{'role':<8} {'champion':<14} {'games':>5} {'wins':>5} {'mastery':>9}")
    for c in sorted(profile["champions"], key=lambda c: (c["role"], -c["games"])):
        m = profile["mastery"].get(c["champion"])
        print(f"{c['role']:<8} {c['champion']:<14} {c['games']:>5} {c['wins']:>5} "
              f"{(f'{m // 1000}k' if m else '-'):>9}")
    print(f"\nSaved to {profile_path(args.data_dir, args.platform)}. The draft page picks it up automatically.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
