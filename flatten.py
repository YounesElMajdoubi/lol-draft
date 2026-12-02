"""Turn the raw match JSON files into three clean Parquet tables.

    matches.parquet       one row per match   (patch, date, duration, seed rank...)
    participants.parquet  one row per player  (match, team, role, champion, win)
    bans.parquet          one row per ban     (match, team, pick turn, champion)

Remakes (< 5 min) and early surrenders are dropped. Matches where a role is
missing are kept but flagged with roles_complete = false.

    python flatten.py                 # all platforms under data/raw
    python flatten.py --data-dir data
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROLE_NAMES = {"TOP": "TOP", "JUNGLE": "JUNGLE", "MIDDLE": "MID", "BOTTOM": "BOT", "UTILITY": "SUPPORT"}
MIN_DURATION_S = 300
TIER_ORDER = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND",
              "MASTER", "GRANDMASTER", "CHALLENGER"]


def load_seed_index(data_dir: Path) -> dict[str, tuple[str, str]]:
    """match_id -> (seed_tier, seed_division) from the crawler's index files."""
    index = {}
    for path in (data_dir / "state").glob("*/match_index.csv"):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                index.setdefault(row["match_id"], (row["seed_tier"], row["seed_division"]))
    return index


def patch_of(game_version: str) -> str:
    parts = (game_version or "").split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else "unknown"


def flatten(data_dir: Path) -> dict[str, int]:
    seed_index = load_seed_index(data_dir)
    matches, participants, bans = [], [], []
    champ_names: dict[int, str] = {}
    skipped = {"not_ranked_solo": 0, "remake": 0, "early_surrender": 0, "unreadable": 0}

    files = sorted((data_dir / "raw").glob("*/*.json.gz"))
    for path in files:
        platform = path.parent.name
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                data = json.load(f)
            info, match_id = data["info"], data["metadata"]["matchId"]
        except (OSError, ValueError, KeyError):
            skipped["unreadable"] += 1
            continue

        if info.get("queueId") != 420:
            skipped["not_ranked_solo"] += 1
            continue
        if info.get("gameDuration", 0) < MIN_DURATION_S:
            skipped["remake"] += 1
            continue
        parts = info.get("participants", [])
        if any(p.get("gameEndedInEarlySurrender") for p in parts):
            skipped["early_surrender"] += 1
            continue

        patch = patch_of(info.get("gameVersion", ""))
        roles = [ROLE_NAMES.get(p.get("teamPosition", ""), "") for p in parts]
        roles_complete = len(parts) == 10 and all(roles) and \
            all(sorted(r for p, r in zip(parts, roles) if p["teamId"] == t) ==
                sorted(ROLE_NAMES.values()) for t in (100, 200))
        seed_tier, seed_div = seed_index.get(match_id, ("", ""))

        matches.append({
            "match_id": match_id,
            "platform": platform,
            "patch": patch,
            "game_start": datetime.fromtimestamp(info.get("gameCreation", 0) / 1000, tz=timezone.utc),
            "duration_s": int(info.get("gameDuration", 0)),
            "roles_complete": roles_complete,
            "seed_tier": seed_tier,
            "seed_tier_rank": TIER_ORDER.index(seed_tier) if seed_tier in TIER_ORDER else None,
            "seed_division": seed_div,
        })
        for p, role in zip(parts, roles):
            champ_names[p["championId"]] = p["championName"]
            participants.append({
                "match_id": match_id,
                "patch": patch,
                "team_id": p["teamId"],
                "side": "blue" if p["teamId"] == 100 else "red",
                "role": role,
                "champion": p["championName"],
                "champion_id": p["championId"],
                "win": bool(p["win"]),
                "puuid": p["puuid"],
            })
        for team in info.get("teams", []):
            for b in team.get("bans", []):
                if b.get("championId", -1) > 0:  # -1 = no ban
                    bans.append({
                        "match_id": match_id,
                        "patch": patch,
                        "team_id": team["teamId"],
                        "pick_turn": b.get("pickTurn"),
                        "champion_id": b["championId"],
                    })

    if not matches:
        print(f"Read {len(files)} files, no usable match. Run crawl.py first (and check it saved matches).")
        print("Skipped: " + ", ".join(f"{k}={v}" for k, v in skipped.items()))
        return {"matches": 0, "participants": 0, "bans": 0, **skipped}

    out = data_dir / "parquet"
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(matches).write_parquet(out / "matches.parquet")
    pl.DataFrame(participants).write_parquet(out / "participants.parquet")
    bans_df = pl.DataFrame(bans, schema={"match_id": pl.Utf8, "patch": pl.Utf8, "team_id": pl.Int64,
                                         "pick_turn": pl.Int64, "champion_id": pl.Int64})
    names = pl.DataFrame({"champion_id": list(champ_names), "champion": list(champ_names.values())},
                         schema={"champion_id": pl.Int64, "champion": pl.Utf8})
    bans_df.join(names, on="champion_id", how="left").write_parquet(out / "bans.parquet")

    print(f"Read {len(files)} files")
    print(f"Kept {len(matches)} matches, {len(participants)} participant rows, {len(bans)} bans")
    print("Skipped: " + ", ".join(f"{k}={v}" for k, v in skipped.items()))
    if matches:
        mdf = pl.DataFrame(matches)
        print("\nMatches per patch:")
        print(mdf.group_by("patch").len().sort("patch"))
        print(f"\nRoles complete: {mdf['roles_complete'].mean():.1%} of matches")
    print(f"\nWrote {out}/matches.parquet, participants.parquet, bans.parquet")
    return {"matches": len(matches), "participants": len(participants), "bans": len(bans), **skipped}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    flatten(Path(ap.parse_args().data_dir))
