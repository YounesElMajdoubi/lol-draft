"""Crawl ranked solo/duo matches from the Riot API.

Seeds players from the ranked ladders, lists their recent ranked games,
and saves each new match as gzipped JSON. Safe to stop and restart at any
time: finished players and saved matches are skipped on the next run.

Examples
    python crawl.py --platform euw1 --max-matches 10000
    python crawl.py --platform euw1 --tiers CHALLENGER GRANDMASTER MASTER DIAMOND --pages 2
    python crawl.py --platform kr --since 2026-11-19 --matches-per-player 30
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from riot_client import APEX_TIERS, RANKED_SOLO_QUEUE_ID, KeyExpiredError, RiotClient

DIVISIONS = ["I", "II", "III", "IV"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--platform", default="euw1", help="euw1, eun1, kr, na1, ... (default euw1)")
    p.add_argument("--tiers", nargs="+", default=["CHALLENGER", "GRANDMASTER", "MASTER"],
                   help="Ladders to seed players from. Non-apex tiers (DIAMOND, EMERALD...) use --pages per division.")
    p.add_argument("--pages", type=int, default=1, help="Pages per division for non-apex tiers (~200 players each)")
    p.add_argument("--max-matches", type=int, default=10_000, help="Stop once this many matches are saved")
    p.add_argument("--matches-per-player", type=int, default=20, help="Recent ranked games to list per player (max 100)")
    p.add_argument("--since", help="Only matches after this date, YYYY-MM-DD (default: 14 days ago)")
    p.add_argument("--data-dir", default="data", help="Where raw matches and crawl state are stored")
    p.add_argument("--seed", type=int, default=42, help="Random seed for the player order")
    return p.parse_args(argv)


class CrawlState:
    """Files that make the crawl resumable."""

    def __init__(self, data_dir: Path, platform: str):
        self.raw_dir = data_dir / "raw" / platform
        self.state_dir = data_dir / "state" / platform
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.players_done_path = self.state_dir / "players_done.txt"
        self.players_path = self.state_dir / "players.csv"
        self.index_path = self.state_dir / "match_index.csv"
        self.players_done = set(self.players_done_path.read_text().split()) if self.players_done_path.exists() else set()

    def match_path(self, match_id: str) -> Path:
        return self.raw_dir / f"{match_id}.json.gz"

    def has_match(self, match_id: str) -> bool:
        return self.match_path(match_id).exists()

    def saved_count(self) -> int:
        return sum(1 for _ in self.raw_dir.glob("*.json.gz"))

    def save_match(self, match_id: str, data: dict, seed: dict) -> None:
        tmp = self.match_path(match_id).with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
        os.replace(tmp, self.match_path(match_id))  # atomic: no half-written files after a crash
        new_file = not self.index_path.exists()
        with open(self.index_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["match_id", "seed_puuid", "seed_tier", "seed_division", "fetched_at"])
            w.writerow([match_id, seed["puuid"], seed["tier"], seed.get("rank", ""),
                        datetime.now(timezone.utc).isoformat(timespec="seconds")])

    def mark_player_done(self, puuid: str) -> None:
        self.players_done.add(puuid)
        with open(self.players_done_path, "a") as f:
            f.write(puuid + "\n")

    def save_players(self, players: list[dict]) -> None:
        with open(self.players_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["puuid", "tier", "division", "league_points"])
            for pl in players:
                w.writerow([pl["puuid"], pl["tier"], pl.get("rank", ""), pl.get("leaguePoints", "")])


def collect_seed_players(client: RiotClient, tiers: list[str], pages: int) -> list[dict]:
    players: dict[str, dict] = {}
    for tier in tiers:
        tier = tier.upper()
        if tier in APEX_TIERS:
            entries = client.apex_league(tier)
        else:
            entries = []
            for div in DIVISIONS:
                for page in range(1, pages + 1):
                    batch = client.league_entries(tier, div, page)
                    if not batch:
                        break
                    entries.extend(batch)
        print(f"  {tier:<12} {len(entries):>6} players")
        for e in entries:
            e.setdefault("tier", tier)
            puuid = e.get("puuid")
            if not puuid and e.get("summonerId"):  # older response shape
                puuid = client.puuid_from_summoner_id(e["summonerId"])
            if puuid:
                e["puuid"] = puuid
                players.setdefault(puuid, e)
    return list(players.values())


def is_ranked_solo(match: dict) -> bool:
    return (match or {}).get("info", {}).get("queueId") == RANKED_SOLO_QUEUE_ID


def crawl(args, client: RiotClient | None = None) -> int:
    load_dotenv()
    platform = args.platform.lower()
    since = (datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
             if args.since else datetime.now(timezone.utc) - timedelta(days=14))
    start_time = int(since.timestamp())

    own_client = client is None
    if own_client:
        client = RiotClient(os.getenv("RIOT_API_KEY", ""), platform)
    state = CrawlState(Path(args.data_dir), platform)

    saved = state.saved_count()
    print(f"[{platform}] {saved} matches already saved, target {args.max_matches}, since {since:%Y-%m-%d}")
    if saved >= args.max_matches:
        print("Target already reached.")
        return 0

    t0, req0 = time.monotonic(), client.requests_made
    try:
        print("Collecting seed players...")
        players = collect_seed_players(client, args.tiers, args.pages)
        state.save_players(players)
        random.Random(args.seed).shuffle(players)
        todo = [p for p in players if p["puuid"] not in state.players_done]
        print(f"{len(players)} players, {len(todo)} left to crawl\n")

        for i, player in enumerate(todo, 1):
            ids = client.match_ids(player["puuid"], start_time=start_time, count=args.matches_per_player)
            for match_id in ids:
                if state.has_match(match_id):
                    continue
                match = client.match(match_id)
                if not is_ranked_solo(match):
                    continue
                state.save_match(match_id, match, player)
                saved += 1
                if saved % 100 == 0:
                    elapsed = time.monotonic() - t0
                    rate = (client.requests_made - req0) / max(elapsed, 1e-9)
                    eta_h = (args.max_matches - saved) / max(rate, 1e-9) / 3600
                    print(f"  {saved:>7} matches | player {i}/{len(todo)} | {rate:.2f} req/s | ~{eta_h:.1f} h left")
                if saved >= args.max_matches:
                    print(f"\nDone: {saved} matches saved in {state.raw_dir}")
                    return 0
            state.mark_player_done(player["puuid"])

        print(f"\nRan out of players with {saved} matches. Add tiers (e.g. --tiers DIAMOND) or an older --since.")
        return 0
    except KeyExpiredError as e:
        print(f"\nStopped: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"\nInterrupted with {saved} matches saved. Rerun the same command to resume.")
        return 130
    finally:
        if own_client:
            client.close()


if __name__ == "__main__":
    sys.exit(crawl(parse_args()))
