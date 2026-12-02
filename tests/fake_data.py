"""Synthetic Match-V5 games with planted effects, for testing the pipeline offline.

Planted effects (on top of small random champion strengths):
  * Orianna + JarvanIV on the same team: +8 points of win probability
  * Ahri mid against Yasuo mid: Ahri's team +7 points
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

POOLS = {
    "TOP": ["Aatrox", "Garen", "Darius", "Malphite", "Ornn", "Fiora", "Camille", "Gnar", "Yasuo"],
    "JUNGLE": ["JarvanIV", "LeeSin", "Vi", "Viego", "Sejuani", "Kayn", "Graves", "MonkeyKing", "Sylas"],
    "MIDDLE": ["Orianna", "Ahri", "Yasuo", "Syndra", "Sylas", "Viktor", "Akali", "Annie"],
    "BOTTOM": ["Jinx", "Kaisa", "Ezreal", "Caitlyn", "Jhin", "Xayah", "Ashe", "Varus"],
    "UTILITY": ["Leona", "Thresh", "Nautilus", "Lulu", "Rakan", "Karma", "Nami", "Braum", "Malphite"],
}
# Flex picks: Yasuo (top/mid), Sylas (mid/jungle), Malphite (top/support)
ALL = sorted({c for pool in POOLS.values() for c in pool})
CHAMP_ID = {c: i + 1 for i, c in enumerate(ALL)}


def team_bonus(team: dict, enemy: dict) -> float:
    champs = set(team.values())
    bonus = 0.08 if {"Orianna", "JarvanIV"} <= champs else 0.0
    if team["MIDDLE"] == "Ahri" and enemy["MIDDLE"] == "Yasuo":
        bonus += 0.07
    if team["MIDDLE"] == "Yasuo" and enemy["MIDDLE"] == "Ahri":
        bonus -= 0.07
    return bonus


def make_match(rng: random.Random, match_id: str, strength: dict, patch: str = "26.23") -> dict:
    used: set[str] = set()  # a champion appears at most once per match

    def pick(role: str) -> str:
        c = rng.choice([c for c in POOLS[role] if c not in used])
        used.add(c)
        return c

    blue, red = {}, {}
    for role in POOLS:
        blue[role] = pick(role)
        red[role] = pick(role)
    p_blue = 0.5 + sum(strength[c] for c in blue.values()) - sum(strength[c] for c in red.values())
    p_blue += team_bonus(blue, red) - team_bonus(red, blue)
    blue_wins = rng.random() < min(max(p_blue, 0.05), 0.95)

    participants = []
    for team_id, comp, won in ((100, blue, blue_wins), (200, red, not blue_wins)):
        for role, champ in comp.items():
            participants.append({
                "puuid": f"puuid-{rng.randrange(10**9)}", "teamId": team_id, "teamPosition": role,
                "championName": champ, "championId": CHAMP_ID[champ], "win": won,
                "gameEndedInEarlySurrender": False,
            })
    banned = rng.sample(ALL, 10)
    teams = [{"teamId": t, "win": w, "bans": [{"championId": CHAMP_ID[c], "pickTurn": k + 1}
                                              for k, c in enumerate(banned[i * 5:(i + 1) * 5])]}
             for i, (t, w) in enumerate(((100, blue_wins), (200, not blue_wins)))]
    return {
        "metadata": {"matchId": match_id},
        "info": {"queueId": 420, "gameVersion": f"{patch}.712.1234", "gameDuration": rng.randint(1200, 2400),
                 "gameCreation": 1_764_000_000_000 + rng.randrange(10**9), "participants": participants,
                 "teams": teams},
    }


def write_dataset(data_dir: Path, n_matches: int, seed: int = 0, platform: str = "euw1") -> None:
    rng = random.Random(seed)
    strength = {c: rng.uniform(-0.015, 0.015) for c in ALL}
    raw = data_dir / "raw" / platform
    raw.mkdir(parents=True, exist_ok=True)
    state = data_dir / "state" / platform
    state.mkdir(parents=True, exist_ok=True)
    with open(state / "match_index.csv", "w") as idx:
        idx.write("match_id,seed_puuid,seed_tier,seed_division,fetched_at\n")
        for i in range(n_matches):
            mid = f"EUW1_{7_000_000_000 + i}"
            patch = "26.22" if i % 2 else "26.23"
            m = make_match(rng, mid, strength, patch)
            if i == 0:
                m["info"]["gameDuration"] = 200  # a remake, must be dropped
            with gzip.open(raw / f"{mid}.json.gz", "wt") as f:
                json.dump(m, f)
            tier = rng.choice(["CHALLENGER", "GRANDMASTER", "MASTER", "DIAMOND"])
            idx.write(f"{mid},seed,{tier},I,2026-11-30T00:00:00+00:00\n")
