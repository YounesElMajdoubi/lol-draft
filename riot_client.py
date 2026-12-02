"""Minimal Riot API client with client-side rate limiting.

Respects both the app rate limit (per routing host) and the method rate
limits returned by Riot in the response headers, retries on 429 / 5xx,
and stops cleanly when the development key has expired.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import quote

import httpx

# Platform (where the account lives) -> regional routing value (match/account APIs)
PLATFORM_TO_REGION = {
    "euw1": "europe", "eun1": "europe", "tr1": "europe", "ru": "europe", "me1": "europe",
    "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas",
    "kr": "asia", "jp1": "asia",
    "oc1": "sea", "sg2": "sea", "tw2": "sea", "vn2": "sea",
}

RANKED_SOLO_QUEUE_ID = 420
RANKED_SOLO_QUEUE = "RANKED_SOLO_5x5"
APEX_TIERS = {"CHALLENGER": "challengerleagues", "GRANDMASTER": "grandmasterleagues", "MASTER": "masterleagues"}

# Development / personal key limits, used until the first response tells us the real ones.
DEFAULT_APP_LIMITS = [(20, 1.0), (100, 120.0)]
WINDOW_MARGIN_S = 0.25  # small cushion for clock differences with Riot's servers


class KeyExpiredError(RuntimeError):
    """Raised on 401/403: the API key is missing, invalid or expired (dev keys last 24h)."""


class RiotAPIError(RuntimeError):
    pass


@dataclass
class _Window:
    limit: int
    seconds: float
    stamps: deque = field(default_factory=deque)

    def prune(self, now: float) -> None:
        while self.stamps and now - self.stamps[0] >= self.seconds + WINDOW_MARGIN_S:
            self.stamps.popleft()

    def wait_time(self, now: float) -> float:
        self.prune(now)
        if len(self.stamps) < self.limit:
            return 0.0
        return self.stamps[0] + self.seconds + WINDOW_MARGIN_S - now


def parse_limit_header(value: str | None) -> list[tuple[int, int]]:
    """'20:1,100:120' -> [(20, 1), (100, 120)]  (count:seconds or limit:seconds pairs)."""
    if not value:
        return []
    pairs = []
    for part in value.split(","):
        a, b = part.strip().split(":")
        pairs.append((int(a), int(b)))
    return pairs


class RateLimiter:
    """Sliding-window limiter keyed by bucket name (e.g. 'app:europe', 'method:europe:match')."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.clock = clock
        self.sleep = sleep
        self.buckets: dict[str, list[_Window]] = {}

    def ensure(self, key: str, limits: list[tuple[int, float]]) -> None:
        if key not in self.buckets:
            self.buckets[key] = [_Window(n, s) for n, s in limits]

    def update_limits(self, key: str, limits: list[tuple[int, int]]) -> None:
        """Replace a bucket's windows with the limits Riot reports, keeping known timestamps."""
        if not limits:
            return
        old = {w.seconds: w for w in self.buckets.get(key, [])}
        new = []
        for n, s in limits:
            w = _Window(n, float(s))
            if float(s) in old:
                w.stamps = old[float(s)].stamps
            new.append(w)
        self.buckets[key] = new

    def sync_counts(self, key: str, counts: list[tuple[int, int]]) -> None:
        """If Riot has counted more requests than we have (e.g. after a restart), pad our windows."""
        now = self.clock()
        by_seconds = {float(s): c for c, s in counts}
        for w in self.buckets.get(key, []):
            server_count = by_seconds.get(w.seconds)
            if server_count is None:
                continue
            w.prune(now)
            for _ in range(server_count - len(w.stamps)):
                w.stamps.append(now)

    def acquire(self, keys: list[str]) -> None:
        while True:
            now = self.clock()
            wait = max((w.wait_time(now) for k in keys for w in self.buckets.get(k, [])), default=0.0)
            if wait <= 0:
                for k in keys:
                    for w in self.buckets.get(k, []):
                        w.stamps.append(now)
                return
            self.sleep(wait)


class RiotClient:
    def __init__(
        self,
        api_key: str,
        platform: str,
        *,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 6,
    ):
        platform = platform.lower()
        api_key = (api_key or "").strip().strip('"').strip("'").strip()
        if platform not in PLATFORM_TO_REGION:
            raise ValueError(f"Unknown platform '{platform}'. Known: {sorted(PLATFORM_TO_REGION)}")
        if not api_key:
            raise KeyExpiredError("No API key. Put RIOT_API_KEY=... in your .env file.")
        self.platform = platform
        self.region = PLATFORM_TO_REGION[platform]
        # account-v1 has no 'sea' routing; asia serves those accounts
        self.account_region = "asia" if self.region == "sea" else self.region
        self.sleep = sleep
        self.max_retries = max_retries
        self.limiter = RateLimiter(clock=clock, sleep=sleep)
        self.http = httpx.Client(
            headers={"X-Riot-Token": api_key}, timeout=15.0, transport=transport
        )
        self.requests_made = 0

    # ------------------------------------------------------------------ core
    def _get(self, host: str, path: str, method: str, params: dict | None = None):
        app_key, method_key = f"app:{host}", f"method:{host}:{method}"
        self.limiter.ensure(app_key, DEFAULT_APP_LIMITS)
        url = f"https://{host}.api.riotgames.com{path}"
        backoff = 2.0
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire([app_key, method_key])
            try:
                r = self.http.get(url, params=params)
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise RiotAPIError(f"Network error on {path}: {e}") from e
                self.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            self.requests_made += 1
            self._learn_limits(r, app_key, method_key)

            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code in (401, 403):
                first = self.requests_made == 1
                raise KeyExpiredError(
                    f"HTTP {r.status_code} on {path}. Riot rejected your API key. "
                    + ("This was the very first request, so the key in .env is probably wrong: "
                       "still the example value, a typo, or an already-expired key. "
                       "Run `python check_key.py` to diagnose."
                       if first else
                       "It worked before, so it has probably expired (dev keys last 24h). "
                       "Regenerate it on developer.riotgames.com, update .env, and rerun: "
                       "the crawl resumes where it stopped.")
                )
            if r.status_code == 429:
                retry_after = float(r.headers.get("Retry-After", 10))
                self.sleep(retry_after + 0.5)
                continue
            if r.status_code >= 500:
                self.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            raise RiotAPIError(f"HTTP {r.status_code} on {path}: {r.text[:200]}")
        raise RiotAPIError(f"Gave up on {path} after {self.max_retries} retries")

    def _learn_limits(self, r: httpx.Response, app_key: str, method_key: str) -> None:
        self.limiter.update_limits(app_key, parse_limit_header(r.headers.get("X-App-Rate-Limit")))
        self.limiter.update_limits(method_key, parse_limit_header(r.headers.get("X-Method-Rate-Limit")))
        self.limiter.sync_counts(app_key, parse_limit_header(r.headers.get("X-App-Rate-Limit-Count")))
        self.limiter.sync_counts(method_key, parse_limit_header(r.headers.get("X-Method-Rate-Limit-Count")))

    # ------------------------------------------------------------ endpoints
    def apex_league(self, tier: str) -> list[dict]:
        """All entries of Challenger / Grandmaster / Master for ranked solo."""
        segment = APEX_TIERS[tier.upper()]
        data = self._get(self.platform, f"/lol/league/v4/{segment}/by-queue/{RANKED_SOLO_QUEUE}", f"league:{segment}")
        entries = (data or {}).get("entries", [])
        for e in entries:
            e.setdefault("tier", tier.upper())
        return entries

    def league_entries(self, tier: str, division: str, page: int = 1) -> list[dict]:
        """One page (~200 players) of a non-apex tier/division, e.g. DIAMOND I."""
        data = self._get(
            self.platform,
            f"/lol/league/v4/entries/{RANKED_SOLO_QUEUE}/{tier.upper()}/{division.upper()}",
            "league:entries",
            params={"page": page},
        )
        return data or []

    def puuid_from_summoner_id(self, summoner_id: str) -> str | None:
        data = self._get(self.platform, f"/lol/summoner/v4/summoners/{summoner_id}", "summoner:by-id")
        return (data or {}).get("puuid")

    def account_by_riot_id(self, game_name: str, tag_line: str) -> dict | None:
        name, tag = quote(game_name.strip(), safe=""), quote(tag_line.strip(), safe="")
        return self._get(self.account_region, f"/riot/account/v1/accounts/by-riot-id/{name}/{tag}",
                         "account:by-riot-id")

    def champion_masteries(self, puuid: str) -> list[dict]:
        data = self._get(self.platform, f"/lol/champion-mastery/v4/champion-masteries/by-puuid/{puuid}",
                         "mastery:by-puuid")
        return data or []

    def match_ids(self, puuid: str, *, start_time: int | None = None, count: int = 20, start: int = 0) -> list[str]:
        params = {"queue": RANKED_SOLO_QUEUE_ID, "type": "ranked", "start": start, "count": min(count, 100)}
        if start_time is not None:
            params["startTime"] = start_time
        data = self._get(self.region, f"/lol/match/v5/matches/by-puuid/{puuid}/ids", "match:ids", params=params)
        return data or []

    def match(self, match_id: str) -> dict | None:
        return self._get(self.region, f"/lol/match/v5/matches/{match_id}", "match:by-id")

    def close(self) -> None:
        self.http.close()
