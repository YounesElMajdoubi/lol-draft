"""Offline tests: no Riot API key or network needed.

    python -m pytest -q
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import crawl  # noqa: E402
import explore  # noqa: E402
from fake_data import make_match, write_dataset, ALL  # noqa: E402
from flatten import flatten  # noqa: E402
from riot_client import KeyExpiredError, RateLimiter, RiotClient, parse_limit_header  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 0)


# ---------------------------------------------------------------- client
def test_parse_limit_header():
    assert parse_limit_header("20:1,100:120") == [(20, 1), (100, 120)]
    assert parse_limit_header(None) == []


def test_limiter_respects_both_windows():
    clock = FakeClock()
    lim = RateLimiter(clock=clock, sleep=clock.sleep)
    lim.ensure("app", [(20, 1.0), (100, 120.0)])
    for _ in range(101):
        lim.acquire(["app"])
    # the 101st request had to wait for the 2-minute window to free up
    assert clock.t >= 120


def make_client(handler, clock):
    return RiotClient("test-key", "euw1", transport=httpx.MockTransport(handler), clock=clock, sleep=clock.sleep)


def test_retries_after_429():
    clock = FakeClock()
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, json=["EUW1_1"])

    client = make_client(handler, clock)
    assert client.match_ids("abc") == ["EUW1_1"]
    assert calls["n"] == 2 and clock.t >= 3


def test_expired_key_raises():
    clock = FakeClock()
    client = make_client(lambda req: httpx.Response(401), clock)
    with pytest.raises(KeyExpiredError):
        client.match("EUW1_1")


def test_request_shape():
    clock = FakeClock()
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json=[])

    client = make_client(handler, clock)
    client.match_ids("PUUID", start_time=123, count=30)
    r = seen[0]
    assert r.url.host == "europe.api.riotgames.com"
    assert r.url.path == "/lol/match/v5/matches/by-puuid/PUUID/ids"
    assert r.url.params["queue"] == "420" and r.url.params["startTime"] == "123"
    assert r.headers["X-Riot-Token"] == "test-key"


# ----------------------------------------------------------------- crawl
def fake_riot_api():
    """A tiny fake Riot API: 3 apex ladders, overlapping match histories."""
    rng = random.Random(1)
    strength = {c: 0.0 for c in ALL}
    players = [f"p{i}" for i in range(30)]
    history = {p: [f"EUW1_{rng.randrange(60)}" for _ in range(10)] for p in players}
    headers = {"X-App-Rate-Limit": "20:1,100:120", "X-App-Rate-Limit-Count": "1:1,1:120"}

    def handler(req: httpx.Request):
        path = req.url.path
        if "leagues/by-queue" in path:
            chunk = {"challengerleagues": players[:5], "grandmasterleagues": players[5:15],
                     "masterleagues": players[15:]}[path.split("/")[4]]
            return httpx.Response(200, json={"entries": [{"puuid": p, "leaguePoints": 1000} for p in chunk]},
                                  headers=headers)
        if path.endswith("/ids"):
            puuid = path.split("/")[-2]
            return httpx.Response(200, json=history[puuid][: int(req.url.params["count"])], headers=headers)
        if "/matches/" in path:
            mid = path.split("/")[-1]
            return httpx.Response(200, json=make_match(random.Random(mid), mid, strength), headers=headers)
        return httpx.Response(404)

    return handler


def test_crawl_saves_and_resumes(tmp_path):
    clock = FakeClock()
    args = SimpleNamespace(platform="euw1", tiers=["CHALLENGER", "GRANDMASTER", "MASTER"], pages=1,
                           max_matches=25, matches_per_player=10, since="2026-11-01",
                           data_dir=str(tmp_path), seed=0)
    client = make_client(fake_riot_api(), clock)
    assert crawl.crawl(args, client) == 0
    raw = list((tmp_path / "raw" / "euw1").glob("*.json.gz"))
    assert len(raw) == 25

    # resume with a higher target: already-saved matches are not fetched again
    before = client.requests_made
    args.max_matches = 10_000
    assert crawl.crawl(args, client) == 0
    total = len(list((tmp_path / "raw" / "euw1").glob("*.json.gz")))
    assert 25 < total <= 60
    match_fetches = client.requests_made - before
    assert match_fetches < 25 + 3 + 30 + (60 - 25) + 1  # ladders + id lists + only new matches


# --------------------------------------------------------- flatten/explore
@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    write_dataset(d, n_matches=20_000, seed=3)
    stats = flatten(d)
    return d, stats


def test_flatten_counts(dataset):
    d, stats = dataset
    assert stats["remake"] == 1
    assert stats["matches"] == 19_999
    assert stats["participants"] == 19_999 * 10


def run_explore(d, *argv):
    explore.main(["--data-dir", str(d), *argv])


def test_planted_synergy_is_found(dataset, capsys):
    d, _ = dataset
    run_explore(d, "duos", "--min-games", "100", "--limit", "3")
    out = capsys.readouterr().out
    first_row = [line for line in out.splitlines() if "JarvanIV" in line or "Orianna" in line]
    assert first_row, out
    assert "JarvanIV" in first_row[0] and "Orianna" in first_row[0]


def test_planted_counter_is_found(dataset, capsys):
    d, _ = dataset
    run_explore(d, "counters", "--champion", "ahri", "--limit", "1")
    out = capsys.readouterr().out
    assert "Yasuo" in out, out


def test_comp_and_filters(dataset, capsys):
    d, _ = dataset
    run_explore(d, "--patch", "26.23", "--min-tier", "MASTER", "comp", "--allies", "orianna", "jarvan iv",
                "--enemies", "yasuo")
    out = capsys.readouterr().out
    assert "Orianna + JarvanIV  vs  Yasuo" in out and "games" in out


def test_summary_and_sparsity_run(dataset, capsys):
    d, _ = dataset
    run_explore(d, "summary")
    run_explore(d, "sparsity")
    out = capsys.readouterr().out
    assert "combos seen" in out


# ------------------------------------------------------------------ lanes
import lanes  # noqa: E402


def make_model():
    return lanes.RoleModel({
        "Yasuo": {"MID": 70, "TOP": 30},
        "Malphite": {"TOP": 80, "SUPPORT": 20},
        "Leona": {"SUPPORT": 100},
    }, prior_strength=0)


def test_one_per_role_constraint_sharpens_guess():
    m = make_model()
    alone = lanes.guess_lanes(["Yasuo"], m)
    assert alone.marginals["Yasuo"]["MID"] == pytest.approx(0.70)
    both = lanes.guess_lanes(["Yasuo", "Malphite"], m)
    # Malphite probably top -> Yasuo even more likely mid: (.7*.8 + .7*.2) / (.7*.8 + .7*.2 + .3*.2)
    assert both.marginals["Yasuo"]["MID"] == pytest.approx(0.70 / 0.76)
    trio = lanes.guess_lanes(["Yasuo", "Malphite", "Leona"], m)
    # Leona takes support -> Malphite must be top -> Yasuo must be mid
    assert trio.marginals["Yasuo"]["MID"] == pytest.approx(1.0)
    assert trio.assignments[0][0] == {"Yasuo": "MID", "Malphite": "TOP", "Leona": "SUPPORT"}


def test_fixed_role_and_lane_opponent():
    m = make_model()
    g = lanes.guess_lanes(["Yasuo", "Malphite"], m, fixed={"Malphite": "SUPPORT"})
    assert g.marginals["Malphite"]["SUPPORT"] == pytest.approx(1.0)
    assert g.marginals["Yasuo"]["MID"] == pytest.approx(0.70)
    opp = g.lane_opponent("MID")
    assert opp["Yasuo"] == pytest.approx(0.70)
    assert opp["(not picked yet)"] == pytest.approx(0.30)
    assert sum(opp.values()) == pytest.approx(1.0)


def test_unknown_champion_is_uniform():
    m = make_model()
    g = lanes.guess_lanes(["Zyra"], lanes.RoleModel(m.counts))
    assert all(p == pytest.approx(0.2) for p in g.marginals["Zyra"].values())


def test_lanes_commands_on_data(dataset, capsys):
    d, _ = dataset
    lanes.main(["--data-dir", str(d), "roles", "--champion", "yasuo"])
    lanes.main(["--data-dir", str(d), "guess", "--enemies", "yasuo", "malphite", "leona", "--my-role", "mid"])
    lanes.main(["--data-dir", str(d), "evaluate", "--max-teams", "1000"])
    out = capsys.readouterr().out
    assert "Who is your lane opponent (mid)?" in out
    rows = [l.split() for l in out.splitlines() if l.strip()[:1].isdigit() and "%" in l and len(l.split()) == 5]
    k5 = [r for r in rows if r[0] == "5"][0]
    naive, tool, lineup = (float(x.rstrip("%")) for x in k5[1:4])
    assert tool >= naive and lineup > 90  # with the full team known, flex picks get resolved


def _sparse_teams(n_matches=400, seed=0):
    """Many champions, few games each, mostly played in one role (like a small real crawl)."""
    rng = random.Random(seed)
    champs = {r: [f"{r[:3]}{i}" for i in range(30)] for r in lanes.ROLES}
    main_role = {c: r for r, cs in champs.items() for c in cs}
    teams = []
    for i in range(n_matches):
        for side in (100, 200):
            used, team = set(), {}
            for role in lanes.ROLES:
                pool = champs[role] if rng.random() < 0.95 else [c for cs in champs.values() for c in cs]
                c = rng.choice([c for c in pool if c not in used])
                used.add(c)
                team[c] = role
            teams.append((f"M{i}_{side}", team))
    return teams, main_role


def test_fitted_smoothing_is_better_calibrated():
    teams, _ = _sparse_teams()
    strength, scores = lanes.fit_prior_strength(teams)
    assert strength < lanes.PRIOR_STRENGTH  # mostly one-role champions -> lighter smoothing
    held = [t for mid, t in _sparse_teams(seed=1)[0]]
    counts = lanes.counts_from([t for _, t in teams])

    def calibration_gap(model):
        acc = conf = n = 0
        for team in held:
            for c, r in team.items():
                g = lanes.guess_lanes([c], model)
                acc += g.role_of(c) == r
                conf += g.marginals[c][g.role_of(c)]
                n += 1
        return abs(acc - conf) / n

    assert calibration_gap(lanes.RoleModel(counts, strength)) < calibration_gap(lanes.RoleModel(counts, 5.0))


# ------------------------------------------------------------------ draft
import draft  # noqa: E402


def test_shrink_keeps_real_effect_and_damps_noise():
    rng = random.Random(0)
    rows = []
    for i in range(300):  # 300 pairs with no true effect, 200 games each
        n = 200
        rows.append(((f"c{i}",), n, sum(rng.random() < 0.5 for _ in range(n))))
    rows.append((("real",), 2000, 1200))  # a true 60% effect with lots of games
    t = draft.shrink(rows, base_logit=lambda k: 0.0, group_of=lambda k: "g")
    noise = [abs(t.effects[(f"c{i}",)].mean) for i in range(300)]
    assert max(noise) * draft.PTS < 4.0              # noise is damped
    assert t.effects[("real",)].mean * draft.PTS > 8  # the real 10-point effect survives


@pytest.fixture(scope="module")
def draft_model(dataset):
    d, _ = dataset
    con = draft.connect(SimpleNamespace(data_dir=str(d), patch=None, min_tier=None))
    return con, draft.DraftModel(con), lanes.load_model(con, verbose=False)


def _suggest(con, model, role_model, role, allies=(), enemies=(), fix=(), pool=None, bans=()):
    a = draft.parse_allies(con, list(allies), role, role_model)
    e = draft.parse_enemies(con, list(enemies), list(fix), role_model)
    s = draft.score_candidates(model, role, a, e, set(bans) | set(a) | set(e), pool)
    return sorted(s, key=lambda x: x.logit - 0.5 * x.risk, reverse=True)


def test_scorer_finds_planted_synergy_and_counter(draft_model):
    con, model, rm = draft_model
    top2 = {s.champion for s in _suggest(con, model, rm, "MID", ["JarvanIV:JUNGLE"], ["Yasuo"])[:2]}
    assert top2 == {"Ahri", "Orianna"}


def test_counter_depends_on_enemy_lane(draft_model):
    con, model, rm = draft_model
    mid = {s.champion: s for s in _suggest(con, model, rm, "MID", enemies=["Yasuo"], fix=["Yasuo=MID"])}
    top = {s.champion: s for s in _suggest(con, model, rm, "MID", enemies=["Yasuo"], fix=["Yasuo=TOP"])}
    assert mid["Ahri"].winrate - top["Ahri"].winrate > 3  # the counter only counts if Yasuo is in Ahri's lane


def test_pool_and_bans_respected(draft_model):
    con, model, rm = draft_model
    s = _suggest(con, model, rm, "MID", pool=["Orianna", "Ahri", "Syndra"], bans=["Ahri"])
    assert {x.champion for x in s} == {"Orianna", "Syndra"}


def test_weights_and_evaluate_run(dataset, capsys):
    d, _ = dataset
    draft.main(["--data-dir", str(d), "weights"])
    draft.main(["--data-dir", str(d), "evaluate"])
    draft.main(["--data-dir", str(d), "suggest", "--role", "mid", "--allies", "jarvan", "--enemies", "yasuo"])
    out = capsys.readouterr().out
    assert "Matchups: your role" in out and "full scorer" in out and "counter risk" in out


def test_lucky_streaks_are_not_believed():
    """Regression: with sparse data, a 10-0 pair once came out at +67 points (Kalista 79% ± 60)."""
    rng = random.Random(1)
    rows = []
    for i in range(400):
        n = rng.choice([10, 11, 12, 14, 20, 30, 60])
        rows.append(((f"p{i}",), n, sum(rng.random() < 0.5 for _ in range(n))))
    rows += [(("lucky10",), 10, 10), (("lucky5",), 5, 5)]
    t = draft.shrink(rows, base_logit=lambda k: 0.0, group_of=lambda k: "g")
    assert abs(t.effects[("lucky10",)].mean) * draft.PTS < 8
    assert abs(t.effects[("lucky5",)].mean) * draft.PTS < 3
    assert math.sqrt(t.prior("g").t1) <= math.sqrt(draft.T1_MAX) + 1e-9


# ------------------------------------------------------------------ my pool
import mypool  # noqa: E402


def fake_me_api(puuid="ME-PUUID"):
    """Account lookup, 6 ranked games where I play Orianna mid (4) and Syndra mid (2), and mastery."""
    rng = random.Random(3)
    plays = ["Orianna"] * 4 + ["Syndra"] * 2

    def game(i):
        m = make_match(random.Random(i), f"EUW1_9{i}", {c: 0.0 for c in ALL})
        me = next(p for p in m["info"]["participants"] if p["teamPosition"] == "MIDDLE" and p["teamId"] == 100)
        me["puuid"], me["championName"] = puuid, plays[i]
        me["championId"] = {"Orianna": 901, "Syndra": 902}[plays[i]]
        me["win"] = i % 2 == 0
        return m

    def handler(req: httpx.Request):
        path = req.url.path
        if "/accounts/by-riot-id/" in path:
            assert path.endswith("/Me%20Myself/EUW") or path.endswith("/Me Myself/EUW")
            return httpx.Response(200, json={"puuid": puuid, "gameName": "Me Myself", "tagLine": "EUW"})
        if path.endswith("/ids"):
            start = int(req.url.params["start"])
            return httpx.Response(200, json=[f"EUW1_9{i}" for i in range(6)][start:])
        if "/champion-masteries/" in path:
            return httpx.Response(200, json=[{"championId": 901, "championPoints": 152000}])
        if "/matches/" in path:
            return httpx.Response(200, json=game(int(path.split("_9")[-1])))
        return httpx.Response(404)

    return handler


def test_fetch_profile(tmp_path):
    clock = FakeClock()
    client = make_client(fake_me_api(), clock)
    prof = mypool.fetch_profile(client, "Me Myself#EUW", tmp_path, games=50)
    pool = mypool.pool_for_role(prof, "MID")
    assert pool["Orianna"]["games"] == 4 and pool["Syndra"]["games"] == 2
    assert prof["mastery"] == {"Orianna": 152000}
    assert mypool.load_profile(tmp_path, "euw1")["riot_id"] == "Me Myself#EUW"
    with pytest.raises(ValueError):
        mypool.fetch_profile(client, "NoTagHere", tmp_path)


# ------------------------------------------------------------------ v2 joint model
import joint  # noqa: E402


def test_matchup_is_antisymmetric():
    (k1, s1), (k2, s2) = joint.vs_key("Ahri", "MID", "Yasuo", "MID"), joint.vs_key("Yasuo", "MID", "Ahri", "MID")
    assert k1 == k2 and s1 == -s2
    assert joint.ally_key("A", "TOP", "B", "MID") == joint.ally_key("B", "MID", "A", "TOP")


def test_joint_model_recovers_planted_effects(draft_model):
    con, _, _ = draft_model
    games = joint.load_games(con)
    m = joint.JointModel(games, {"penalty": "l2", "C": 0.003, "scale_synergy": 4.0, "scale_matchup": 4.0})
    assert m.vs("Ahri", "MID", "Yasuo", "MID").mean * draft.PTS > 4       # counter
    assert m.vs("Yasuo", "MID", "Ahri", "MID").mean * draft.PTS < -4      # same effect, other side
    assert m.syn("Orianna", "MID", "JarvanIV", "JUNGLE").mean * draft.PTS > 3
    assert m.syn("JarvanIV", "JUNGLE", "Orianna", "MID").mean == m.syn("Orianna", "MID", "JarvanIV", "JUNGLE").mean


def test_tune_writes_decision_and_best_model_follows(dataset, capsys):
    d, _ = dataset
    try:
        draft.main(["--data-dir", str(d), "tune"])
        out = capsys.readouterr().out
        assert "Final test" in out and "v2 (joint model)" in out
        tuning = joint.load_tuning(d)
        assert set(tuning["params"]) >= {"penalty", "C", "scale_synergy", "scale_matchup"}
        con = draft.connect(SimpleNamespace(data_dir=str(d), patch=None, min_tier=None))
        tuning["use_v2"] = True
        (d / "models" / "v2.json").write_text(json.dumps(tuning))
        assert isinstance(draft.load_best_model(con, d), joint.JointModel)
        draft.main(["--data-dir", str(d), "suggest", "--role", "mid", "--enemies", "yasuo"])
        draft.main(["--data-dir", str(d), "weights"])
        out = capsys.readouterr().out
        assert "Model: v2 (joint model)" in out and "Spread of the fitted effects" in out
        tuning["use_v2"] = False
        (d / "models" / "v2.json").write_text(json.dumps(tuning))
        assert isinstance(draft.load_best_model(con, d), draft.DraftModel)
    finally:
        (d / "models" / "v2.json").unlink(missing_ok=True)
