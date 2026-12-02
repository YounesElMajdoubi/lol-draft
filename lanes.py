"""Guess which lane each enemy champion plays.

In ranked champion select you see the enemy champions but not their roles.
This tool combines two things:
  1. where each champion is usually played (from your match data),
  2. the rule that each of the 5 enemies plays a different role.
So if Malphite is almost surely top, Yasuo becomes even more likely to be mid.

    python lanes.py roles --champion Yasuo
    python lanes.py guess --enemies Yasuo Malphite
    python lanes.py guess --enemies Yasuo Malphite Leona --my-role MID
    python lanes.py guess --enemies Yasuo Malphite --fix Malphite=SUPPORT
    python lanes.py evaluate                  # how accurate is it on your data?

Filters (before the command): --patch 26.23, --min-tier MASTER
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
from dataclasses import dataclass
from itertools import permutations
from types import SimpleNamespace

import explore

ROLES = ["TOP", "JUNGLE", "MID", "BOT", "SUPPORT"]
PRIOR_STRENGTH = 5.0  # default pseudo-games spread over roles; replaced by a value fitted on your data


# ------------------------------------------------------------------ model
class RoleModel:
    """P(role | champion), smoothed toward 'any role' for rarely seen champions."""

    def __init__(self, counts: dict[str, dict[str, int]], prior_strength: float = PRIOR_STRENGTH):
        self.counts = counts
        self.prior_strength = prior_strength

    def prob(self, champion: str, role: str) -> float:
        c = self.counts.get(champion, {})
        n = sum(c.values())
        return (c.get(role, 0) + self.prior_strength / len(ROLES)) / (n + self.prior_strength)

    def games(self, champion: str) -> int:
        return sum(self.counts.get(champion, {}).values())

    def distribution(self, champion: str) -> dict[str, float]:
        return {r: self.prob(champion, r) for r in ROLES}

    def naive_role(self, champion: str) -> str:
        """Most common role, ignoring the other enemies."""
        return max(ROLES, key=lambda r: self.prob(champion, r))


@dataclass
class LaneGuess:
    champions: list[str]
    marginals: dict[str, dict[str, float]]      # champion -> role -> probability
    assignments: list[tuple[dict[str, str], float]]  # most likely full assignments, best first

    def role_of(self, champion: str) -> str:
        return max(ROLES, key=lambda r: self.marginals[champion][r])

    def lane_opponent(self, my_role: str) -> dict[str, float]:
        """Probability that each enemy plays my_role, plus 'not picked yet'."""
        out = {c: self.marginals[c][my_role] for c in self.champions}
        out["(not picked yet)"] = max(0.0, 1.0 - sum(out.values()))
        return out


def guess_lanes(enemies: list[str], model: RoleModel, fixed: dict[str, str] | None = None,
                taken: set[str] | None = None) -> LaneGuess:
    """Exact posterior over role assignments.

    Each role of the team 'draws' a champion; for picked champions the
    likelihood of an assignment is the product of P(role | champion) (up to a
    constant per champion). With 5 roles there are at most 5! = 120 assignments.
    `taken` removes roles already filled (e.g. your own role when guessing allies).
    """
    fixed = fixed or {}
    free_roles = [r for r in ROLES if r not in (taken or set())]
    if len(enemies) > len(free_roles) or len(set(enemies)) != len(enemies):
        raise ValueError(f"Give up to {len(free_roles)} distinct champions.")
    if len(set(fixed.values())) != len(fixed):
        raise ValueError("Two champions can't be fixed to the same role.")
    if any(r not in free_roles for r in fixed.values()):
        raise ValueError("A champion is fixed to a role that is already taken.")

    scored = []
    for roles in permutations(free_roles, len(enemies)):
        if any(fixed.get(c, r) != r for c, r in zip(enemies, roles)):
            continue
        w = 1.0
        for c, r in zip(enemies, roles):
            w *= model.prob(c, r)
        scored.append((dict(zip(enemies, roles)), w))
    total = sum(w for _, w in scored) or 1.0
    scored = sorted(((a, w / total) for a, w in scored), key=lambda x: -x[1])

    marginals = {c: {r: 0.0 for r in ROLES} for c in enemies}
    for assignment, p in scored:
        for c, r in assignment.items():
            marginals[c][r] += p
    return LaneGuess(list(enemies), marginals, scored)


# ------------------------------------------------------------------- data
STRENGTH_GRID = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20]


def counts_from(teams: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for team in teams:
        for c, r in team.items():
            counts.setdefault(c, {}).setdefault(r, 0)
            counts[c][r] += 1
    return counts


def _hash_bucket(match_id: str, salt: str = "") -> int:
    return int(hashlib.md5((match_id + salt).encode()).hexdigest(), 16) % 5


def fit_prior_strength(teams: list[tuple[str, dict[str, str]]]) -> tuple[float, dict[float, float]]:
    """Empirical Bayes: pick the smoothing strength that best predicts the roles of
    matches it hasn't seen (average log-likelihood on a 20% validation split)."""
    fit = [t for mid, t in teams if _hash_bucket(mid, "val") != 0]
    val = [t for mid, t in teams if _hash_bucket(mid, "val") == 0]
    if not fit or not val:
        return PRIOR_STRENGTH, {}
    counts = counts_from(fit)
    scores = {}
    for s in STRENGTH_GRID:
        m = RoleModel(counts, s)
        ll = [math.log(m.prob(c, r)) for team in val for c, r in team.items()]
        scores[s] = sum(ll) / len(ll)
    return max(scores, key=scores.get), scores


def load_model(con, verbose: bool = True) -> RoleModel:
    teams = team_rows(con)
    strength, _ = fit_prior_strength(teams)
    if verbose:
        print(f"(role smoothing fitted on your data: {strength})\n")
    return RoleModel(counts_from([t for _, t in teams]), strength)


def connect(args):
    # lane guessing needs complete teams (one player per role)
    return explore.connect(SimpleNamespace(data_dir=args.data_dir, patch=args.patch,
                                           min_tier=args.min_tier, all_matches=False))


def bar(p: float, width: int = 20) -> str:
    return "█" * round(p * width) + "·" * (width - round(p * width))


# --------------------------------------------------------------- commands
def cmd_roles(con, args):
    model = load_model(con)
    champ = explore.resolve(con, args.champion)
    print(f"{champ}: {model.games(champ)} games in the data\n")
    for role, p in sorted(model.distribution(champ).items(), key=lambda x: -x[1]):
        print(f"  {role:<8} {bar(p)} {p:6.1%}")


def cmd_guess(con, args):
    model = load_model(con)
    enemies = [explore.resolve(con, e) for e in args.enemies]
    fixed = {}
    for item in args.fix or []:
        name, _, role = item.partition("=")
        role = role.upper()
        if role not in ROLES:
            sys.exit(f"--fix expects CHAMPION=ROLE with ROLE in {ROLES}, got '{item}'")
        champ = explore.resolve(con, name)
        if champ not in enemies:
            sys.exit(f"{champ} is fixed but not in --enemies")
        fixed[champ] = role
    try:
        g = guess_lanes(enemies, model, fixed)
    except ValueError as e:
        sys.exit(str(e))

    print("Where each enemy probably plays:\n")
    for c in enemies:
        dist = sorted(g.marginals[c].items(), key=lambda x: -x[1])
        main = ", ".join(f"{r.lower()} {p:.0%}" for r, p in dist if p >= 0.05)
        flag = "  (fixed)" if c in fixed else ("  (few games: rough guess)" if model.games(c) < 50 else "")
        print(f"  {c:<14} {main}{flag}")

    print("\nMost likely full lineups:")
    for assignment, p in g.assignments[:3]:
        lineup = "  ".join(f"{r.lower()}={c}" for c, r in sorted(assignment.items(), key=lambda x: ROLES.index(x[1])))
        print(f"  {p:6.1%}  {lineup}")

    if args.my_role:
        role = args.my_role.upper()
        print(f"\nWho is your lane opponent ({role.lower()})?")
        for c, p in sorted(g.lane_opponent(role).items(), key=lambda x: -x[1]):
            if p >= 0.01:
                print(f"  {c:<18} {bar(p)} {p:6.1%}")


def team_rows(con):
    rows = con.execute("""SELECT match_id, team_id, list(champion ORDER BY role), list(role ORDER BY role)
                          FROM p GROUP BY match_id, team_id""").fetchall()
    return [(mid, dict(zip(champs, roles))) for mid, _, champs, roles in rows]


def is_test(match_id: str) -> bool:
    return int(hashlib.md5(match_id.encode()).hexdigest(), 16) % 5 == 0


def cmd_evaluate(con, args):
    """Hold out 20% of matches, learn role frequencies on the rest, then hide the
    roles of k random enemies from each held-out team and try to recover them."""
    teams = team_rows(con)
    train_rows = [(mid, t) for mid, t in teams if not is_test(mid)]
    test = [t for mid, t in teams if is_test(mid)]
    if len(test) < 50:
        sys.exit(f"Only {len(test)} held-out teams: collect more matches first.")
    strength, scores = fit_prior_strength(train_rows)  # fitted on training matches only
    train = [t for _, t in train_rows]
    model = RoleModel(counts_from(train), strength)
    print(f"Smoothing strength chosen on training data: {strength}  "
          f"(tried {', '.join(str(s) for s in STRENGTH_GRID)})")

    rng = random.Random(0)
    test = rng.sample(test, min(len(test), args.max_teams))
    print(f"Learned on {len(train)} teams, tested on {len(test)} held-out teams\n")
    print(f"{'enemies known':>13}  {'naive':>7}  {'this tool':>9}  {'whole lineup right':>18}  {'confidence':>10}")
    for k in range(1, 6):
        naive_ok = tool_ok = lineup_ok = 0
        conf = 0.0
        for team in test:
            champs = rng.sample(list(team), k)
            g = guess_lanes(champs, model)
            best = g.assignments[0][0]
            lineup_ok += all(best[c] == team[c] for c in champs)
            for c in champs:
                naive_ok += model.naive_role(c) == team[c]
                tool_ok += g.role_of(c) == team[c]
                conf += g.marginals[c][g.role_of(c)]
        n = len(test) * k
        print(f"{k:>13}  {naive_ok / n:>7.1%}  {tool_ok / n:>9.1%}  {lineup_ok / len(test):>18.1%}  {conf / n:>10.1%}")
    print("\nnaive = each champion's most common role, ignoring the others")
    print("confidence = average probability the tool gave its own answer; close to 'this tool' means well calibrated")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--patch", nargs="+")
    ap.add_argument("--min-tier")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("roles")
    s.add_argument("--champion", required=True)
    s = sub.add_parser("guess")
    s.add_argument("--enemies", nargs="+", required=True)
    s.add_argument("--my-role", choices=ROLES + [r.lower() for r in ROLES])
    s.add_argument("--fix", nargs="+", help="Roles you already know, e.g. Malphite=SUPPORT")
    s = sub.add_parser("evaluate")
    s.add_argument("--max-teams", type=int, default=5000)
    args = ap.parse_args(argv)

    con = connect(args)
    {"roles": cmd_roles, "guess": cmd_guess, "evaluate": cmd_evaluate}[args.cmd](con, args)


if __name__ == "__main__":
    main()
