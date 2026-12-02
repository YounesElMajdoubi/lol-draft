"""Draft scorer: which champion should you pick, given the draft so far?

For each champion you could play in your role, the score adds up (on the
log-odds scale):
  * strength    its win rate in your role
  * synergy     with each ally, in the ally's role
  * matchups    against each enemy, weighted by where that enemy probably plays
  * unknown     if your lane opponent isn't picked yet: the expected effect of the
                likely picks, plus a "counter risk" (the worst likely counter)

Every effect is shrunk toward zero according to how many games back it
(empirical Bayes), and the score comes with an uncertainty.

    python draft.py suggest --role MID
    python draft.py suggest --role MID --allies JarvanIV:JUNGLE Leona:SUPPORT --enemies Yasuo Malphite
    python draft.py suggest --role MID --enemies Yasuo --bans Zed Akali --pool Orianna Ahri Syndra Viktor
    python draft.py weights        # how much each role pairing matters, measured on your data
    python draft.py evaluate       # does the draft predict who wins? (held-out matches)

Filters (before the command): --patch 16.23, --min-tier MASTER
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

import explore
import lanes

ROLES = lanes.ROLES
PTS = 25.0           # log-odds -> percentage points near 50% (slope of the logistic curve is 1/4)
MIN_ROLE_GAMES = 20  # candidates need at least this many games in your role
MIN_OPP_SHARE = 0.02 # an unpicked lane opponent is "plausible" above this pick share in the role


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


# --------------------------------------------------------------- shrinkage
@dataclass
class Effect:
    mean: float  # posterior mean, log-odds
    var: float   # posterior variance
    n: int       # games behind it


@dataclass
class Prior:
    """Two kinds of pairings: most don't matter (tiny spread t0), a share `pi` do (spread t1)."""
    pi: float
    t0: float  # variance of the 'doesn't matter' component
    t1: float  # variance of the 'matters' component

    def variance(self) -> float:
        return (1 - self.pi) * self.t0 + self.pi * self.t1

    def posterior(self, r: float, v: float) -> tuple[float, float]:
        """Posterior mean and variance of a true effect given an observed residual r with noise v."""
        dens, comps = [], []
        for weight, t in ((1 - self.pi, self.t0), (self.pi, self.t1)):
            s = t + v
            dens.append(weight * math.exp(-r * r / (2 * s)) / math.sqrt(s))
            comps.append((r * t / s, t * v / s))
        total = sum(dens) or 1e-300
        post = [d / total for d in dens]
        mean = sum(p * m for p, (m, _) in zip(post, comps))
        second = sum(p * (vv + m * m) for p, (m, vv) in zip(post, comps))
        return mean, max(second - mean * mean, 1e-12)


T0 = 1e-4  # "doesn't matter" = about ±0.25 points
T1_MAX = 0.16      # "matters" can't exceed about ±10 points typical size: no pairing is worth more in League
MIN_FIT_GAMES = 20 # only pairs with this many games shape the prior (lucky streaks on 10 games are common)


def fit_prior(r: np.ndarray, v: np.ndarray, n: np.ndarray, iters: int = 60) -> Prior:
    """EM fit of the two-component prior on residuals r with noise v (only rows with n >= MIN_FIT_GAMES).

    The size of real effects is capped at T1_MAX: with sparse data a few lucky streaks
    would otherwise convince the fit that huge effects exist, and then be believed."""
    keep = n >= MIN_FIT_GAMES
    r, v = r[keep], v[keep]
    if len(r) < 10:
        return Prior(0.1, T0, 0.01)
    r2 = r * r
    spread = max(float(np.mean(r2 - v)), 1e-4)
    pi, t1 = 0.1, min(max(spread * 5, 4e-3), T1_MAX)
    for _ in range(iters):
        s0, s1 = T0 + v, t1 + v
        d0 = (1 - pi) * np.exp(-r2 / (2 * s0)) / np.sqrt(s0)
        d1 = pi * np.exp(-r2 / (2 * s1)) / np.sqrt(s1)
        resp = d1 / np.maximum(d0 + d1, 1e-300)
        w1 = float(resp.sum())
        pi = min(max(w1 / len(r), 0.001), 0.5)
        t1 = min(max(float((resp * (r2 - v)).sum()) / max(w1, 1e-9), 4 * T0), T1_MAX)
    return Prior(pi, T0, t1)


def posterior(prior: Prior, r: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized posterior mean and variance under the two-component prior."""
    means, varis, dens = [], [], []
    for weight, t in ((1 - prior.pi, prior.t0), (prior.pi, prior.t1)):
        s = t + v
        dens.append(weight * np.exp(-r * r / (2 * s)) / np.sqrt(s))
        means.append(r * t / s)
        varis.append(t * v / s)
    total = np.maximum(dens[0] + dens[1], 1e-300)
    p0, p1 = dens[0] / total, dens[1] / total
    mean = p0 * means[0] + p1 * means[1]
    second = p0 * (varis[0] + means[0] ** 2) + p1 * (varis[1] + means[1] ** 2)
    return mean, np.maximum(second - mean * mean, 1e-12)


@dataclass
class EffectTable:
    """Effects keyed by tuples, shrunk toward 0 with a prior fitted per group."""
    effects: dict = field(default_factory=dict)
    priors: dict = field(default_factory=dict)   # group -> Prior
    pooled: Prior = field(default_factory=lambda: Prior(0.1, T0, 0.01))

    def prior(self, group) -> Prior:
        return self.priors.get(group, self.pooled)

    def get(self, key, group) -> Effect:
        e = self.effects.get(key)
        if e is not None:
            return e
        return Effect(0.0, self.prior(group).variance(), 0)


def shrink(rows, base_logit, group_of) -> EffectTable:
    """rows: (key, n, w). The residual logit(win rate) - base is shrunk toward 0.

    Noise variance of an observed logit with n games is about 1 / (n p (1-p)).
    The prior is a mixture: most pairings have no real effect, a fitted share do.
    A residual backed by few games is pulled to ~0; a large, well-supported one survives.
    """
    table = EffectTable()
    if not rows:
        return table
    keys = [k for k, _, _ in rows]
    n = np.array([n for _, n, _ in rows], dtype=float)
    w = np.array([w for _, _, w in rows], dtype=float)
    b = np.array([base_logit(k) for k in keys], dtype=float)
    p0 = 1 / (1 + np.exp(-b))
    p_hat = (w + 0.5) / (n + 1)
    r = np.log(p_hat / (1 - p_hat)) - b
    v = 1 / (n * p0 * (1 - p0))

    table.pooled = fit_prior(r, v, n)
    groups = [group_of(k) for k in keys]
    index: dict = {}
    for i, g in enumerate(groups):
        index.setdefault(g, []).append(i)
    mean = np.empty_like(r)
    var = np.empty_like(r)
    for g, idx in index.items():
        idx = np.array(idx)
        enough = int((n[idx] >= MIN_FIT_GAMES).sum())
        prior = fit_prior(r[idx], v[idx], n[idx]) if enough >= 30 else table.pooled
        table.priors[g] = prior
        mean[idx], var[idx] = posterior(prior, r[idx], v[idx])
    table.effects = {k: Effect(float(m), float(s), int(c)) for k, m, s, c in zip(keys, mean, var, n)}
    return table


# ------------------------------------------------------------------- model
class DraftModel:
    name = "v1 (step-by-step scorer)"

    def __init__(self, con, where: str = "TRUE"):
        src = f"(SELECT * FROM p WHERE {where})"
        q = lambda sql: con.execute(sql).fetchall()

        champ_rows = q(f"SELECT champion, role, count(*), sum(win::INT) FROM {src} GROUP BY 1, 2")
        self.strength = shrink([((c, r), n, w) for c, r, n, w in champ_rows],
                               base_logit=lambda k: 0.0, group_of=lambda k: "all")
        self.role_games = {(c, r): n for c, r, n, _ in champ_rows}
        role_totals: dict[str, int] = {}
        for (c, r), n in self.role_games.items():
            role_totals[r] = role_totals.get(r, 0) + n
        self.role_share = {(c, r): n / role_totals[r] for (c, r), n in self.role_games.items()}

        th = lambda c, r: self.strength.get((c, r), "all").mean
        syn_rows = q(f"""SELECT a.champion, a.role, b.champion, b.role, count(*), sum(a.win::INT)
                         FROM {src} a JOIN {src} b ON a.match_id = b.match_id AND a.team_id = b.team_id
                         AND a.champion <> b.champion GROUP BY 1, 2, 3, 4""")
        self.synergy = shrink([((c, rc, a, ra), n, w) for c, rc, a, ra, n, w in syn_rows],
                              base_logit=lambda k: th(k[0], k[1]) + th(k[2], k[3]),
                              group_of=lambda k: (k[1], k[3]))
        vs_rows = q(f"""SELECT a.champion, a.role, b.champion, b.role, count(*), sum(a.win::INT)
                        FROM {src} a JOIN {src} b ON a.match_id = b.match_id AND a.team_id <> b.team_id
                        GROUP BY 1, 2, 3, 4""")
        self.matchup = shrink([((c, rc, e, re), n, w) for c, rc, e, re, n, w in vs_rows],
                              base_logit=lambda k: th(k[0], k[1]) - th(k[2], k[3]),
                              group_of=lambda k: (k[1], k[3]))
        blue = q(f"SELECT avg(win::INT) FROM {src} WHERE team_id = 100")[0][0] or 0.5
        self.blue_logit = logit(min(max(blue, 0.01), 0.99))

    def th(self, c, r) -> Effect:
        return self.strength.get((c, r), "all")

    def syn(self, c, rc, a, ra) -> Effect:
        return self.synergy.get((c, rc, a, ra), (rc, ra))

    def vs(self, c, rc, e, re) -> Effect:
        return self.matchup.get((c, rc, e, re), (rc, re))


def load_best_model(con, data_dir):
    """v2 (joint model) if `draft.py tune` found it better than v1 on held-out matches, else v1."""
    import joint
    tuning = joint.load_tuning(data_dir)
    if tuning and tuning.get("use_v2"):
        return joint.JointModel(joint.load_games(con), tuning["params"])
    return DraftModel(con)


# ---------------------------------------------------------------- scoring
@dataclass
class Score:
    champion: str
    logit: float
    var: float
    risk: float                     # log-odds the worst likely counter could cost you
    worst_counter: str | None
    parts: list[tuple[str, float]]  # (label, log-odds contribution)
    games: int

    @property
    def winrate(self) -> float:
        return 100 * sigmoid(self.logit)

    @property
    def plus_minus(self) -> float:
        return 1.96 * math.sqrt(self.var) * PTS


def mixture(effects_with_p: list[tuple[float, Effect]]) -> tuple[float, float]:
    """Expected effect when the key is uncertain (e.g. the enemy's role), and the
    estimation variance only. Not knowing the role yet is a scenario question, not a
    data-quality one, so it is shown through the lane probabilities, not the ±."""
    mean = sum(p * e.mean for p, e in effects_with_p)
    var = sum(p * e.var for p, e in effects_with_p)
    return mean, var


def score_candidates(model: DraftModel, role: str, allies: dict[str, dict[str, float]],
                     enemies: dict[str, dict[str, float]], unavailable: set[str],
                     pool: list[str] | None = None) -> list[Score]:
    """allies / enemies: champion -> {role: probability}."""
    lane_taken = sum(dist.get(role, 0.0) for dist in enemies.values())
    p_open = max(0.0, 1.0 - lane_taken)
    # plausible lane opponents still to come, by how often they're played in this role
    opponents = {c: s for (c, r), s in model.role_share.items()
                 if r == role and s >= MIN_OPP_SHARE and c not in unavailable}
    total_share = sum(opponents.values()) or 1.0

    candidates = pool if pool else [c for (c, r), n in model.role_games.items()
                                    if r == role and n >= MIN_ROLE_GAMES]
    scores = []
    for c in candidates:
        if c in unavailable:
            continue
        t = model.th(c, role)
        logit_, var = t.mean, t.var
        parts = [(f"strength in {role.lower()}", t.mean)]

        for a, dist in allies.items():
            m, v = mixture([(p, model.syn(c, role, a, ra)) for ra, p in dist.items() if p > 0])
            logit_ += m
            var += v
            parts.append((f"with {a}", m))

        for e, dist in enemies.items():
            m, v = mixture([(p, model.vs(c, role, e, re)) for re, p in dist.items() if p > 0])
            logit_ += m
            var += v
            p_lane = dist.get(role, 0.0)
            label = f"vs {e}" + (f" ({role.lower()} {p_lane:.0%})" if 0 < p_lane < 0.995 else "")
            parts.append((label, m))

        risk, worst = 0.0, None
        if p_open > 0 and opponents:
            effects = {k: model.vs(c, role, k, role) for k in opponents if k != c}
            if effects:
                exp_unknown = sum(opponents[k] / total_share * e.mean for k, e in effects.items())
                logit_ += p_open * exp_unknown
                parts.append((f"lane opponent not picked yet ({p_open:.0%})", p_open * exp_unknown))
                # Only count a counter when it's clearly negative: the minimum of many noisy
                # estimates is biased downward, so judge each one by mean + 1 sd.
                cautious = {k: e.mean + math.sqrt(e.var) for k, e in effects.items()}
                worst = min(cautious, key=cautious.get)
                risk = p_open * max(0.0, -cautious[worst])
        scores.append(Score(c, logit_, var, risk, worst, parts, model.role_games.get((c, role), 0)))
    return scores


# ---------------------------------------------------------------- helpers
def connect(args):
    return explore.connect(SimpleNamespace(data_dir=args.data_dir, patch=args.patch,
                                           min_tier=args.min_tier, all_matches=False))


def parse_allies(con, items, my_role, role_model):
    """'JarvanIV:JUNGLE' or 'JarvanIV' (role guessed, your own role excluded)."""
    names, fixed = [], {}
    for item in items or []:
        name, _, r = item.partition(":")
        champ = explore.resolve(con, name)
        names.append(champ)
        if r:
            r = r.upper()
            if r not in ROLES:
                sys.exit(f"Unknown role in '{item}'. Use one of {ROLES}")
            fixed[champ] = r
    if not names:
        return {}
    try:
        g = lanes.guess_lanes(names, role_model, fixed, taken={my_role})
    except ValueError as e:
        sys.exit(f"Allies: {e}")
    return g.marginals


def parse_enemies(con, items, fixes, role_model):
    names = [explore.resolve(con, e) for e in items or []]
    fixed = {}
    for item in fixes or []:
        name, _, r = item.partition("=")
        fixed[explore.resolve(con, name)] = r.upper()
    if not names:
        return {}
    try:
        return lanes.guess_lanes(names, role_model, fixed).marginals
    except ValueError as e:
        sys.exit(f"Enemies: {e}")


def risk_label(pts: float) -> str:
    return "low" if pts < 1 else ("medium" if pts < 3 else "high")


# --------------------------------------------------------------- commands
def cmd_suggest(con, args):
    role = args.role.upper()
    role_model = lanes.load_model(con, verbose=False)
    allies = parse_allies(con, args.allies, role, role_model)
    enemies = parse_enemies(con, args.enemies, args.fix, role_model)
    bans = {explore.resolve(con, b) for b in args.bans or []}
    pool = [explore.resolve(con, c) for c in args.pool] if args.pool else None
    model = load_best_model(con, args.data_dir)
    print(f"Model: {model.name}")

    unavailable = bans | set(allies) | set(enemies)
    scores = score_candidates(model, role, allies, enemies, unavailable, pool)
    if not scores:
        sys.exit("No candidate left (check --pool, --bans and --role).")
    scores.sort(key=lambda s: s.logit - args.risk_aversion * s.risk, reverse=True)

    if enemies:
        print("Enemy lanes (guessed):", "  ".join(
            f"{e} {max(d, key=d.get).lower()} {max(d.values()):.0%}" for e, d in enemies.items()))
    p_open = max(0.0, 1 - sum(d.get(role, 0) for d in enemies.values()))
    print(f"Your lane opponent is still to be picked with probability {p_open:.0%}\n")
    print(f"{'#':>2}  {'champion':<13} {'win %':>6} {'±':>5}  {'games':>6}  {'counter risk':<22}  why")
    for i, s in enumerate(scores[: args.top], 1):
        risk_pts = s.risk * PTS
        risk_txt = f"{risk_label(risk_pts)} ({risk_pts:.1f})" + (f" {s.worst_counter}" if risk_pts >= 1 else "")
        reasons = sorted((p for p in s.parts if abs(p[1]) * PTS >= 0.3), key=lambda p: -abs(p[1]))[:3]
        why = ", ".join(f"{label} {PTS * v:+.1f}" for label, v in reasons) or "nothing stands out"
        print(f"{i:>2}  {s.champion:<13} {s.winrate:>5.1f}% {s.plus_minus:>5.1f}  {s.games:>6}  {risk_txt:<22}  {why}")
    print("\nwin % = estimated win rate for this pick in this draft; ± = 95% uncertainty from the data (points)."
          "\ncounter risk = points a clear counter-pick could cost you, if your lane opponent picks after you."
          f"\nRanked by win % minus {args.risk_aversion:g} × counter risk (change with --risk-aversion).")


def cmd_weights(con, args):
    model = load_best_model(con, args.data_dir)
    if not isinstance(model, DraftModel):
        print(f"Model: {model.name}")
        print("Spread of the fitted effects for each role pairing (points), among pairs with 100+ games,")
        print("and how many pairs back it. Bigger = this pairing moves win rates more.\n")
        for title, block in (("Synergy: your role (rows) with an ally in role (columns)", "synergy"),
                             ("Matchups: your role (rows) against an enemy in role (columns)", "matchup")):
            sizes = model.role_pair_sizes(block)
            print(title)
            print(" " * 9 + "".join(f"{r.lower():>13}" for r in ROLES))
            for r1 in ROLES:
                cells = []
                for r2 in ROLES:
                    size, n = sizes.get((r1, r2), (0.0, 0))
                    cells.append(f"{'-':>13}" if n < 10 or size < 0.1 else f"{size:>5.1f} ({n:>4})")
                print(f"{r1.lower():>9}" + "".join(cells))
            print()
        return
    print(f"Model: {model.name}")
    print("How much each role pairing matters, measured on your data.")
    print("Each cell: share of champion pairings with a real effect · typical size of that effect (points).")
    print("'-' = no measurable effect for this role pairing (yet).\n")
    for title, table in (("Synergy: your role (rows) with an ally in role (columns)", model.synergy),
                         ("Matchups: your role (rows) against an enemy in role (columns)", model.matchup)):
        print(title)
        print(" " * 9 + "".join(f"{r.lower():>13}" for r in ROLES))
        for r1 in ROLES:
            cells = []
            for r2 in ROLES:
                if table is model.synergy and r1 == r2:
                    cells.append(f"{'-':>13}")
                else:
                    pr = table.prior((r1, r2))
                    size = PTS * math.sqrt(pr.t1)
                    cells.append(f"{'-':>13}" if size < 1.0 else f"{pr.pi:>6.0%} ·{size:>4.1f}")
            print(f"{r1.lower():>9}" + "".join(cells))
        print()


def predict_blue(model: DraftModel, blue: dict[str, str], red: dict[str, str], parts: set[str]) -> float:
    """Draft-only log-odds that blue wins. Pair effects are averaged over both directions."""
    x = model.blue_logit
    if "strength" in parts:
        x += sum(model.th(c, r).mean for c, r in blue.items()) - sum(model.th(c, r).mean for c, r in red.items())
    if "synergy" in parts:
        for team, sign in ((blue, 1), (red, -1)):
            for c, rc in team.items():
                for a, ra in team.items():
                    if a != c:
                        x += sign * 0.5 * model.syn(c, rc, a, ra).mean
    if "matchups" in parts:
        for c, rc in blue.items():
            for e, re in red.items():
                x += 0.5 * (model.vs(c, rc, e, re).mean - model.vs(e, re, c, rc).mean)
    return x


def metrics(preds: list[tuple[float, int]]) -> tuple[float, float, float]:
    n = len(preds)
    acc = sum((p > 0.5) == bool(y) for p, y in preds) / n
    ll = -sum(math.log(p if y else 1 - p) for p, y in preds) / n
    pos = sorted(preds, key=lambda t: t[0])
    rank_sum, n_pos = 0.0, 0
    for i, (p, y) in enumerate(pos, 1):
        if y:
            rank_sum += i
            n_pos += 1
    n_neg = n - n_pos
    auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg) if n_pos and n_neg else float("nan")
    return acc, auc, ll


def cmd_evaluate(con, args):
    """Learn on 80% of matches, predict the winner of the other 20% from the draft alone."""
    model = DraftModel(con, where="hash(match_id) % 5 <> 0")
    rows = con.execute("""SELECT match_id, team_id, champion, role, win FROM p
                          WHERE hash(match_id) % 5 = 0""").fetchall()
    games: dict[str, dict] = {}
    for mid, team, c, r, win in rows:
        g = games.setdefault(mid, {100: {}, 200: {}, "blue_win": None})
        g[team][c] = r
        if team == 100:
            g["blue_win"] = int(win)
    games = {k: g for k, g in games.items() if len(g[100]) == 5 and len(g[200]) == 5}
    if len(games) < 100:
        sys.exit(f"Only {len(games)} held-out matches: collect more first.")

    print(f"Learned on ~80% of matches, predicting the winner of {len(games)} held-out matches "
          f"from the draft alone.\n")
    print(f"{'model':<34} {'accuracy':>9} {'AUC':>6} {'log-loss':>9}")
    for name, parts in (("side only (blue/red)", set()),
                        ("+ champion strength", {"strength"}),
                        ("+ synergies", {"strength", "synergy"}),
                        ("+ matchups (full scorer)", {"strength", "synergy", "matchups"})):
        preds = [(sigmoid(predict_blue(model, g[100], g[200], parts)), g["blue_win"]) for g in games.values()]
        acc, auc, ll = metrics(preds)
        print(f"{name:<34} {acc:>8.1%} {auc:>6.3f} {ll:>9.4f}")
    print("\nLower log-loss is better (0.6931 = coin flip). For reference, a commercial whole-draft model"
          "\nreports about 57% accuracy. With few matches, differences of ~1 point are noise.")


def cmd_tune(con, args):
    import joint
    try:
        joint.tune(con, args.data_dir, filters={"patch": args.patch, "min_tier": args.min_tier})
    except ValueError as e:
        sys.exit(str(e))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--patch", nargs="+")
    ap.add_argument("--min-tier")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suggest")
    s.add_argument("--role", required=True, choices=ROLES + [r.lower() for r in ROLES])
    s.add_argument("--allies", nargs="*", help="Ally picks, e.g. JarvanIV:JUNGLE Leona:SUPPORT (role optional)")
    s.add_argument("--enemies", nargs="*", help="Enemy picks (roles are guessed)")
    s.add_argument("--fix", nargs="*", help="Enemy roles you know, e.g. Malphite=TOP")
    s.add_argument("--bans", nargs="*")
    s.add_argument("--pool", nargs="*", help="Only consider these champions (your champion pool)")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--risk-aversion", type=float, default=0.5,
                   help="How much the counter risk lowers the ranking (0 = ignore, 1 = full)")
    sub.add_parser("weights")
    sub.add_parser("evaluate")
    sub.add_parser("tune", help="Fit the joint model (v2), choose its penalties, compare with v1 on held-out matches")
    args = ap.parse_args(argv)

    con = connect(args)
    {"suggest": cmd_suggest, "weights": cmd_weights, "evaluate": cmd_evaluate, "tune": cmd_tune}[args.cmd](con, args)


if __name__ == "__main__":
    main()
