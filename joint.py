"""Joint draft model (v2-A): one regularized logistic regression on whole matches.

v1 (draft.DraftModel) estimates champion strength first, then pair effects as
leftovers. A strong synergy then inflates a champion's strength and leaks small
fake effects elsewhere. Here everything is fitted at once, so each win is
credited once, to whatever explains it best:

    logit P(blue wins) = side
                       + sum over blue (champion, role) - sum over red (champion, role)
                       + sum over blue ally pairs       - sum over red ally pairs
                       + sum over blue-vs-red matchups (antisymmetric: A vs B = -(B vs A))

Each block has its own L2 penalty (how far its effects may move from 0). The
penalties are chosen on a validation split by `python draft.py tune`, and the
model is only used if it beats v1 on held-out matches.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from draft import Effect, PTS, metrics, sigmoid

BLOCKS = ("strength", "synergy", "matchup")
PARAMS_FILE = "v2.json"


# ------------------------------------------------------------------ data
def load_games(con, where: str = "TRUE") -> list[dict]:
    """One dict per complete match: blue/red {champion: role}, blue_win, split (0-4)."""
    rows = con.execute(f"""SELECT match_id, hash(match_id) % 5, team_id, champion, role, win
                           FROM p WHERE {where}""").fetchall()
    games: dict[str, dict] = {}
    for mid, split, team, c, r, win in rows:
        g = games.setdefault(mid, {"id": mid, "split": int(split), 100: {}, 200: {}, "blue_win": 0})
        g[team][c] = r
        if team == 100:
            g["blue_win"] = int(win)
    return [g for g in games.values() if len(g[100]) == 5 and len(g[200]) == 5]


def ally_key(c1, r1, c2, r2):
    return tuple(sorted(((c1, r1), (c2, r2))))


def vs_key(c1, r1, c2, r2):
    """Canonical key and sign: the coefficient is stored for the first (champion, role)."""
    a, b = (c1, r1), (c2, r2)
    return ((a, b), 1.0) if a < b else ((b, a), -1.0)


def _match_features(g):
    """Yield (block, key, value) for one match, from blue's point of view."""
    blue, red = list(g[100].items()), list(g[200].items())
    for c, r in blue:
        yield "strength", (c, r), 1.0
    for c, r in red:
        yield "strength", (c, r), -1.0
    for team, sign in ((blue, 1.0), (red, -1.0)):
        for i in range(5):
            for j in range(i + 1, 5):
                yield "synergy", ally_key(*team[i], *team[j]), sign
    for cb, rb in blue:
        for cr, rr in red:
            key, sign = vs_key(cb, rb, cr, rr)
            yield "matchup", key, sign


class Design:
    """Column vocabulary learned on the fitting games. Pairs need min_pair_games to get a column."""

    def __init__(self, games: list[dict], min_pair_games: int = 10):
        counts: dict = {}
        for g in games:
            for block, key, _ in _match_features(g):
                counts[(block, key)] = counts.get((block, key), 0) + 1
        self.columns = {}
        self.block_of = []
        self.counts = []
        for (block, key), n in counts.items():
            if block == "strength" or n >= min_pair_games:
                self.columns[(block, key)] = len(self.block_of)
                self.block_of.append(block)
                self.counts.append(n)
        self.block_of = np.array(self.block_of)
        self.counts = np.array(self.counts, dtype=float)

    def matrix(self, games: list[dict]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for i, g in enumerate(games):
            for block, key, v in _match_features(g):
                j = self.columns.get((block, key))
                if j is not None:
                    rows.append(i)
                    cols.append(j)
                    vals.append(v)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(games), len(self.block_of)))

    def scale_vector(self, scales: dict[str, float]) -> np.ndarray:
        return np.array([scales[b] for b in self.block_of], dtype=float)


def _fit(X, y, C: float, s: np.ndarray, penalty: str = "l2", quick: bool = False):
    """Penalized logistic regression; block b gets a penalty scaled by s_b (s_b = 0 drops the block).

    l2: normal prior, every effect is pulled toward 0 in proportion.
    l1: Laplace prior, small effects go exactly to 0 while big ones are pulled less, which suits
        drafts where most pairings don't matter and a few matter a lot.
    """
    Xs = X @ sparse.diags(s)
    if penalty == "l1":
        lr = LogisticRegression(C=C, l1_ratio=1.0, solver="saga",
                                max_iter=150 if quick else 1000, tol=1e-3 if quick else 1e-4)
    else:
        lr = LogisticRegression(C=C, l1_ratio=0.0, solver="lbfgs", max_iter=3000, tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        lr.fit(Xs, y)
    return lr.coef_[0] * s, float(lr.intercept_[0])


def prior_variance(penalty: str, C: float, scale: float) -> float:
    """Variance of the prior implied by the penalty, for the uncertainty (±) shown to the user."""
    return 2 * (C * scale) ** 2 if penalty == "l1" else C * scale ** 2


def _logloss(X, y, w, b) -> float:
    p = 1 / (1 + np.exp(-(X @ w + b)))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ----------------------------------------------------------------- model
class JointModel:
    """Same interface as draft.DraftModel: th(), syn(), vs(), role_games, role_share, blue_logit."""

    name = "v2 (joint model)"

    def __init__(self, games: list[dict], params: dict):
        self.params = params
        design = Design(games, params.get("min_pair_games", 10))
        X = design.matrix(games)
        y = np.array([g["blue_win"] for g in games])
        scales = {"strength": 1.0, "synergy": params["scale_synergy"], "matchup": params["scale_matchup"]}
        s = design.scale_vector(scales)
        penalty = params.get("penalty", "l2")
        w, b = _fit(X, y, params["C"], s, penalty)
        self.blue_logit = b

        # Laplace approximation: posterior precision ~ games * p(1-p) + prior precision
        self.prior_var = {blk: prior_variance(penalty, params["C"], scales[blk]) for blk in BLOCKS}
        self.effects: dict[str, dict] = {blk: {} for blk in BLOCKS}
        for (block, key), j in design.columns.items():
            pv = self.prior_var[block]
            var = 0.0 if pv == 0 else 1.0 / (0.25 * design.counts[j] + 1.0 / pv)
            self.effects[block][key] = Effect(float(w[j]), var, int(design.counts[j]))

        role_games: dict = {}
        for g in games:
            for team in (100, 200):
                for c, r in g[team].items():
                    role_games[(c, r)] = role_games.get((c, r), 0) + 1
        self.role_games = role_games
        totals: dict = {}
        for (c, r), n in role_games.items():
            totals[r] = totals.get(r, 0) + n
        self.role_share = {(c, r): n / totals[r] for (c, r), n in role_games.items()}

    def _get(self, block, key) -> Effect:
        return self.effects[block].get(key) or Effect(0.0, self.prior_var[block], 0)

    def th(self, c, r) -> Effect:
        return self._get("strength", (c, r))

    def syn(self, c, rc, a, ra) -> Effect:
        return self._get("synergy", ally_key(c, rc, a, ra))

    def vs(self, c, rc, e, re) -> Effect:
        key, sign = vs_key(c, rc, e, re)
        eff = self._get("matchup", key)
        return Effect(sign * eff.mean, eff.var, eff.n)

    def role_pair_sizes(self, block: str, min_games: int = 100) -> dict[tuple[str, str], tuple[float, int]]:
        """Spread (sd, in points) of fitted effects per role pairing, and how many pairs back it."""
        groups: dict = {}
        for key, e in self.effects[block].items():
            if e.n >= min_games:
                (_, r1), (_, r2) = key
                groups.setdefault((r1, r2), []).append(e.mean)
                groups.setdefault((r2, r1), []).append(e.mean)
        return {k: (PTS * float(np.std(v)), len(v)) for k, v in groups.items()}


# ------------------------------------------------------------------ tune
C_GRID = {"l2": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1], "l1": [0.003, 0.01, 0.03, 0.1, 0.3]}
SCALE_GRID = [0.0, 0.5, 1.0, 2.0, 4.0]


def tune(con, data_dir: str | Path, filters: dict, say=print) -> dict:
    """Pick penalties on a validation split, then compare v1 and v2 on untouched test matches."""
    import draft  # local import: draft imports nothing from here

    games = load_games(con)
    test = [g for g in games if g["split"] == 0]
    val = [g for g in games if g["split"] == 1]
    train = [g for g in games if g["split"] >= 2]
    if len(val) < 200 or len(test) < 200:
        raise ValueError(f"Not enough matches to tune ({len(games)}). Collect more first.")
    say(f"{len(train)} matches to fit, {len(val)} to choose the penalties, {len(test)} held out for the final test\n")

    design = Design(train)
    X_tr, X_val = design.matrix(train), design.matrix(val)
    y_tr = np.array([g["blue_win"] for g in train])
    y_val = np.array([g["blue_win"] for g in val])
    trials = []

    def score(pen, C, syn, mat):
        s = design.scale_vector({"strength": 1.0, "synergy": syn, "matchup": mat})
        w, b = _fit(X_tr, y_tr, C, s, pen, quick=True)
        ll = _logloss(X_val, y_val, w, b)
        trials.append({"penalty": pen, "C": C, "scale_synergy": syn, "scale_matchup": mat, "val_logloss": ll})
        say(f"  {pen}  C={C:<7g} synergy={syn:<4g} matchups={mat:<4g} -> validation log-loss {ll:.5f}")
        return ll

    best = None
    for pen in ("l2", "l1"):
        grid = C_GRID[pen]
        say(f"{pen.upper()} penalty. Step 1: champion strength only")
        C = min(grid, key=lambda c: score(pen, c, 0.0, 0.0))
        say(f"{pen.upper()} penalty. Step 2: add synergies")
        syn = min(SCALE_GRID, key=lambda sc: score(pen, C, sc, 0.0))
        say(f"{pen.upper()} penalty. Step 3: add matchups")
        mat = min(SCALE_GRID, key=lambda sc: score(pen, C, syn, sc))
        say(f"{pen.upper()} penalty. Step 4: re-check the overall penalty")
        i = grid.index(C)
        C = min([grid[k] for k in (i - 1, i, i + 1) if 0 <= k < len(grid)], key=lambda c: score(pen, c, syn, mat))
        ll = min(t["val_logloss"] for t in trials if t["penalty"] == pen and t["C"] == C
                 and t["scale_synergy"] == syn and t["scale_matchup"] == mat)
        if best is None or ll < best[0]:
            best = (ll, pen, C, syn, mat)
    _, best_pen, best_C, best_syn, best_mat = best
    params = {"penalty": best_pen, "C": best_C, "scale_synergy": best_syn, "scale_matchup": best_mat,
              "min_pair_games": 10}

    # Final comparison on untouched test matches, both models fitted on train + validation
    fit_games = train + val
    v2 = JointModel(fit_games, params)
    v1 = draft.DraftModel(con, where="hash(match_id) % 5 <> 0")
    rows = {}
    for name, model in (("v1 (current scorer)", v1), ("v2 (joint model)", v2)):
        preds = [(sigmoid(draft.predict_blue(model, g[100], g[200], {"strength", "synergy", "matchups"})),
                  g["blue_win"]) for g in test]
        rows[name] = metrics(preds)
    v2_only_strength = JointModel(fit_games, {**params, "scale_synergy": 0.0, "scale_matchup": 0.0})
    preds = [(sigmoid(draft.predict_blue(v2_only_strength, g[100], g[200], {"strength"})), g["blue_win"])
             for g in test]
    rows["v2, strength only"] = metrics(preds)

    say(f"\nChosen: {best_pen.upper()} penalty, C={best_C:g}, synergy scale={best_syn:g}, matchup scale={best_mat:g}"
        f"  (0 = the block doesn't help and is switched off)\n")
    say(f"Final test on {len(test)} matches never used for fitting or tuning:\n")
    say(f"{'model':<24} {'accuracy':>9} {'AUC':>6} {'log-loss':>9}")
    for name, (acc, auc, ll) in rows.items():
        say(f"{name:<24} {acc:>8.1%} {auc:>6.3f} {ll:>9.4f}")
    use_v2 = rows["v2 (joint model)"][2] < rows["v1 (current scorer)"][2]
    say(f"\n-> {'v2 wins: suggest and the draft page will use it.' if use_v2 else 'v1 stays: v2 did not beat it.'}")

    result = {
        "params": params, "use_v2": use_v2, "filters": filters,
        "tuned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "matches": len(games), "trials": trials,
        "test": {k: {"accuracy": a, "auc": u, "logloss": l} for k, (a, u, l) in rows.items()},
    }
    out = Path(data_dir) / "models"
    out.mkdir(parents=True, exist_ok=True)
    (out / PARAMS_FILE).write_text(json.dumps(result, indent=1))
    return result


def load_tuning(data_dir: str | Path) -> dict | None:
    path = Path(data_dir) / "models" / PARAMS_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
