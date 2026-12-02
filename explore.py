"""Explore the match data with DuckDB.

Every win rate comes with a 95% Wilson confidence interval, so small samples
show up as wide intervals instead of misleading numbers.

    python explore.py summary
    python explore.py sparsity
    python explore.py champions --role MID
    python explore.py duos --min-games 200
    python explore.py duos --champion Orianna --sort worst
    python explore.py counters --champion Ahri
    python explore.py comp --allies Orianna JarvanIV --enemies Yasuo

Common filters (put them before the command):
    --patch 26.22 26.23     only these patches
    --min-tier MASTER       only matches seeded from this tier or above
    --all-matches           include matches with missing roles
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

import duckdb

ROLES = ["TOP", "JUNGLE", "MID", "BOT", "SUPPORT"]
TIER_ORDER = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND",
              "MASTER", "GRANDMASTER", "CHALLENGER"]

# 95% Wilson score interval, in percent
MACROS = """
CREATE OR REPLACE MACRO wilson_lo(w, n) AS
  100 * ((w/n + 1.9208/n - 1.96*sqrt((w/n)*(1 - w/n)/n + 0.9604/(n*n))) / (1 + 3.8416/n));
CREATE OR REPLACE MACRO wilson_hi(w, n) AS
  100 * ((w/n + 1.9208/n + 1.96*sqrt((w/n)*(1 - w/n)/n + 0.9604/(n*n))) / (1 + 3.8416/n));
CREATE OR REPLACE MACRO logit(p) AS ln(least(greatest(p, 0.01), 0.99) / (1 - least(greatest(p, 0.01), 0.99)));
CREATE OR REPLACE MACRO sigmoid(x) AS 1 / (1 + exp(-x));
"""


def connect(args) -> duckdb.DuckDBPyConnection:
    pq = Path(args.data_dir) / "parquet"
    files = [pq / f for f in ("matches.parquet", "participants.parquet")]
    if not all(f.exists() and f.stat().st_size > 0 for f in files):
        sys.exit(f"No data in {pq}. Run crawl.py then flatten.py first.")
    con = duckdb.connect()
    con.execute(MACROS)

    where = []
    if not args.all_matches:
        where.append("roles_complete")
    if args.patch:
        where.append("patch IN (" + ",".join(f"'{p}'" for p in args.patch) + ")")
    if args.min_tier:
        tier = args.min_tier.upper()
        if tier not in TIER_ORDER:
            sys.exit(f"Unknown tier {tier}. Use one of {TIER_ORDER}")
        where.append(f"seed_tier_rank >= {TIER_ORDER.index(tier)}")
    cond = " AND ".join(where) or "TRUE"

    con.execute(f"CREATE VIEW m AS SELECT * FROM read_parquet('{pq}/matches.parquet') WHERE {cond}")
    con.execute(f"CREATE VIEW p AS SELECT * FROM read_parquet('{pq}/participants.parquet') "
                f"WHERE match_id IN (SELECT match_id FROM m)")
    con.execute("""CREATE VIEW teams AS
                   SELECT match_id, team_id, bool_or(win) AS win, list(champion ORDER BY champion) AS champs
                   FROM p GROUP BY match_id, team_id""")
    n = con.execute("SELECT count(*) FROM m").fetchall()[0][0]
    if n == 0:
        sys.exit("No matches left after filters.")
    print(f"({n} matches after filters)\n")
    return con


def resolve(con, name: str) -> str:
    """Accept 'jarvan', 'Jarvan IV', 'jarvaniv'... and return the API name ('JarvanIV')."""
    names = [r[0] for r in con.execute("SELECT DISTINCT champion FROM p").fetchall()]
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    by_norm = {norm(c): c for c in names}
    key = norm(name)
    if key in by_norm:
        return by_norm[key]
    starts = [c for k, c in by_norm.items() if k.startswith(key)]
    if len(starts) == 1:
        return starts[0]
    close = difflib.get_close_matches(name, names, n=5, cutoff=0.5) or starts[:5]
    sys.exit(f"Unknown champion '{name}'." + (f" Did you mean: {', '.join(close)}?" if close else ""))


def show(rel, limit: int):
    rel.limit(limit).show(max_rows=limit, max_width=200)


# ------------------------------------------------------------------ commands
def cmd_summary(con, args):
    show(con.sql("""SELECT count(*) AS matches, count(DISTINCT patch) AS patches,
                           min(game_start)::DATE AS first_game, max(game_start)::DATE AS last_game,
                           round(avg(duration_s)/60, 1) AS avg_minutes FROM m"""), 5)
    show(con.sql("SELECT platform, patch, count(*) AS matches FROM m GROUP BY ALL ORDER BY ALL"), 50)
    show(con.sql("""SELECT coalesce(nullif(seed_tier, ''), '?') AS seed_tier, count(*) AS matches
                    FROM m GROUP BY ALL ORDER BY matches DESC"""), 20)
    show(con.sql("""SELECT side, round(100*avg(win::INT), 2) AS winrate
                    FROM (SELECT DISTINCT match_id, side, win FROM p) GROUP BY side"""), 5)


def cmd_sparsity(con, args):
    """How many games does each combination of k same-team champions have?"""
    print("Same-team combinations of k champions and how many games back them:\n")
    combos = {
        1: "SELECT champion AS c FROM p",
        2: """SELECT a.champion || '+' || b.champion AS c FROM p a JOIN p b
              ON a.match_id = b.match_id AND a.team_id = b.team_id AND a.champion < b.champion""",
        3: """SELECT a.champion || '+' || b.champion || '+' || c.champion AS c FROM p a
              JOIN p b ON a.match_id = b.match_id AND a.team_id = b.team_id AND a.champion < b.champion
              JOIN p c ON a.match_id = c.match_id AND a.team_id = c.team_id AND b.champion < c.champion""",
    }
    rows = []
    for k, q in combos.items():
        r = con.execute(f"""SELECT count(*), median(n),
                                   avg((n >= 100)::INT), avg((n >= 1000)::INT)
                            FROM (SELECT c, count(*) AS n FROM ({q}) GROUP BY c)""").fetchall()[0]
        rows.append((k, *r))
    print(f"{'k':>2} {'combos seen':>12} {'median games':>13} {'>=100 games':>12} {'>=1000 games':>13}")
    for k, combos_seen, med, p100, p1000 in rows:
        print(f"{k:>2} {combos_seen:>12,} {med:>13,.0f} {p100:>11.1%} {p1000:>12.1%}")
    print("\nThe drop from k=2 to k=3 is why exact team-level win rates need shrinkage.")


def cmd_champions(con, args):
    role = f"AND role = '{args.role.upper()}'" if args.role else ""
    show(con.sql(f"""
        WITH total AS (SELECT count(*) AS n FROM m)
        SELECT champion, role, count(*) AS games,
               round(100.0 * count(*) / any_value(total.n), 1) AS pick_pct,
               round(100 * avg(win::INT), 1) AS winrate,
               round(wilson_lo(sum(win::INT), count(*)), 1) AS ci_low,
               round(wilson_hi(sum(win::INT), count(*)), 1) AS ci_high
        FROM p, total WHERE TRUE {role}
        GROUP BY champion, role HAVING count(*) >= {args.min_games}
        ORDER BY games DESC"""), args.limit)


def cmd_duos(con, args):
    """Same-team pairs. synergy = observed win rate minus what the two champions'
    individual win rates predict (added on the log-odds scale)."""
    champ_filter = ""
    if args.champion:
        c = resolve(con, args.champion)
        champ_filter = f"WHERE c1 = '{c}' OR c2 = '{c}'"
    order = "synergy_pts DESC" if args.sort == "best" else "synergy_pts ASC"
    show(con.sql(f"""
        WITH cw AS (SELECT champion, avg(win::INT) AS wr FROM p GROUP BY champion),
        pairs AS (
            SELECT a.champion AS c1, b.champion AS c2, count(*) AS n, sum(a.win::INT) AS w
            FROM p a JOIN p b ON a.match_id = b.match_id AND a.team_id = b.team_id AND a.champion < b.champion
            GROUP BY 1, 2 HAVING count(*) >= {args.min_games})
        SELECT c1, c2, n AS games,
               round(100.0 * w / n, 1) AS winrate,
               round(wilson_lo(w, n), 1) AS ci_low, round(wilson_hi(w, n), 1) AS ci_high,
               round(100 * sigmoid(logit(x.wr) + logit(y.wr)), 1) AS expected,
               round(100.0 * w / n - 100 * sigmoid(logit(x.wr) + logit(y.wr)), 1) AS synergy_pts,
               (100 * sigmoid(logit(x.wr) + logit(y.wr)) NOT BETWEEN wilson_lo(w, n) AND wilson_hi(w, n))
                   AS clear_signal
        FROM pairs JOIN cw x ON x.champion = c1 JOIN cw y ON y.champion = c2
        {champ_filter}
        ORDER BY {order}"""), args.limit)


def cmd_counters(con, args):
    c = resolve(con, args.champion)
    role_filter = f"AND a.role = '{args.role.upper()}'" if args.role else ""
    lane = "" if args.any_role else "AND a.role = b.role"
    label = "any enemy" if args.any_role else "lane opponent"
    print(f"{c} against each {label} (positive delta = {c} does better than usual):\n")
    show(con.sql(f"""
        WITH base AS (SELECT avg(win::INT) AS wr FROM p a WHERE champion = '{c}' {role_filter}),
        vs AS (
            SELECT b.champion AS opponent, count(*) AS n, sum(a.win::INT) AS w
            FROM p a JOIN p b ON a.match_id = b.match_id AND a.team_id <> b.team_id {lane}
            WHERE a.champion = '{c}' {role_filter}
            GROUP BY 1 HAVING count(*) >= {args.min_games})
        SELECT opponent, n AS games, round(100.0 * w / n, 1) AS winrate,
               round(wilson_lo(w, n), 1) AS ci_low, round(wilson_hi(w, n), 1) AS ci_high,
               round(100.0 * w / n - 100 * base.wr, 1) AS delta_pts
        FROM vs, base ORDER BY delta_pts {'DESC' if args.sort == 'best' else 'ASC'}"""), args.limit)


def cmd_comp(con, args):
    allies = [resolve(con, a) for a in args.allies]
    enemies = [resolve(con, e) for e in (args.enemies or [])]
    ally_list = "[" + ",".join(f"'{a}'" for a in allies) + "]"
    enemy_cond = ("AND list_has_all(b.champs, [" + ",".join(f"'{e}'" for e in enemies) + "])") if enemies else ""
    n, w = con.execute(f"""
        SELECT count(*), coalesce(sum(a.win::INT), 0)
        FROM teams a JOIN teams b ON a.match_id = b.match_id AND a.team_id <> b.team_id
        WHERE list_has_all(a.champs, {ally_list}) {enemy_cond}""").fetchall()[0]
    desc = " + ".join(allies) + (f"  vs  {' + '.join(enemies)}" if enemies else "")
    print(desc)
    if n == 0:
        print("  No game with this exact situation in the data.")
        return
    lo, hi = con.execute(f"SELECT wilson_lo({w}::DOUBLE, {n}), wilson_hi({w}::DOUBLE, {n})").fetchall()[0]
    print(f"  {n} games, win rate {100 * w / n:.1f}%  (95% CI {lo:.1f}–{hi:.1f}%)")
    if n < 100:
        print("  Fewer than 100 games: treat this number as a rough hint, not a fact.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--patch", nargs="+")
    ap.add_argument("--min-tier")
    ap.add_argument("--all-matches", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("summary")
    sub.add_parser("sparsity")
    s = sub.add_parser("champions")
    s.add_argument("--role", choices=ROLES + [r.lower() for r in ROLES])
    s.add_argument("--min-games", type=int, default=50)
    s.add_argument("--limit", type=int, default=40)
    s = sub.add_parser("duos")
    s.add_argument("--champion")
    s.add_argument("--min-games", type=int, default=100)
    s.add_argument("--sort", choices=["best", "worst"], default="best")
    s.add_argument("--limit", type=int, default=25)
    s = sub.add_parser("counters")
    s.add_argument("--champion", required=True)
    s.add_argument("--role", choices=ROLES + [r.lower() for r in ROLES])
    s.add_argument("--any-role", action="store_true", help="All enemies, not just the lane opponent")
    s.add_argument("--min-games", type=int, default=30)
    s.add_argument("--sort", choices=["best", "worst"], default="best")
    s.add_argument("--limit", type=int, default=25)
    s = sub.add_parser("comp")
    s.add_argument("--allies", nargs="+", required=True)
    s.add_argument("--enemies", nargs="*")

    args = ap.parse_args(argv)
    con = connect(args)
    {"summary": cmd_summary, "sparsity": cmd_sparsity, "champions": cmd_champions, "duos": cmd_duos,
     "counters": cmd_counters, "comp": cmd_comp}[args.cmd](con, args)


if __name__ == "__main__":
    main()
