"""Draft assistant page.

    streamlit run app.py

Then open http://localhost:8501 in your browser (also works from Windows when
running inside WSL). Set LOL_DRAFT_DATA to use another data folder.
"""

from __future__ import annotations

import io
import os
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import duckdb
import streamlit as st

from dotenv import load_dotenv

import draft
import lanes
import mypool
from riot_client import PLATFORM_TO_REGION, KeyExpiredError, RiotAPIError, RiotClient

load_dotenv()

ROLES = lanes.ROLES
TIERS = ["Any", "EMERALD", "DIAMOND", "MASTER", "GRANDMASTER", "CHALLENGER"]
DATA_DIR = os.environ.get("LOL_DRAFT_DATA", "data")
NONE = "—"

st.set_page_config(page_title="lol-draft", layout="wide")


@st.cache_data(show_spinner=False)
def available_patches(data_dir: str) -> list[str]:
    path = Path(data_dir) / "parquet" / "matches.parquet"
    if not path.exists():
        return []
    rows = duckdb.sql(f"SELECT DISTINCT patch FROM read_parquet('{path}') ORDER BY patch DESC").fetchall()
    return [r[0] for r in rows]


@st.cache_resource(show_spinner="Loading matches and fitting the model…")
def load_models(data_dir: str, patches: tuple[str, ...], min_tier: str | None, data_stamp: tuple):
    """data_stamp changes when the data or the tuning result changes, which refreshes the cache."""
    args = SimpleNamespace(data_dir=data_dir, patch=list(patches) or None, min_tier=min_tier)
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            con = draft.connect(args)
            n_matches = con.execute("SELECT count(*) FROM m").fetchall()[0][0]
            model = draft.load_best_model(con, data_dir)
            role_model = lanes.load_model(con, verbose=False)
    except SystemExit as e:
        return None, None, [], 0, str(e)
    champions = sorted({c for c, _ in model.role_games})
    return model, role_model, champions, n_matches, None


# ---------------------------------------------------------------- sidebar
patches = available_patches(DATA_DIR)
if not patches:
    st.error(f"No data in `{DATA_DIR}/parquet`. Run `crawl.py` then `flatten.py` first.")
    st.stop()

with st.sidebar:
    st.header("Data")
    chosen_patches = st.multiselect("Patches", patches, default=patches[:1], key="patches",
                                    help="Game version as Riot reports it (16.23 = patch 26.23).")
    tier = st.selectbox("Minimum rank (seed ladder)", TIERS, index=0)
    st.header("Settings")
    risk_aversion = st.slider("Risk aversion", 0.0, 1.0, 0.5, 0.1,
                              help="How much the counter risk lowers a pick's ranking. "
                                   "0 = ignore it, 1 = subtract it fully.")
    top_n = st.slider("Suggestions shown", 5, 30, 10, 1)
    sort_by = st.radio("Sort by", ["Best guess", "Safe"], horizontal=True, key="sort_by",
                       help="Best guess = highest estimated win rate. Safe = highest win rate you can count on "
                            "(estimate minus its uncertainty), which favours picks backed by more games.")

def data_stamp(data_dir: str) -> tuple:
    files = [Path(data_dir) / "parquet" / "participants.parquet", Path(data_dir) / "models" / "v2.json"]
    return tuple(f.stat().st_mtime if f.exists() else 0.0 for f in files)


model, role_model, champions, n_matches, error = load_models(
    DATA_DIR, tuple(chosen_patches), None if tier == "Any" else tier, data_stamp(DATA_DIR))
if error:
    st.error(error)
    st.stop()

with st.sidebar:
    st.caption(f"{n_matches:,} matches loaded · model: {model.name}")
    st.header("You")
    platforms = sorted(PLATFORM_TO_REGION)
    platform = st.selectbox("Region", platforms, index=platforms.index("euw1"), key="platform")
    profile = mypool.load_profile(DATA_DIR, platform)
    riot_id = st.text_input("Riot ID", value=profile["riot_id"] if profile else "", placeholder="Name#EUW",
                            key="riot_id")
    n_games = st.slider("Recent ranked games to read", 20, 100, 50, 10, key="n_games")
    if st.button("Load my games", key="load_me"):
        bar = st.progress(0.0, text="Looking up your account…")
        try:
            client = RiotClient(os.getenv("RIOT_API_KEY", ""), platform)
            mypool.fetch_profile(client, riot_id, DATA_DIR, n_games,
                                 progress=lambda i, n: bar.progress(i / n, text=f"Reading your games {i}/{n}"))
            st.rerun()
        except (ValueError, KeyExpiredError, RiotAPIError) as e:
            bar.empty()
            st.error(str(e))
    if profile:
        st.caption(f"{profile['riot_id']}: {profile['games_read']} games read ({profile['fetched_at'][:10]})")
    only_mine = st.toggle("Only champions I play in this role", value=profile is not None, key="only_mine",
                          disabled=profile is None)
    st.header("Your champion pool")
    pool = st.multiselect("Also consider these (optional)", champions, key="pool")

# ------------------------------------------------------------------- draft
st.subheader("Draft assistant")
my_role = st.radio("Your role", ROLES, index=2, horizontal=True, key="role")

col_allies, col_enemies, col_bans = st.columns([1, 1.3, 1])
allies: dict[str, dict[str, float]] = {}
with col_allies:
    st.markdown("**Your team**")
    for r in ROLES:
        if r == my_role:
            continue
        c = st.selectbox(r.capitalize(), [NONE] + champions, key=f"ally_{r}")
        if c != NONE:
            allies[c] = {r: 1.0}

enemy_names: list[str] = []
enemy_fixed: dict[str, str] = {}
with col_enemies:
    st.markdown("**Enemy team** (roles are guessed)")
    for i in range(5):
        a, b = st.columns([2, 1])
        c = a.selectbox(f"Enemy {i + 1}", [NONE] + champions, key=f"enemy_{i}")
        known = b.selectbox("Role if known", ["?"] + ROLES, key=f"enemy_role_{i}")
        if c != NONE:
            enemy_names.append(c)
            if known != "?":
                enemy_fixed[c] = known

with col_bans:
    st.markdown("**Bans**")
    bans = set(st.multiselect("Banned champions", champions, max_selections=10, key="bans"))

picked = list(allies) + enemy_names
duplicates = {c for c in picked if picked.count(c) > 1} | (set(picked) & bans)
if duplicates:
    st.error(f"Picked or banned twice: {', '.join(sorted(duplicates))}")
    st.stop()

enemies: dict[str, dict[str, float]] = {}
if enemy_names:
    try:
        enemies = lanes.guess_lanes(enemy_names, role_model, enemy_fixed).marginals
    except ValueError as e:
        st.error(f"Enemy roles: {e}")
        st.stop()

# ---------------------------------------------------------------- results
st.divider()
p_open = max(0.0, 1.0 - sum(d.get(my_role, 0.0) for d in enemies.values()))
m1, m2 = st.columns([1, 2])
m1.metric("Your lane opponent not picked yet", f"{p_open:.0%}")
if enemies:
    lines = []
    for e, dist in enemies.items():
        top = sorted(dist.items(), key=lambda x: -x[1])
        lines.append(f"**{e}**: " + " · ".join(f"{r.lower()} {p:.0%}" for r, p in top if p >= 0.05))
    m2.markdown("Enemy lanes  \n" + "  \n".join(lines))
else:
    m2.markdown("No enemy picked yet: suggestions favour safe blind picks.")

mine = mypool.pool_for_role(profile, my_role)
mastery = (profile or {}).get("mastery", {})
candidates = set(pool)
if only_mine and profile:
    if mine:
        candidates |= set(mine)
    else:
        st.info(f"You have no recent ranked games in {my_role.lower()}: showing all champions.")
unavailable = bans | set(allies) | set(enemies)
scores = draft.score_candidates(model, my_role, allies, enemies, unavailable, sorted(candidates) or None)
if not scores:
    st.warning("No candidate left. Check your pool, bans and role.")
    st.stop()
best = lambda s: s.logit - risk_aversion * s.risk
safe = lambda s: best(s) - s.var ** 0.5  # about the lower end of a 68% range
best_rank = {s.champion: i for i, s in enumerate(sorted(scores, key=best, reverse=True), 1)}
safe_rank = {s.champion: i for i, s in enumerate(sorted(scores, key=safe, reverse=True), 1)}
scores.sort(key=best if sort_by == "Best guess" else safe, reverse=True)
shown = scores[:top_n]

table = []
for s in shown:
    risk_pts = s.risk * draft.PTS
    table.append({
        "#": best_rank[s.champion],
        "Safe #": safe_rank[s.champion],
        "Champion": s.champion,
        "Win %": round(s.winrate, 1),
        "±": round(s.plus_minus, 1),
        "Counter risk": f"{draft.risk_label(risk_pts)} ({risk_pts:.1f})",
        "Worst counter": s.worst_counter if risk_pts >= 1 else "",
        "Games": s.games,
        "Data": "thin" if s.plus_minus >= 8 else ("ok" if s.plus_minus >= 4 else "solid"),
        **({"You": mine[s.champion]["games"] if s.champion in mine else 0,
            "Mastery": f"{mastery[s.champion] // 1000}k" if s.champion in mastery else ""} if profile else {}),
    })
st.markdown(f"**Best picks for {my_role.lower()}**")
st.dataframe(table, hide_index=True, width="stretch", column_config={
    "#": st.column_config.NumberColumn(width="small", help="Rank by best guess"),
    "Safe #": st.column_config.NumberColumn(width="small", help="Rank by what you can count on "
                                            "(estimate minus its uncertainty)"),
    "Win %": st.column_config.NumberColumn(format="%.1f%%"),
    "±": st.column_config.NumberColumn(format="± %.1f"),
    "Games": st.column_config.NumberColumn(format="%d"),
    "You": st.column_config.NumberColumn(format="%d", help="Your recent ranked games on this champion in this role"),
})

if candidates:
    everyone = draft.score_candidates(model, my_role, allies, enemies, unavailable, None)
    outside = [x for x in everyone if x.champion not in candidates]
    if outside and shown:
        top_out = max(outside, key=best)
        if best(top_out) > best(shown[0]):
            gap = top_out.winrate - shown[0].winrate
            st.caption(f"Best pick outside your pool: **{top_out.champion}** {top_out.winrate:.1f}% "
                       f"(± {top_out.plus_minus:.1f}), {gap:+.1f} points vs your best option.")

if len(shown) >= 2 and abs(shown[0].winrate - shown[1].winrate) < max(shown[0].plus_minus, shown[1].plus_minus) / 2:
    st.info(f"{shown[0].champion} and {shown[1].champion} are close: the gap is smaller than the uncertainty.")

with st.expander("Why?"):
    for s in shown:
        parts = sorted((p for p in s.parts if abs(p[1]) * draft.PTS >= 0.3), key=lambda p: -abs(p[1]))
        detail = ", ".join(f"{label} {draft.PTS * v:+.1f}" for label, v in parts) or "nothing stands out"
        st.markdown(f"**{s.champion}**: {detail}")

st.caption("You = your recent ranked games on this champion in this role (a pick you never play is riskier "
           "than its win % suggests). "
           "# = rank by best guess. Safe # = rank by what you can count on (estimate minus its uncertainty): "
           "a big gap between the two means the pick looks good but rests on few games. "
           "Data = how much the estimate rests on: thin (± 8 or more, treat as a hint), ok, solid. "
           "Win % = estimated win rate for this pick in this draft. ± = 95% uncertainty from the data. "
           "Counter risk = points a clear counter could cost you if your lane opponent picks after you. "
           "lol-draft isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games.")
